"""Native CE replay with detached trial-logit KD directly on fc/fc1."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import config
from collab.aux_fc_kd_folded import DirectFCKDLoss, effective_kd_weight, student_objective, gradient_probe, AuxFC, fold_aux_fc
from experiments.bidir import aux_fc_kd_folded_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def save_state(path, state):
    temporary = path.with_suffix('.pt.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def run_job(spec, gpu, out):
    if out != p.folder(spec) or spec != p.job(**spec):
        raise ValueError('Job outside authorized aux-fc folded output')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if p.validate_job(frozen, spec):
        return
    module = p.expected_module(frozen, spec)
    protocol = frozen['protocol']
    seed, subject, pair, dataset = (spec[k] for k in ('seed', 'subject', 'pair', 'dataset'))
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if os.getpriority(os.PRIO_PROCESS, 0) != 10:
        raise RuntimeError('Worker effective nice must be exactly 10')
    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    names = pair.split('_')
    refs = [frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][name] for name in names]
    models, adapters, streams, inputs, tests, opts = [], [], [], [], [], []
    initial, preprocessing = {}, {}
    started = time.monotonic()
    for name, ref in zip(names, refs):
        rid = ref['identity']
        if (source.source_manifest_sha256 != rid['source_manifest_sha256']
                or f.uid_hash(cal_uids) != rid['train_uid_sha256']
                or f.uid_hash(test_uids) != rid['test_uid_sha256']):
            raise ValueError('Source/split differs from frozen CE')
        a, m, stream, trace = build_ce_replay(name, dataset, split, classes, seed, device, ref, protocol)
        x, test, prep = f.prepare_input(name, dataset, split, a)
        adapters.append(a)
        models.append(m)
        streams.append(stream)
        inputs.append(x)
        tests.append(test)
        initial[name], preprocessing[name] = trace, prep
        native = ref['parameters']
        cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
        opts.append(cls(m.parameters(), lr=float(native['lr']), weight_decay=float(native['weight_decay']),
                        eps=float(native['optimizer_eps']), betas=tuple(native['optimizer_betas'])))
    classifier = 'fc' if names[1] == 'ifnet' else 'fc1'
    native_head = getattr(models[1], classifier)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    auxiliary = AuxFC(models[1], names[1], seed + module['aux_head_seed_offset'] +
                      int(protocol['model_seed_offsets'][names[1]])).to(device)
    rng_safe = (torch.equal(cpu_before, torch.get_rng_state()) and
                torch.equal(cuda_before, torch.cuda.get_rng_state(device)))
    if not rng_safe:
        raise ValueError('Auxiliary initialization changed native RNG')
    # Same lr/wd/betas/eps and cosine schedule as the native student head.
    opts[1].add_param_group(dict(params=list(auxiliary.parameters())))
    architecture = dict(student_parameters=sum(v.numel() for v in models[1].parameters()),
        auxiliary_parameters=sum(v.numel() for v in auxiliary.parameters()),
        native_classifier_parameters=sum(v.numel() for v in native_head.parameters()),
        hooks=1, teacher_probe=False, folding=True, classifier=classifier,
        exact_native_input=True, rng_unchanged_by_aux_initialization=rng_safe,
        inference='literal alpha=.5 fold into native fc/fc1; no auxiliary parameters/hooks')
    identity = dict(parameters={n: r['parameters'] for n, r in zip(names, refs)}, initial=initial,
        preprocessing=preprocessing, protocol=protocol, module=module,
        source_manifest_sha256=source.source_manifest_sha256, train_uid_sha256=f.uid_hash(cal_uids),
        test_uid_sha256=f.uid_hash(test_uids), epochs=100, CPU_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(), dataloader_workers=0,
        runner_sha256=f.sha(__file__), frozen_sha256=f.digest(frozen),
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        effective_nice=os.getpriority(os.PRIO_PROCESS, 0), thread_environment={k:os.environ[k] for k in p.THREAD_KEYS},
        target_timing='each teacher native training forward before its CE update; same-epoch aligned rows')
    f.write_json(out / 'resolved_identity.json', identity)
    crit = DirectFCKDLoss(module['temperature'], module['use_entropy_gate'])
    batches = [int(ref['parameters']['batch_size']) for ref in refs]
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
    state_path = out / 'training_state.pt'
    start, history, diagnostics = 0, [], []
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume identity changed')
        for objects, key in ((models, 'models'), (opts, 'optimizers')):
            for obj, value in zip(objects, state[key]):
                obj.load_state_dict(value)
        auxiliary.load_state_dict(state['auxiliary'])
        for stream, value in zip(streams, state['streams']):
            stream.load(value)
        generator.set_state(state['sampler'])
        start, history, diagnostics = state['epoch'], state['history'], state['diagnostics']
    for epoch in range(start, 100):
        for model in models:
            model.train()
        order = torch.randperm(len(labels), generator=generator)
        epoch_logits = torch.empty(len(labels), classes, device=device)
        for rows in order.split(batches[0]):
            opts[0].zero_grad(set_to_none=True)
            with streams[0].use(len(rows)):
                z = adapters[0].forward(models[0], inputs[0][rows].to(device))[1]
            epoch_logits[rows] = z.detach()
            y = labels[rows].to(device)
            ce = F.cross_entropy(z, y, label_smoothing=float(refs[0]['parameters']['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(models[0].parameters(), refs[0]['parameters']['clip_grad_norm'])
            opts[0].step()
        effective = effective_kd_weight(epoch + 1, **{k:module[k] for k in ('kd_weight','warmup_epochs','ramp_epochs')})
        total = 0.
        for batch_index, rows in enumerate(order.split(batches[1])):
            opts[1].zero_grad(set_to_none=True)
            with streams[1].use(len(rows)):
                z = adapters[1].forward(models[1], inputs[1][rows].to(device))[1]
            y = labels[rows].to(device)
            main = F.cross_entropy(z, y, label_smoothing=float(refs[1]['parameters']['label_smoothing']))
            aux_z = auxiliary.take(len(rows))
            kd, diag = crit(aux_z, epoch_logits[rows])
            if batch_index == 0 and epoch + 1 in p.DIAGNOSTIC_EPOCHS:
                grad = gradient_probe(main, effective * kd, models[1])
                diagnostics.append(dict(epoch=epoch+1, scope='calibration_training_batch',
                    batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),
                    kd_loss=float(kd.detach()), main_ce=float(main.detach()),
                    effective_weight=effective, **grad, **diag))
            loss = student_objective(main, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite auxiliary KD loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [v for group in opts[1].param_groups for v in group['params']],
                refs[1]['parameters']['clip_grad_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite student gradient')
            opts[1].step()
            total += float(loss.detach()) * len(rows)
        factor = .5 * (1 + np.cos(np.pi * (epoch + 1) / 100))
        for opt, ref in zip(opts, refs):
            for group in opt.param_groups:
                group['lr'] = float(ref['parameters']['lr']) * factor
        history.append(dict(epoch=epoch+1, student_loss=total / len(labels)))
        if (epoch + 1) % 10 == 0 and epoch + 1 < 100:
            save_state(state_path, dict(identity=identity, epoch=epoch+1, history=history, diagnostics=diagnostics,
                models=[m.state_dict() for m in models], optimizers=[o.state_dict() for o in opts],
                auxiliary=auxiliary.state_dict(),
                streams=[s.save() for s in streams], sampler=generator.get_state()))
        f.write_json(out / 'progress.json', dict(epoch=epoch+1, epochs=100, gpu=gpu))
        print(f'{pair} {spec["arm"]} s{subject} seed{seed} epoch={epoch+1}/100', flush=True)
    predictions, measured, verification = {}, {}, {}
    reparameterization = None
    for i, name in enumerate(names):
        models[i].eval()
        parts, aux_parts, avg_parts, folded_parts = [], [], [], []
        if i == 1:
            auxiliary.eval()
            original_state = {k:v.detach().clone() for k,v in models[i].state_dict().items()}
            original_cap = getattr(getattr(models[i], classifier), 'max_norm', None)
            native = fold_aux_fc(models[i], auxiliary, name, module['alpha'])
            count = sum(v.numel() for v in models[i].parameters())
            folded_count = sum(v.numel() for v in native.parameters())
            hooks = sum(len(m._forward_hooks)+len(m._forward_pre_hooks)+len(m._backward_hooks)
                        for m in native.modules())
            unchanged = (all(torch.equal(original_state[k],v) for k,v in models[i].state_dict().items())
                and getattr(getattr(models[i], classifier), 'max_norm', None) == original_cap)
            reparameterization = dict(alpha=.5, native_parameters=count, folded_parameters=folded_count,
                extra_parameters=folded_count-count, extra_inference_flops=0, hooks=hooks,
                max_abs_logit_diff=0., differing_predictions=0, classifier=classifier,
                native_module_types_preserved=all(type(a) is type(b) for a,b in
                    zip(models[i].modules(),native.modules())), original_model_untouched=unchanged,
                constraint_policy='effective native norm materialized; eval copy max_norm=inf'
                    if name=='ifnet' else 'native unconstrained linear')
        with torch.no_grad():
            for chunk in tests[i].split(batches[i]):
                z = adapters[i].forward(models[i], chunk.to(device))[1]
                parts.append(z.argmax(-1).cpu())
                if i == 1:
                    aux_z = auxiliary.take(len(chunk))
                    avg_z = (z+aux_z)/2
                    folded_z = native(chunk.to(device))
                    diff = float((folded_z-avg_z).abs().max())
                    differing = int((folded_z.argmax(-1)!=avg_z.argmax(-1)).sum())
                    if diff >= 1e-4 or differing:
                        raise ValueError(f'Literal folding failed: {diff}, {differing}')
                    reparameterization['max_abs_logit_diff'] = max(diff,reparameterization['max_abs_logit_diff'])
                    reparameterization['differing_predictions'] += differing
                    aux_parts.append(aux_z.argmax(-1).cpu())
                    avg_parts.append(avg_z.argmax(-1).cpu())
                    folded_parts.append(folded_z.argmax(-1).cpu())
        pred = torch.cat(parts).numpy()
        predictions[name] = pred
        measured[name] = p.metrics(split['y_test'], pred)
        if i == 1:
            for suffix,values in (('_aux_fc',aux_parts),('_avg_head',avg_parts),('_folded',folded_parts)):
                predictions[name+suffix] = torch.cat(values).numpy()
            measured[name].update(main_acc=measured[name]['accuracy'],
                aux_fc_acc=p.metrics(split['y_test'],predictions[name+'_aux_fc'])['accuracy'],
                avg_head_acc=p.metrics(split['y_test'],predictions[name+'_avg_head'])['accuracy'],
                folded_acc=p.metrics(split['y_test'],predictions[name+'_folded'])['accuracy'],
                folded_bacc=p.metrics(split['y_test'],predictions[name+'_folded'])['balanced_accuracy'],
                main_aux_agree=float((pred==predictions[name+'_aux_fc']).mean()*100))
        baseline = p.prediction(refs[i]['path'], name)[2]
        verification[name] = dict(differing_predictions_vs_ce=int(np.count_nonzero(pred != baseline)),
            delta_vs_ce=measured[name]['accuracy'] - p.metrics(split['y_test'], baseline)['accuracy'])
    auxiliary.close()
    result = dict(job=spec, identity=identity, pair=pair, dataset=dataset, subject=subject, seed=seed,
        module=module, epochs=100, evaluation_scope='test', models=measured, diagnostics=diagnostics,
        architecture=architecture, reparameterization=reparameterization, verification=verification, wall_seconds=time.monotonic()-started)
    np.savez_compressed(out / 'predictions.npz', uids=np.asarray(test_uids, dtype=str), y=split['y_test'], **predictions)
    f.write_json(out / 'evaluation.json', result)
    f.write_json(out / 'training.json', dict(history=history))
    p.validate_result(frozen, spec)
    f.write_json(out / 'completion.json', dict(evaluation_sha256=f.sha(out / 'evaluation.json'),
                 predictions_sha256=f.sha(out / 'predictions.npz'), job=spec))
    state_path.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    out = require_external_output(Path(args.folder))
    spec = p.read(out / 'job.json')
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_job(spec, args.gpu, out)


if __name__ == '__main__':
    main()
