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
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, student_objective, gradient_probe
from experiments.bidir import direct_fc_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def save_state(path, state):
    temporary = path.with_suffix('.pt.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def run_job(spec, gpu, out):
    if out != p.folder(spec) or spec != p.job(**spec):
        raise ValueError('Job outside authorized direct-fc output')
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
    if not isinstance(getattr(models[1], classifier), torch.nn.Linear):
        raise ValueError('Student classifier is not its native fc/fc1')
    hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
                for model in models for m in model.modules())
    if hooks:
        raise ValueError('Direct KD must have no feature hooks')
    architecture = dict(student_parameters=sum(v.numel() for v in models[1].parameters()),
                        auxiliary_parameters=0, hooks=hooks, teacher_probe=False, folding=False,
                        classifier=classifier, inference='unmodified native model(x)')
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
            kd, diag = crit(z, epoch_logits[rows])
            if batch_index == 0 and epoch + 1 in p.DIAGNOSTIC_EPOCHS:
                grad = gradient_probe(main, effective * kd, models[1])
                diagnostics.append(dict(epoch=epoch+1, scope='calibration_training_batch',
                    batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),
                    kd_loss=float(kd.detach()), main_ce=float(main.detach()),
                    effective_weight=effective, **grad, **diag))
            loss = student_objective(main, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite direct KD loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(models[1].parameters(), refs[1]['parameters']['clip_grad_norm'])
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
                streams=[s.save() for s in streams], sampler=generator.get_state()))
        f.write_json(out / 'progress.json', dict(epoch=epoch+1, epochs=100, gpu=gpu))
        print(f'{pair} {spec["arm"]} s{subject} seed{seed} epoch={epoch+1}/100', flush=True)
    predictions, measured, verification = {}, {}, {}
    for i, name in enumerate(names):
        models[i].eval()
        parts = []
        with torch.no_grad():
            for chunk in tests[i].split(batches[i]):
                z = adapters[i].forward(models[i], chunk.to(device))[1]
                parts.append(z.argmax(-1).cpu())
        pred = torch.cat(parts).numpy()
        predictions[name] = pred
        measured[name] = p.metrics(split['y_test'], pred)
        baseline = p.prediction(refs[i]['path'], name)[2]
        verification[name] = dict(differing_predictions_vs_ce=int(np.count_nonzero(pred != baseline)),
            delta_vs_ce=measured[name]['accuracy'] - p.metrics(split['y_test'], baseline)['accuracy'])
    result = dict(job=spec, identity=identity, pair=pair, dataset=dataset, subject=subject, seed=seed,
        module=module, epochs=100, evaluation_scope='test', models=measured, diagnostics=diagnostics,
        architecture=architecture, verification=verification, wall_seconds=time.monotonic()-started)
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
