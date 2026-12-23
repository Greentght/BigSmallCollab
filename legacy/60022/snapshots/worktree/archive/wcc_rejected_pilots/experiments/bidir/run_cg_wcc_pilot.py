"""Single isolated CG-WCC pilot job with unsupervised epoch-10 coherence gating."""
from __future__ import annotations

import os
for _key in (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'BIGSMALLCOLLAB_CPU_THREADS',
):
    os.environ[_key] = '1'

import argparse
import fcntl
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import teacher_probe, ensemble_scores, classifier
from collab.coherence_gated_wcc import (
    CoherenceGatedWCCReceiver,
    compute_mechanistic_summary,
    fold_coherence_gated_wcc,
    materialize_native_weight,
)
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, student_objective, gradient_probe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import cg_wcc_pilot_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def save_state(path, state):
    temp = path.with_suffix('.pt.tmp')
    torch.save(state, temp)
    temp.replace(path)


@torch.no_grad()
def calibrate_coherence_gate(model, adapter, head, x_cal, batch_size, device):
    """Unsupervised epoch-10 calibration coherence pass (eval mode, zero RNG/weight change)."""
    was_training = model.training
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone()
    model.eval()
    chunks = []
    for chunk in x_cal.split(batch_size):
        _ = adapter.forward(model, chunk.to(device))
        chunks.append(head.take_raw_feature(len(chunk)).cpu())
    feats = torch.cat(chunks, dim=0)
    rho, gamma = head.set_gate_from_features(feats)
    model.train(was_training)
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state, device)
    return rho, gamma


def run_job(spec, gpu, out):
    if out != p.folder(spec) or spec != p.job(**spec):
        raise ValueError('Unauthorized CG-WCC pilot output or invalid job spec')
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
    if torch.__version__ != '2.1.0+cu118' or os.getpriority(os.PRIO_PROCESS, 0) != 10:
        raise RuntimeError('Retained CE environment (torch 2.1.0+cu118) and effective nice=10 required')

    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    names = pair.split('_')
    refs = [frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][n] for n in names]

    models, adapters, streams, inputs, tests, opts = [], [], [], [], [], []
    initial, preprocessing = {}, {}
    started = time.monotonic()
    for name, ref in zip(names, refs):
        for field, value in (
            ('source_manifest_sha256', source.source_manifest_sha256),
            ('train_uid_sha256', f.uid_hash(cal_uids)),
            ('test_uid_sha256', f.uid_hash(test_uids)),
        ):
            if value != ref['identity'][field]:
                raise ValueError('Broadband source or frozen split changed')
        a, m, stream, trace = build_ce_replay(name, dataset, split, classes, seed, device, ref, protocol)
        x, test, prep = f.prepare_input(name, dataset, split, a)
        adapters.append(a)
        models.append(m)
        streams.append(stream)
        inputs.append(x)
        tests.append(test)
        initial[name], preprocessing[name] = trace, prep
        native = ref['parameters']
        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
        opts.append(
            opt_cls(
                m.parameters(),
                lr=float(native['lr']),
                weight_decay=float(native['weight_decay']),
                eps=float(native['optimizer_eps']),
                betas=tuple(native['optimizer_betas']),
            )
        )

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()

    head_seed = seed + module['head_seed_offset'] + protocol['model_seed_offsets'][names[1]]
    head = CoherenceGatedWCCReceiver(
        models[1],
        names[1],
        head_seed,
        match_native_max_norm=module['match_native_max_norm'],
        gate_midpoint=module['gate_midpoint'],
        gate_scale=module['gate_scale'],
    ).to(device)
    # Match original all45 WCC / Aux-FC: receivers live inside student's native optimizer.
    opts[1].add_param_group(dict(params=list(head.parameters())))

    probe_seed = seed + module['probe_head_seed_offset'] + protocol['model_seed_offsets'][names[0]]
    probe = teacher_probe(
        models[0], names[0], classes, int(split['x_cal_raw'].shape[1]), probe_seed
    ).to(device)
    probe_opt = torch.optim.AdamW(
        probe.parameters(), lr=module['probe_lr'], weight_decay=module['probe_wd']
    )

    rng_safe = (
        torch.equal(cpu_before, torch.get_rng_state())
        and torch.equal(cuda_before, torch.cuda.get_rng_state(device))
    )
    if not rng_safe:
        raise ValueError('Head/probe initialization changed native RNG')

    architecture = dict(
        student_parameters=sum(v.numel() for v in models[1].parameters()),
        auxiliary_parameters=sum(v.numel() for v in head.parameters()),
        temporal_steps=int(head.steps),
        feature_channels=int(head.channels),
        matched_max_norm=head.max_norm,
        teacher_probe=True,
        folding=True,
        rng_unchanged_by_head_initialization=rng_safe,
    )
    identity = dict(
        parameters={n: r['parameters'] for n, r in zip(names, refs)},
        initial=initial,
        preprocessing=preprocessing,
        protocol=protocol,
        module=module,
        source_manifest_sha256=source.source_manifest_sha256,
        train_uid_sha256=f.uid_hash(cal_uids),
        test_uid_sha256=f.uid_hash(test_uids),
        epochs=100,
        CPU_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        dataloader_workers=0,
        runner_sha256=f.sha(__file__),
        frozen_sha256=p.frozen_hash(frozen),
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        effective_nice=os.getpriority(os.PRIO_PROCESS, 0),
        thread_environment={k: os.environ[k] for k in p.THREAD_KEYS},
        target_timing='teacher native training forward before CE/probe updates; same-epoch aligned calibration rows',
    )
    f.write_json(out / 'resolved_identity.json', identity)

    win_crit = WindowClassCAMKDLoss(
        module['temperature'],
        target_steps=module['target_steps'],
        use_entropy_gate=module['use_entropy_gate'],
    )
    trial_crit = DirectFCKDLoss(module['temperature'], module['use_entropy_gate'])
    batches = [int(ref['parameters']['batch_size']) for ref in refs]
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

    state_path = out / 'training_state.pt'
    start, history, diagnostics = 0, [], []
    gate_info = dict(calibrated=False, epoch=int(module['gate_epoch']), rho_dc=None, gamma=None)
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume identity changed')
        for objects, key in ((models, 'models'), (opts, 'optimizers')):
            for obj, value in zip(objects, state[key]):
                obj.load_state_dict(value)
        head.load_state_dict(state['head'])
        head.gate_calibrated = bool(state['gate_info']['calibrated'])
        probe.load_state_dict(state['probe'])
        probe_opt.load_state_dict(state['probe_optimizer'])
        for stream, value in zip(streams, state['streams']):
            stream.load(value)
        generator.set_state(state['sampler'])
        start, history, diagnostics = state['epoch'], state['history'], state['diagnostics']
        gate_info = state['gate_info']

    for epoch in range(start, 100):
        for model in models:
            model.train()
        head.train()
        probe.train()

        order = torch.randperm(len(labels), generator=generator)
        epoch_logits = torch.empty(len(labels), classes, device=device)
        epoch_maps = torch.empty(len(labels), classes, module['target_steps'], device=device)

        for rows in order.split(batches[0]):
            opts[0].zero_grad(set_to_none=True)
            with streams[0].use(len(rows)):
                z = adapters[0].forward(models[0], inputs[0][rows].to(device))[1]
            epoch_logits[rows] = z.detach()
            probe_logits, maps = probe.take(len(rows))
            epoch_maps[rows] = F.adaptive_avg_pool1d(maps.detach(), module['target_steps'])
            y = labels[rows].to(device)
            ce = F.cross_entropy(z, y, label_smoothing=float(refs[0]['parameters']['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(models[0].parameters(), refs[0]['parameters']['clip_grad_norm'])
            opts[0].step()

            probe_opt.zero_grad(set_to_none=True)
            probe_ce = F.cross_entropy(probe_logits, y)
            probe_ce.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), module['probe_clip'])
            probe_opt.step()

        effective = effective_kd_weight(
            epoch + 1,
            kd_weight=module['kd_weight'],
            warmup_epochs=module['warmup_epochs'],
            ramp_epochs=module['ramp_epochs'],
        )
        gamma_val = float(head.gamma.item())
        total = 0.0
        for bi, rows in enumerate(order.split(batches[1])):
            opts[1].zero_grad(set_to_none=True)
            with streams[1].use(len(rows)):
                z = adapters[1].forward(models[1], inputs[1][rows].to(device))[1]
            y = labels[rows].to(device)
            main = F.cross_entropy(z, y, label_smoothing=float(refs[1]['parameters']['label_smoothing']))
            outs = head.take(len(rows))
            sample = bi == 0 and (epoch + 1) in p.DIAGNOSTIC_EPOCHS
            wcc_kd, wcc_diag = win_crit(epoch_maps[rows], outs['wcc_maps'], compute_diagnostics=sample)
            aux_kd, aux_diag = trial_crit(outs['aux_logits'], epoch_logits[rows])
            kd = gamma_val * wcc_kd + (1.0 - gamma_val) * aux_kd

            if sample:
                if effective > 0.0:
                    grad = gradient_probe(main, effective * kd, models[1])
                else:
                    name_p, param_p = next(
                        (n, v) for n, v in models[1].named_parameters() if v.requires_grad and v.ndim >= 2
                    )
                    g_main = torch.autograd.grad(main, param_p, retain_graph=True)[0].detach().flatten()
                    grad = dict(
                        gradient_parameter=name_p,
                        main_gradient_norm=float(g_main.norm()),
                        kd_gradient_norm=0.0,
                        grad_cosine=None,
                        kd_to_main_ratio=0.0,
                    )
                diagnostics.append(
                    dict(
                        epoch=epoch + 1,
                        scope='calibration_training_batch',
                        batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),
                        kd_loss=float(kd.detach()),
                        wcc_kd_loss=float(wcc_kd.detach()),
                        aux_kd_loss=float(aux_kd.detach()),
                        aux_mean_gate=float(aux_diag['mean_gate']),
                        gamma=gamma_val,
                        rho_dc=float(head.rho_dc.item()),
                        main_ce=float(main.detach()),
                        effective_weight=effective,
                        **grad,
                        **wcc_diag,
                    )
                )

            loss = student_objective(main, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite KD loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [v for g in opts[1].param_groups for v in g['params']],
                refs[1]['parameters']['clip_grad_norm'],
            )
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite student gradient')
            opts[1].step()
            if effective > 0.0:
                head.project_aux_norm()
            total += float(loss.detach()) * len(rows)

        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for opt, ref in zip(opts, refs):
            for group in opt.param_groups:
                group['lr'] = float(ref['parameters']['lr']) * factor
        for group in probe_opt.param_groups:
            group['lr'] = module['probe_lr'] * factor

        # Calibrate unsupervised coherence gate once at the exact end of CE warmup (epoch 10).
        if (epoch + 1) == int(module['gate_epoch']) and not gate_info['calibrated']:
            rho_val, gamma_val = calibrate_coherence_gate(
                models[1], adapters[1], head, inputs[1], batches[1], device
            )
            gate_info = dict(
                calibrated=True,
                epoch=int(epoch + 1),
                rho_dc=float(rho_val),
                gamma=float(gamma_val),
                scope='calibration_unsupervised_eval',
            )

        history.append(dict(epoch=epoch + 1, student_loss=total / len(labels)))
        if (epoch + 1) % 10 == 0 and (epoch + 1) < 100:
            save_state(
                state_path,
                dict(
                    identity=identity,
                    epoch=epoch + 1,
                    history=history,
                    diagnostics=diagnostics,
                    gate_info=gate_info,
                    models=[m.state_dict() for m in models],
                    optimizers=[o.state_dict() for o in opts],
                    head=head.state_dict(),
                    probe=probe.state_dict(),
                    probe_optimizer=probe_opt.state_dict(),
                    streams=[s.save() for s in streams],
                    sampler=generator.get_state(),
                ),
            )
        f.write_json(out / 'progress.json', dict(epoch=epoch + 1, epochs=100, gpu=gpu, gate=gate_info))
        print(
            f'{pair} {dataset} {spec["arm"]} s{subject} seed{seed} '
            f'epoch={epoch + 1}/100 rho={gate_info["rho_dc"]} gamma={gate_info["gamma"]}',
            flush=True,
        )

    predictions, measured, verification = {}, {}, {}
    reparameterization = None
    mechanistic = {}

    for i, name in enumerate(names):
        models[i].eval()
        parts, aux_parts, avg_parts, folded_parts = [], [], [], []
        wcc_only_parts, trial_only_parts = [], []
        main_raw_chunks, aux_raw_chunks, folded_raw_chunks = [], [], []
        raw_scores = {}
        raw_handles = []
        native = None

        if i == 1:
            head.eval()
            native = fold_coherence_gated_wcc(models[i], head, name, alpha=module['alpha'])
            count = sum(v.numel() for v in models[i].parameters())
            folded_count = sum(v.numel() for v in native.parameters())
            types = [type(m) for m in models[i].modules()] == [type(m) for m in native.modules()]
            hooks = sum(
                len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
                for m in native.modules()
            )
            same_shapes = (
                [(k, tuple(v.shape)) for k, v in models[i].state_dict().items()]
                == [(k, tuple(v.shape)) for k, v in native.state_dict().items()]
            )
            reparameterization = dict(
                alpha=float(module['alpha']),
                native_parameters=count,
                folded_parameters=folded_count,
                extra_parameters=folded_count - count,
                extra_inference_flops=0 if (types and same_shapes) else None,
                hooks=hooks,
                max_abs_logit_diff=0.0,
                max_abs_native_output_diff=0.0,
                differing_predictions=0,
                max_differing_tie_margin=0.0,
                native_module_types_preserved=types,
                definition=(
                    'raw Conv2d logit average; native LogSoftmax verified separately'
                    if name == 'adfcnn' else 'linear score average'
                ),
            )
            if name == 'adfcnn':
                raw_handles = [
                    classifier(models[i], name).register_forward_hook(
                        lambda _m, _x, z: raw_scores.update(main=z.detach().flatten(1))
                    ),
                    classifier(native, name).register_forward_hook(
                        lambda _m, _x, z: raw_scores.update(folded=z.detach().flatten(1))
                    ),
                ]

        with torch.no_grad():
            for chunk in tests[i].split(batches[i]):
                z = adapters[i].forward(models[i], chunk.to(device))[1]
                parts.append(z.argmax(-1).cpu())
                if i == 1:
                    outs = head.take(len(chunk))
                    aux_z = outs['comb_logits']
                    avg_z = ensemble_scores(z, aux_z, name, module['alpha'])
                    folded_z = native(chunk.to(device))
                    output_diff = float((folded_z - avg_z).abs().max())
                    main_raw = raw_scores['main'] if name == 'adfcnn' else z
                    linear_avg = (
                        (1.0 - module['alpha']) * main_raw + module['alpha'] * aux_z
                        if name == 'adfcnn' else avg_z
                    )
                    linear_folded = raw_scores['folded'] if name == 'adfcnn' else folded_z
                    diff = float((linear_folded - linear_avg).abs().max())
                    differing_mask = folded_z.argmax(-1) != avg_z.argmax(-1)
                    differing = int(differing_mask.sum())
                    tie_margin = 0.0
                    if differing:
                        top2 = avg_z[differing_mask].topk(2, dim=1).values
                        tie_margin = float((top2[:, 0] - top2[:, 1]).max())
                    if diff >= 1e-4 or output_diff >= 1e-4 or (differing and tie_margin >= 1e-4):
                        raise ValueError(
                            f'Literal folding failed: diff={diff}, output_diff={output_diff}, '
                            f'differing={differing}, tie_margin={tie_margin}'
                        )
                    reparameterization['max_abs_logit_diff'] = max(diff, reparameterization['max_abs_logit_diff'])
                    reparameterization['max_abs_native_output_diff'] = max(
                        output_diff, reparameterization['max_abs_native_output_diff']
                    )
                    reparameterization['differing_predictions'] += differing
                    reparameterization['max_differing_tie_margin'] = max(
                        tie_margin, reparameterization['max_differing_tie_margin']
                    )
                    aux_parts.append(aux_z.argmax(-1).cpu())
                    avg_parts.append(avg_z.argmax(-1).cpu())
                    folded_parts.append(folded_z.argmax(-1).cpu())
                    wcc_only_parts.append(outs['wcc_logits'].argmax(-1).cpu())
                    trial_only_parts.append(outs['aux_logits'].argmax(-1).cpu())
                    main_raw_chunks.append(main_raw.detach().cpu())
                    aux_raw_chunks.append(aux_z.detach().cpu())
                    folded_raw_chunks.append(linear_folded.detach().cpu())

            if i == 1:
                cal_m_chunks, cal_a_chunks, cal_f_chunks = [], [], []
                for chunk in inputs[i].split(batches[i]):
                    z_c = adapters[i].forward(models[i], chunk.to(device))[1]
                    aux_c = head.take(len(chunk))['comb_logits']
                    f_c = native(chunk.to(device))
                    cal_m_chunks.append((raw_scores['main'] if name == 'adfcnn' else z_c).detach().cpu())
                    cal_a_chunks.append(aux_c.detach().cpu())
                    cal_f_chunks.append((raw_scores['folded'] if name == 'adfcnn' else f_c).detach().cpu())

        for handle in raw_handles:
            handle.remove()

        pred = torch.cat(parts).numpy()
        predictions[name] = pred
        measured[name] = p.metrics(split['y_test'], pred)
        if i == 1:
            for suffix, values in (('_aux', aux_parts), ('_avg_head', avg_parts), ('_folded', folded_parts)):
                predictions[name + suffix] = torch.cat(values).numpy()
            measured[name].update(
                aux=p.metrics(split['y_test'], predictions[name + '_aux']),
                wcc_branch=p.metrics(split['y_test'], torch.cat(wcc_only_parts).numpy()),
                trial_branch=p.metrics(split['y_test'], torch.cat(trial_only_parts).numpy()),
                folded=p.metrics(split['y_test'], predictions[name + '_folded']),
                agree=float((pred == predictions[name + '_aux']).mean() * 100.0),
            )
            w_main = materialize_native_weight(models[i], name)
            w_wcc_eff, w_trial_eff = head.effective_components()
            mechanistic = dict(
                gate=gate_info,
                test=compute_mechanistic_summary(
                    torch.cat(main_raw_chunks),
                    torch.cat(aux_raw_chunks),
                    torch.cat(folded_raw_chunks),
                    torch.as_tensor(split['y_test'], dtype=torch.long),
                    w_main,
                    w_wcc_eff,
                    w_trial_eff,
                    alpha=module['alpha'],
                ),
                calibration=compute_mechanistic_summary(
                    torch.cat(cal_m_chunks),
                    torch.cat(cal_a_chunks),
                    torch.cat(cal_f_chunks),
                    labels,
                    w_main,
                    w_wcc_eff,
                    w_trial_eff,
                    alpha=module['alpha'],
                ),
            )

        baseline = p.prediction(refs[i]['path'], name)[2]
        verification[name] = dict(
            differing_predictions_vs_ce=int(np.count_nonzero(pred != baseline)),
            delta_vs_ce=measured[name]['accuracy'] - p.metrics(split['y_test'], baseline)['accuracy'],
        )

    head.close()
    probe.close()

    result = dict(
        job=spec,
        identity=identity,
        pair=pair,
        dataset=dataset,
        subject=subject,
        seed=seed,
        module=module,
        epochs=100,
        evaluation_scope='test',
        models=measured,
        diagnostics=diagnostics,
        mechanistic=mechanistic,
        gate=gate_info,
        architecture=architecture,
        reparameterization=reparameterization,
        verification=verification,
        wall_seconds=time.monotonic() - started,
    )
    np.savez_compressed(
        out / 'predictions.npz',
        uids=np.asarray(test_uids, dtype=str),
        y=split['y_test'],
        **predictions,
    )
    f.write_json(out / 'evaluation.json', result)
    f.write_json(out / 'training.json', dict(history=history))
    p.validate_result(frozen, spec)
    f.write_json(
        out / 'completion.json',
        dict(
            evaluation_sha256=f.sha(out / 'evaluation.json'),
            predictions_sha256=f.sha(out / 'predictions.npz'),
            job=spec,
        ),
    )
    state_path.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    out = require_external_output(Path(args.folder))
    spec = p.read(out / 'job.json')
    try:
        with (out / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_job(spec, args.gpu, out)
    except BaseException:
        f.write_json(
            out / 'failure.json',
            dict(pid=os.getpid(), error=traceback.format_exc(), updated_unix=time.time()),
        )
        raise


if __name__ == '__main__':
    main()
