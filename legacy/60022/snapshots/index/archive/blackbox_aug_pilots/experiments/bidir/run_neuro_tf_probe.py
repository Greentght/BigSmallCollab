"""Single isolated unified black-box NeuroTF-KD worker with exact CE replay."""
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
from collab.direct_fc_kd import effective_kd_weight, student_objective, gradient_probe
from collab.neuro_tf_kd import (
    apply_spectral_band_surrogate,
    apply_zero_phase_bandpass_rms_matched,
    compute_neuro_tf_kd_loss,
    ece_from_logits,
    make_temporal_window_surrogates,
    preserve_bn_running_stats,
    sample_shared_phases,
    temporary_eval,
)
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import neuro_tf_probe_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def save_state(path, state):
    temp = path.with_suffix('.pt.tmp')
    torch.save(state, temp)
    temp.replace(path)


def _forward_logits(adapter, model, x):
    return adapter.forward(model, x)[1]


def _build_views_from_phases(x, phi_ind, phi_evk, phi_win, *, duration_sec, num_windows, evoked_band, induced_band):
    v_ind = apply_spectral_band_surrogate(
        x, duration_sec=duration_sec, keep_band_hz=induced_band, shared_phases=phi_ind
    )
    v_evk = apply_spectral_band_surrogate(
        x, duration_sec=duration_sec, keep_band_hz=evoked_band, shared_phases=phi_evk
    )
    v_wins = make_temporal_window_surrogates(
        x, num_windows=num_windows, duration_sec=duration_sec, shared_phases=phi_win
    )
    return v_ind, v_evk, v_wins


def _mean_entropy_norm(logits: torch.Tensor) -> float:
    k = max(2, int(logits.shape[-1]))
    probs = F.softmax(logits.float(), dim=-1).clamp(min=1e-8)
    ent = -(probs * probs.log()).sum(dim=-1) / np.log(k)
    return float(ent.mean().item())


def _eval_views(adapter, model, x_all, batch_size, device, *, duration_sec, num_windows, evoked_band, induced_band, k_surr, seed):
    """Evaluate broadband + deterministic bandpass + K-averaged surrogate views (0 extra params)."""
    model.eval()
    n = len(x_all)
    broad_chunks, bp_ind_chunks, bp_evk_chunks = [], [], []
    surr_ind_chunks, surr_evk_chunks, win_mean_chunks = [], [], []

    # Fixed deterministic CPU/GPU generator strictly for test diagnostic views
    gen = torch.Generator(device=device).manual_seed(int(seed) + 777123)
    with torch.no_grad():
        for chunk in x_all.split(batch_size):
            xb = chunk.to(device)
            broad_chunks.append(_forward_logits(adapter, model, xb).detach().cpu())

            x_bp_ind = apply_zero_phase_bandpass_rms_matched(xb, induced_band, duration_sec=duration_sec)
            x_bp_evk = apply_zero_phase_bandpass_rms_matched(xb, evoked_band, duration_sec=duration_sec)
            bp_ind_chunks.append(_forward_logits(adapter, model, x_bp_ind).detach().cpu())
            bp_evk_chunks.append(_forward_logits(adapter, model, x_bp_evk).detach().cpu())

            # Average K fixed-seed surrogates for low-variance neurophysiological diagnostic
            flat_t = xb.reshape(len(xb), xb.shape[1], -1).shape[-1]
            n_bins = flat_t // 2 + 1
            z_si_sum = z_se_sum = z_wm_sum = None
            for _ in range(k_surr):
                phi_i = sample_shared_phases(len(xb), n_bins, device, generator=gen)
                phi_e = sample_shared_phases(len(xb), n_bins, device, generator=gen)
                phi_w = sample_shared_phases(len(xb), n_bins, device, generator=gen)
                vi, ve, vw = _build_views_from_phases(
                    xb, phi_i, phi_e, phi_w,
                    duration_sec=duration_sec,
                    num_windows=num_windows,
                    evoked_band=evoked_band,
                    induced_band=induced_band,
                )
                stacked = torch.cat([vi, ve] + vw, dim=0)
                outs = _forward_logits(adapter, model, stacked).split(len(xb), dim=0)
                zi = outs[0].detach().cpu()
                ze = outs[1].detach().cpu()
                zw = torch.stack([o.detach().cpu() for o in outs[2:]], dim=0).mean(dim=0)
                z_si_sum = zi if z_si_sum is None else (z_si_sum + zi)
                z_se_sum = ze if z_se_sum is None else (z_se_sum + ze)
                z_wm_sum = zw if z_wm_sum is None else (z_wm_sum + zw)

            surr_ind_chunks.append(z_si_sum / float(k_surr))
            surr_evk_chunks.append(z_se_sum / float(k_surr))
            win_mean_chunks.append(z_wm_sum / float(k_surr))

    z_broad = torch.cat(broad_chunks, dim=0)
    z_bp_ind = torch.cat(bp_ind_chunks, dim=0)
    z_bp_evk = torch.cat(bp_evk_chunks, dim=0)
    z_surr_ind = torch.cat(surr_ind_chunks, dim=0)
    z_surr_evk = torch.cat(surr_evk_chunks, dim=0)
    z_win_mean = torch.cat(win_mean_chunks, dim=0)
    assert len(z_broad) == n
    return dict(
        broadband=z_broad,
        bp_ind=z_bp_ind,
        bp_evk=z_bp_evk,
        surr_ind=z_surr_ind,
        surr_evk=z_surr_evk,
        win_mean=z_win_mean,
        tta_spec=0.5 * z_broad + 0.25 * z_surr_ind + 0.25 * z_surr_evk,
        tta_bp=0.5 * z_broad + 0.25 * z_bp_ind + 0.25 * z_bp_evk,
        tta_win=0.5 * z_broad + 0.5 * z_win_mean,
        tta_all=(z_broad + 0.5 * (z_surr_ind + z_surr_evk) + z_win_mean) / 3.0,
    )


def run_job(spec, gpu, out):
    if out != p.folder(spec) or spec != p.job(**spec):
        raise ValueError('Unauthorized NeuroTF probe output or invalid job spec')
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

    student_params = sum(v.numel() for v in models[1].parameters())
    architecture = dict(
        student_parameters=student_params,
        auxiliary_parameters=0,
        student_hooks=0,
        teacher_hooks=0,
        architecture_agnostic=True,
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
    )
    f.write_json(out / 'resolved_identity.json', identity)

    batches = [int(ref['parameters']['batch_size']) for ref in refs]
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    n_cal = len(labels)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
    surr_gen = torch.Generator(device=device).manual_seed(seed + int(module['surrogate_seed_offset']))

    t_flat_len = inputs[0].reshape(n_cal, inputs[0].shape[1], -1).shape[-1]
    s_flat_len = inputs[1].reshape(n_cal, inputs[1].shape[1], -1).shape[-1]
    max_bins = max(t_flat_len, s_flat_len) // 2 + 1
    duration_sec = float(module['duration_sec'])
    num_windows = int(module['num_windows'])
    evoked_band = tuple(float(v) for v in module['evoked_band_hz'])
    induced_band = tuple(float(v) for v in module['induced_band_hz'])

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
        surr_gen.set_state(state['surr_gen'].to(device))
        start, history, diagnostics = state['epoch'], state['history'], state['diagnostics']

    for epoch in range(start, 100):
        for model in models:
            model.train()

        order = torch.randperm(n_cal, generator=generator)
        effective = effective_kd_weight(
            epoch + 1,
            kd_weight=module['kd_weight'],
            warmup_epochs=module['warmup_epochs'],
            ramp_epochs=module['ramp_epochs'],
        )
        need_views = (effective > 0.0) or ((epoch + 1) in p.DIAGNOSTIC_EPOCHS)

        if need_views:
            phi_ind_all = sample_shared_phases(n_cal, max_bins, device, generator=surr_gen)
            phi_evk_all = sample_shared_phases(n_cal, max_bins, device, generator=surr_gen)
            phi_win_all = sample_shared_phases(n_cal, max_bins, device, generator=surr_gen)
            epoch_t_broad = torch.empty(n_cal, classes, device=device)
            epoch_t_ind = torch.empty(n_cal, classes, device=device)
            epoch_t_evk = torch.empty(n_cal, classes, device=device)
            epoch_t_wins = [torch.empty(n_cal, classes, device=device) for _ in range(num_windows)]
        else:
            phi_ind_all = phi_evk_all = phi_win_all = None
            epoch_t_broad = epoch_t_ind = epoch_t_evk = epoch_t_wins = None

        # Step 1: Native teacher training + black-box detached view queries
        for rows in order.split(batches[0]):
            opts[0].zero_grad(set_to_none=True)
            xt = inputs[0][rows].to(device)
            with streams[0].use(len(rows)):
                zt = _forward_logits(adapters[0], models[0], xt)
            if need_views:
                epoch_t_broad[rows] = zt.detach()
                with torch.no_grad(), temporary_eval(models[0]), preserve_bn_running_stats(models[0]):
                    ti, te, tw = _build_views_from_phases(
                        xt, phi_ind_all[rows], phi_evk_all[rows], phi_win_all[rows],
                        duration_sec=duration_sec,
                        num_windows=num_windows,
                        evoked_band=evoked_band,
                        induced_band=induced_band,
                    )
                    stacked = torch.cat([ti, te] + tw, dim=0)
                    t_outs = _forward_logits(adapters[0], models[0], stacked).split(len(rows), dim=0)
                    epoch_t_ind[rows] = t_outs[0].detach()
                    epoch_t_evk[rows] = t_outs[1].detach()
                    for m in range(num_windows):
                        epoch_t_wins[m][rows] = t_outs[2 + m].detach()

            y = labels[rows].to(device)
            ce = F.cross_entropy(zt, y, label_smoothing=float(refs[0]['parameters']['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(models[0].parameters(), refs[0]['parameters']['clip_grad_norm'])
            opts[0].step()

        # Step 2: Unified black-box student training
        total = 0.0
        for bi, rows in enumerate(order.split(batches[1])):
            opts[1].zero_grad(set_to_none=True)
            xs = inputs[1][rows].to(device)
            with streams[1].use(len(rows)):
                z_broad = _forward_logits(adapters[1], models[1], xs)
            y = labels[rows].to(device)
            main = F.cross_entropy(z_broad, y, label_smoothing=float(refs[1]['parameters']['label_smoothing']))
            sample = bi == 0 and (epoch + 1) in p.DIAGNOSTIC_EPOCHS

            if effective > 0.0 or sample:
                si, se, sw = _build_views_from_phases(
                    xs, phi_ind_all[rows], phi_evk_all[rows], phi_win_all[rows],
                    duration_sec=duration_sec,
                    num_windows=num_windows,
                    evoked_band=evoked_band,
                    induced_band=induced_band,
                )
                if effective == 0.0:
                    with torch.no_grad(), temporary_eval(models[1]), preserve_bn_running_stats(models[1]):
                        z_ind = _forward_logits(adapters[1], models[1], si)
                        z_evk = _forward_logits(adapters[1], models[1], se)
                        z_wins = [_forward_logits(adapters[1], models[1], w) for w in sw]
                else:
                    # Isolate student auxiliary dropout RNG + protect broadband BN running stats
                    aux_seed = int(torch.randint(0, 2**31 - 1, (1,), device=device, generator=surr_gen).item())
                    with torch.random.fork_rng(devices=[device.index]), preserve_bn_running_stats(models[1]):
                        torch.manual_seed(aux_seed)
                        torch.cuda.manual_seed(aux_seed)
                        z_ind = _forward_logits(adapters[1], models[1], si)
                        z_evk = _forward_logits(adapters[1], models[1], se)
                        z_wins = [_forward_logits(adapters[1], models[1], w) for w in sw]

                kd, diag = compute_neuro_tf_kd_loss(
                    t_broad=epoch_t_broad[rows],
                    s_broad=z_broad,
                    t_ind=epoch_t_ind[rows],
                    s_ind=z_ind,
                    t_evk=epoch_t_evk[rows],
                    s_evk=z_evk,
                    t_wins=[epoch_t_wins[m][rows] for m in range(num_windows)],
                    s_wins=z_wins,
                    temperature=module['temperature'],
                    use_entropy_gate=module['use_entropy_gate'],
                    w_broad=module['w_broad'],
                    w_spec=module['w_spec'],
                    w_temp=module['w_temp'],
                )
            else:
                kd, diag = torch.zeros((), device=device), {}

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
                        main_ce=float(main.detach()),
                        effective_weight=effective,
                        **grad,
                        **diag,
                    )
                )

            loss = student_objective(main, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite NeuroTF-KD loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                models[1].parameters(), refs[1]['parameters']['clip_grad_norm']
            )
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite student gradient')
            opts[1].step()
            total += float(loss.detach()) * len(rows)

        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for opt, ref in zip(opts, refs):
            for group in opt.param_groups:
                group['lr'] = float(ref['parameters']['lr']) * factor

        history.append(dict(epoch=epoch + 1, student_loss=total / n_cal))
        if (epoch + 1) % 25 == 0 and (epoch + 1) < 100:
            save_state(
                state_path,
                dict(
                    identity=identity,
                    epoch=epoch + 1,
                    history=history,
                    diagnostics=diagnostics,
                    models=[m.state_dict() for m in models],
                    optimizers=[o.state_dict() for o in opts],
                    streams=[s.save() for s in streams],
                    sampler=generator.get_state(),
                    surr_gen=surr_gen.get_state().cpu(),
                ),
            )
        f.write_json(out / 'progress.json', dict(epoch=epoch + 1, epochs=100, gpu=gpu))
        print(f'{pair} {dataset} neuro_tf_kd s{subject} seed{seed} epoch={epoch + 1}/100', flush=True)

    # Test evaluation: 1-pass unmodified broadband + 0-extra-param view diagnostics
    predictions, measured, verification = {}, {}, {}
    y_test_t = torch.as_tensor(split['y_test'], dtype=torch.long)
    for i, name in enumerate(names):
        views_z = _eval_views(
            adapters[i], models[i], tests[i], batches[i], device,
            duration_sec=duration_sec,
            num_windows=num_windows,
            evoked_band=evoked_band,
            induced_band=induced_band,
            k_surr=int(module['eval_surrogate_k']),
            seed=seed + i * 1000,
        )
        m_row = {}
        for vk, vz in views_z.items():
            pred_v = vz.argmax(-1).numpy()
            if vk == 'broadband':
                predictions[name] = pred_v
            elif i == 1:
                predictions[f'{name}_{vk}'] = pred_v
            m_row[vk] = p.metrics(split['y_test'], pred_v)
            m_row[f'{vk}_ece'] = ece_from_logits(vz, y_test_t)
            m_row[f'{vk}_entropy'] = _mean_entropy_norm(vz)
        measured[name] = m_row

        baseline = p.prediction(refs[i]['path'], name)[2]
        verification[name] = dict(
            differing_predictions_vs_ce=int(np.count_nonzero(predictions[name] != baseline)),
            delta_vs_ce=m_row['broadband']['accuracy'] - p.metrics(split['y_test'], baseline)['accuracy'],
        )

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
        architecture=architecture,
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
