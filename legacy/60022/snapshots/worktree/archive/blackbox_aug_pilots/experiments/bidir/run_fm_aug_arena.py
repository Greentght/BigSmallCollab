"""Isolated subject worker executing all 3 routes (7 arms) with exact Teacher CE replay."""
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
from collab.fm_aug_arena import (
    apply_scaled_phase_surrogate,
    ece_from_logits,
    entropy_gated_kl,
    generate_cbramod_mae_bank,
    make_paired_mixup,
    preserve_bn_running_stats,
    sample_shared_phases,
    select_route1_indices,
    temporary_eval,
)
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import fm_aug_arena_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def _build_opt(model, native):
    opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
    return opt_cls(
        model.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )


def _train_teacher_ce(t_name, dataset, split, classes, seed, device, t_ref, protocol):
    """Train Teacher with exact native CE replay (100 epochs), then freeze in eval mode."""
    adapter, model, stream, trace = build_ce_replay(t_name, dataset, split, classes, seed, device, t_ref, protocol)
    x_cal, x_test, prep = f.prepare_input(t_name, dataset, split, adapter)
    native = t_ref['parameters']
    opt = _build_opt(model, native)
    batch_size = int(native['batch_size'])
    label_smoothing = float(native['label_smoothing'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    gen = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

    for epoch in range(100):
        model.train()
        order = torch.randperm(len(labels), generator=gen)
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                z = adapter.forward(model, x_cal[rows].to(device))[1]
            y = labels[rows].to(device)
            loss = F.cross_entropy(z, y, label_smoothing=label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), native['clip_grad_norm'])
            opt.step()
        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor

    model.eval()
    t_parts = []
    with torch.no_grad():
        for chunk in x_test.split(batch_size):
            t_parts.append(adapter.forward(model, chunk.to(device))[1].argmax(-1).cpu())
    t_pred = torch.cat(t_parts).numpy()
    return adapter, model, x_cal, x_test, t_pred, trace, prep


@torch.no_grad()
def _build_route1_bank(t_adapter, t_model, x_t_cal, x_s_cal, batch_size, device, cfg, seed):
    """Pre-generate K=32 bin-aligned FTSurrogate candidates per trial + frozen Teacher KL scores."""
    n = len(x_s_cal)
    k_bank = int(cfg['r1_bank_size'])
    temp = float(cfg['r1_teacher_temp'])
    t_flat = x_t_cal.reshape(n, x_t_cal.shape[1], -1).shape[-1]
    s_flat = x_s_cal.reshape(n, x_s_cal.shape[1], -1).shape[-1]
    max_bins = max(t_flat, s_flat) // 2 + 1

    # Clean teacher probabilities at temperature T on calibration split
    t_clean_chunks = []
    for start in range(0, n, batch_size):
        zt = t_adapter.forward(t_model, x_t_cal[start:start + batch_size].to(device))[1].float()
        t_clean_chunks.append(F.softmax(zt / temp, dim=-1).cpu())
    p_clean = torch.cat(t_clean_chunks, dim=0)  # [N, K_cls]

    # Cycle across 8 diverse phase-surrogate specs (4 full-band magnitudes + 2 keep-ind + 2 keep-evk)
    specs = [
        (0.25, None), (0.50, None), (0.75, None), (1.00, None),
        (0.50, (8.0, 30.0)), (1.00, (8.0, 30.0)),
        (0.50, (0.5, 8.0)), (1.00, (0.5, 8.0)),
    ]
    gen = torch.Generator(device=device).manual_seed(int(seed) + int(cfg['seed_offset']) + 101)
    s_bank = torch.empty((n, k_bank) + tuple(x_s_cal.shape[1:]), dtype=torch.float32)
    t_kl = torch.empty((n, k_bank), dtype=torch.float32)

    for k in range(k_bank):
        mag, keep_band = specs[k % len(specs)]
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            xt = x_t_cal[start:end].to(device)
            xs = x_s_cal[start:end].to(device)
            phi = sample_shared_phases(end - start, max_bins, device, generator=gen)
            xt_c = apply_scaled_phase_surrogate(xt, shared_phases=phi, magnitude=mag, keep_band_hz=keep_band)
            xs_c = apply_scaled_phase_surrogate(xs, shared_phases=phi, magnitude=mag, keep_band_hz=keep_band)
            zt_c = t_adapter.forward(t_model, xt_c)[1].float()
            log_p_c = F.log_softmax(zt_c / temp, dim=-1)
            kl = F.kl_div(log_p_c, p_clean[start:end].to(device), reduction='none').sum(dim=-1)
            s_bank[start:end, k] = xs_c.cpu()
            t_kl[start:end, k] = kl.cpu()

    diag = dict(
        bank_size=k_bank,
        teacher_kl_mean=float(t_kl.mean()),
        teacher_kl_std=float(t_kl.std()),
        teacher_kl_p25=float(t_kl.quantile(0.25)),
        teacher_kl_p75=float(t_kl.quantile(0.75)),
    )
    return s_bank, t_kl, diag


def _run_student_arm(
    arm, s_name, dataset, split, classes, seed, device, s_ref, protocol, cfg,
    *, t_adapter, t_model, x_t_cal, r1_bank, r1_tkl, r2_recon_bank, r2_zero_bank,
):
    """Run one completely isolated student arm from exact frozen CE initialization."""
    t0 = time.monotonic()
    adapter, model, stream, trace = build_ce_replay(s_name, dataset, split, classes, seed, device, s_ref, protocol)
    x_cal, x_test, _ = f.prepare_input(s_name, dataset, split, adapter)
    native = s_ref['parameters']
    opt = _build_opt(model, native)
    batch_size = int(native['batch_size'])
    label_smoothing = float(native['label_smoothing'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    n_cal = len(labels)
    aug_w = float(cfg['aug_loss_weight'])

    order_gen = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
    # Identical per-route augmentation seed so route vs its matched control see exact same draws!
    route_tag = arm[1]  # '1', '2', or '3'
    aug_gen = torch.Generator(device=device).manual_seed(seed + int(cfg['seed_offset']) + int(route_tag) * 1000)

    r1_m = int(cfg['r1_sample_m'])
    r1_k = int(cfg['r1_bank_size'])
    r1_safe = float(cfg['r1_safe_fraction'])
    r2_k = int(cfg['r2_num_copies'])
    r3_alpha = float(cfg['r3_mixup_alpha'])
    r3_temp = float(cfg['r3_temperature'])
    r3_gate = bool(cfg['r3_use_entropy_gate'])

    arm_diag = {}
    sel_kls, sel_ces, mix_gates = [], [], []

    for epoch in range(100):
        model.train()
        order = torch.randperm(n_cal, generator=order_gen)
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            b = len(rows)
            xs = x_cal[rows].to(device)
            y = labels[rows].to(device)
            with stream.use(b):
                z_clean = adapter.forward(model, xs)[1]
            loss_clean = F.cross_entropy(z_clean, y, label_smoothing=label_smoothing)

            aux_seed = int(torch.randint(0, 2**31 - 1, (1,), device=device, generator=aug_gen).item())

            if arm in ('c1_rand_aug', 'c1_blind_hard_aug', 'r1_fm_hard_aug'):
                # Sample M=8 candidate indices per trial from the shared 32-candidate bank
                cand_idx = torch.randint(0, r1_k, (b, r1_m), device=device, generator=aug_gen)  # [B, M]
                cand_idx_cpu = cand_idx.cpu()
                rows_cpu = rows.cpu()
                # Gather [B, M, C, T] and [B, M] teacher KL
                ar_cpu = torch.arange(b).unsqueeze(1)
                cands = r1_bank[rows_cpu.unsqueeze(1), cand_idx_cpu].to(device)  # [B, M, C, T]
                cands_kl = r1_tkl[rows_cpu.unsqueeze(1), cand_idx_cpu].to(device)  # [B, M]

                if arm == 'c1_rand_aug':
                    pick_local = torch.zeros(b, dtype=torch.long, device=device)
                    sel_kls.append(float(cands_kl[:, 0].mean()))
                else:
                    # Score current student CE on all M candidates without touching BN or gradients
                    with torch.no_grad(), temporary_eval(model):
                        flat_c = cands.reshape(b * r1_m, *cands.shape[2:])
                        z_c = adapter.forward(model, flat_c)[1].reshape(b, r1_m, -1)
                        y_rep = y.unsqueeze(1).expand(b, r1_m)
                        ce_mat = F.cross_entropy(z_c.reshape(b * r1_m, -1), y_rep.reshape(-1), reduction='none').reshape(b, r1_m)
                    mode = 'fm_hard' if arm == 'r1_fm_hard_aug' else 'blind_hard'
                    pick_local, st = select_route1_indices(ce_mat, cands_kl, mode=mode, safe_fraction=r1_safe)
                    sel_kls.append(float(st['mean_selected_kl']))
                    sel_ces.append(float(st['mean_selected_ce']))

                x_aug = cands[torch.arange(b, device=device), pick_local]
                with torch.random.fork_rng(devices=[device.index]), preserve_bn_running_stats(model):
                    torch.manual_seed(aux_seed)
                    torch.cuda.manual_seed(aux_seed)
                    z_aug = adapter.forward(model, x_aug)[1]
                loss_aug = F.cross_entropy(z_aug, y, label_smoothing=label_smoothing)
                loss = (1.0 - aug_w) * loss_clean + aug_w * loss_aug

            elif arm in ('c2_mask_zero', 'r2_mae_recon'):
                bank = r2_recon_bank if arm == 'r2_mae_recon' else r2_zero_bank
                copy_idx = torch.randint(0, r2_k, (b,), device=device, generator=aug_gen).cpu()
                x_aug = bank[copy_idx, rows.cpu()].to(device)
                with torch.random.fork_rng(devices=[device.index]), preserve_bn_running_stats(model):
                    torch.manual_seed(aux_seed)
                    torch.cuda.manual_seed(aux_seed)
                    z_aug = adapter.forward(model, x_aug)[1]
                loss_aug = F.cross_entropy(z_aug, y, label_smoothing=label_smoothing)
                loss = (1.0 - aug_w) * loss_clean + aug_w * loss_aug

            elif arm in ('c3_lin_mixup', 'r3_fm_mixup'):
                xt = x_t_cal[rows].to(device) if arm == 'r3_fm_mixup' else None
                xs_mix, xt_mix, y_perm, lam = make_paired_mixup(
                    xs, y, xt, alpha=r3_alpha, generator=aug_gen
                )
                with torch.random.fork_rng(devices=[device.index]), preserve_bn_running_stats(model):
                    torch.manual_seed(aux_seed)
                    torch.cuda.manual_seed(aux_seed)
                    z_mix = adapter.forward(model, xs_mix)[1]

                if arm == 'c3_lin_mixup':
                    ce_a = F.cross_entropy(z_mix, y, reduction='none', label_smoothing=label_smoothing)
                    ce_b = F.cross_entropy(z_mix, y_perm, reduction='none', label_smoothing=label_smoothing)
                    loss_aug = (lam * ce_a + (1.0 - lam) * ce_b).mean()
                else:
                    with torch.no_grad():
                        zt_mix = t_adapter.forward(t_model, xt_mix)[1]
                    loss_aug, g_val = entropy_gated_kl(
                        zt_mix, z_mix, temperature=r3_temp, use_entropy_gate=r3_gate
                    )
                    mix_gates.append(g_val)
                loss = (1.0 - aug_w) * loss_clean + aug_w * loss_aug
            else:
                raise ValueError(f'Unknown arm: {arm}')

            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in {arm}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), native['clip_grad_norm'])
            opt.step()

        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor

    # Pure unmodified 1-pass test evaluation (0 extra params, 0 extra FLOPs)
    model.eval()
    chunks = []
    with torch.no_grad():
        for chunk in x_test.split(batch_size):
            chunks.append(adapter.forward(model, chunk.to(device))[1].detach().cpu())
    z_test = torch.cat(chunks, dim=0)
    pred = z_test.argmax(-1).numpy()
    y_test = split['y_test']
    m = p.metrics(y_test, pred)
    ece = ece_from_logits(z_test, torch.as_tensor(y_test, dtype=torch.long))
    if sel_kls:
        arm_diag['mean_selected_teacher_kl'] = float(np.mean(sel_kls))
    if sel_ces:
        arm_diag['mean_selected_student_ce'] = float(np.mean(sel_ces))
    if mix_gates:
        arm_diag['mean_mixup_gate'] = float(np.mean(mix_gates))

    return dict(
        metrics=m,
        ece=ece,
        wall_seconds=time.monotonic() - t0,
        diagnostics=arm_diag,
    ), pred, trace


def run_job(spec, gpu, out):
    if out != p.folder(spec) or spec != p.job(**spec):
        raise ValueError('Unauthorized arena output or invalid job spec')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if p.validate_job(frozen, spec):
        return

    cfg = frozen['config']
    protocol = frozen['protocol']
    seed, subject, pair, dataset = (spec[k] for k in ('seed', 'subject', 'pair', 'dataset'))
    t_name, s_name = pair.split('_')
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.__version__ != '2.1.0+cu118' or os.getpriority(os.PRIO_PROCESS, 0) != 10:
        raise RuntimeError('Retained torch 2.1.0+cu118 and effective nice=10 required')

    random.seed(seed)
    np.random.seed(seed)
    started = time.monotonic()
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    refs = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce']
    for name in (t_name, s_name):
        for field, value in (
            ('source_manifest_sha256', source.source_manifest_sha256),
            ('train_uid_sha256', f.uid_hash(cal_uids)),
            ('test_uid_sha256', f.uid_hash(test_uids)),
        ):
            if value != refs[name]['identity'][field]:
                raise ValueError('Broadband source or frozen split changed')

    # Step 1: Fine-tune Teacher ONCE with exact native CE replay, then freeze.
    t_adapter, t_model, x_t_cal, _x_t_test, t_pred, t_trace, t_prep = _train_teacher_ce(
        t_name, dataset, split, classes, seed, device, refs[t_name], protocol
    )
    t_base = p.prediction(refs[t_name]['path'], t_name)[2]
    if int(np.count_nonzero(t_pred != t_base)) != 0:
        raise RuntimeError(f'Teacher CE parity failed on {pair} {dataset} s{subject}')

    # Prepare student input once for bank generation
    s_adapter_tmp, s_model_tmp, _stmp, s_trace_ref = build_ce_replay(
        s_name, dataset, split, classes, seed, device, refs[s_name], protocol
    )
    x_s_cal, _x_s_test, s_prep = f.prepare_input(s_name, dataset, split, s_adapter_tmp)
    del s_model_tmp

    # Step 2: Build Route 1 (32-candidate Teacher-KL bank) and Route 2 (16-copy Pretrained CBraMod MAE bank)
    r1_bank, r1_tkl, r1_diag = _build_route1_bank(
        t_adapter, t_model, x_t_cal, x_s_cal, int(refs[t_name]['parameters']['batch_size']), device, cfg, seed
    )
    r2_recon_bank, r2_zero_bank, r2_diag = generate_cbramod_mae_bank(
        x_s_cal,
        config.weight_path('cbramod'),
        device,
        num_copies=int(cfg['r2_num_copies']),
        mask_ratio=float(cfg['r2_mask_ratio']),
        operating_std=float(cfg['r2_operating_std']),
        batch_size=int(refs[t_name]['parameters']['batch_size']),
        seed=seed,
    )

    # Step 3: Run all 7 isolated student arms
    arms_out = {}
    preds = {t_name: t_pred}
    for arm in p.ARMS:
        res_arm, pred_arm, trace_arm = _run_student_arm(
            arm, s_name, dataset, split, classes, seed, device, refs[s_name], protocol, cfg,
            t_adapter=t_adapter,
            t_model=t_model,
            x_t_cal=x_t_cal,
            r1_bank=r1_bank,
            r1_tkl=r1_tkl,
            r2_recon_bank=r2_recon_bank,
            r2_zero_bank=r2_zero_bank,
        )
        if trace_arm != s_trace_ref:
            raise RuntimeError(f'Student initial trace mismatch on {arm}')
        arms_out[arm] = res_arm
        preds[arm] = pred_arm
        print(
            f'{pair} {dataset} s{subject} {arm}: acc={res_arm["metrics"]["accuracy"]:.2f}% '
            f'({res_arm["wall_seconds"]:.1f}s)',
            flush=True,
        )

    identity = dict(
        parameters={n: refs[n]['parameters'] for n in (t_name, s_name)},
        initial={t_name: t_trace, s_name: s_trace_ref},
        preprocessing={t_name: t_prep, s_name: s_prep},
        protocol=protocol,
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
    result = dict(
        job=spec,
        identity=identity,
        config=cfg,
        pair=pair,
        dataset=dataset,
        subject=subject,
        seed=seed,
        teacher_metrics=p.metrics(split['y_test'], t_pred),
        bank_diagnostics=dict(route1=r1_diag, route2=r2_diag),
        arms=arms_out,
        wall_seconds=time.monotonic() - started,
    )
    np.savez_compressed(
        out / 'predictions.npz',
        uids=np.asarray(test_uids, dtype=str),
        y=split['y_test'],
        **preds,
    )
    f.write_json(out / 'evaluation.json', result)
    p.validate_result(frozen, spec)
    f.write_json(
        out / 'completion.json',
        dict(
            evaluation_sha256=f.sha(out / 'evaluation.json'),
            predictions_sha256=f.sha(out / 'predictions.npz'),
            job=spec,
        ),
    )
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
