"""Isolated Stage 1 (CBraMod+TASTEFUL) and Stage 2 (student two-level alignment) worker."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import math
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.direct_fc_kd import effective_kd_weight, gradient_probe
from collab.tasteful_align import (
    CBraModLayerCapture,
    CBraModTASTEFULHead,
    StudentSpatialSaliencyHook,
    StudentTemporalFeatureHead,
    TwoLevelTASTEFULAlignLoss,
    batch_spearman,
    extract_tasteful_saliency,
)
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import tasteful_pilot_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def _setup_runtime(gpu: int, seed: int) -> torch.device:
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.__version__ != '2.1.0+cu118' or os.getpriority(os.PRIO_PROCESS, 0) != 10:
        raise RuntimeError('Retained CE torch 2.1.0+cu118 environment and effective nice=10 required')
    random.seed(seed)
    np.random.seed(seed)
    return device


def _save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix('.pt.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def _saliency_summary(p_ch: np.ndarray, p_t: np.ndarray) -> dict:
    ch = np.clip(p_ch.astype(np.float64), 1e-12, 1.0)
    tm = np.clip(p_t.astype(np.float64), 1e-12, 1.0)
    ch_ent = float((-(ch * np.log(ch)).sum(axis=-1)).mean())
    tm_ent = float((-(tm * np.log(tm)).sum(axis=-1)).mean())
    core_roi = float(ch[:, list(p.CORE_MOTOR_IDX)].sum(axis=-1).mean())
    broad_roi = float(ch[:, list(p.BROAD_MOTOR_IDX)].sum(axis=-1).mean())
    mean_ch = ch.mean(axis=0)
    top5 = [p.BNCI14001_CHANNELS[int(i)] for i in np.argsort(-mean_ch)[:5]]
    return dict(
        channel_entropy=ch_ent,
        channel_entropy_ratio=ch_ent / math.log(ch.shape[-1]),
        time_entropy=tm_ent,
        time_entropy_ratio=tm_ent / math.log(tm.shape[-1]),
        core_motor_roi_mass=core_roi,
        broad_motor_roi_mass=broad_roi,
        mean_window_weights=[float(v) for v in tm.mean(axis=0)],
        mean_channel_weights=[float(v) for v in mean_ch],
        top5_channels=top5,
    )


def _extract_cbramod_layers(adapter, model, inputs: torch.Tensor, batch_size: int, device: torch.device) -> list[torch.Tensor]:
    model.eval()
    capture = CBraModLayerCapture(model)
    per_layer: list[list[torch.Tensor]] = [[] for _ in range(capture.depth)]
    try:
        with torch.no_grad():
            for chunk in inputs.split(batch_size):
                adapter.forward(model, chunk.to(device))
                feats = capture.take(len(chunk))
                for idx, feat in enumerate(feats):
                    per_layer[idx].append(feat.cpu())
    finally:
        capture.close()
    return [torch.cat(chunks, dim=0) for chunks in per_layer]


def _train_tasteful_head(
    cal_layers: list[torch.Tensor],
    y_cal: torch.Tensor,
    test_layers: list[torch.Tensor],
    y_test: np.ndarray,
    classes: int,
    n_channels: int,
    tf_cfg: dict,
    seed: int,
    device: torch.device,
) -> dict:
    head_seed = int(seed + tf_cfg['probe_seed_offset'])
    with f.initialization_rng(head_seed, device):
        head = CBraModTASTEFULHead(
            num_classes=classes,
            in_channels=n_channels,
            depth=len(cal_layers),
            kv_dim=int(cal_layers[0].shape[-1]),
            q_dim=int(tf_cfg['q_dim']),
            num_heads=int(tf_cfg['num_heads']),
            num_prompts=int(tf_cfg['num_prompts']),
            pos_interval=int(tf_cfg['pos_interval']),
            init_values=float(tf_cfg['init_values']),
            dropout=float(tf_cfg['dropout']),
        ).to(device)

    opt = torch.optim.AdamW(
        head.parameters(),
        lr=float(tf_cfg['probe_lr']),
        weight_decay=float(tf_cfg['probe_wd']),
    )
    epochs = int(tf_cfg['probe_epochs'])
    bs = int(tf_cfg['probe_batch_size'])
    clip = float(tf_cfg['probe_clip'])
    gen = torch.Generator().manual_seed(head_seed + 17)
    n_cal = len(y_cal)

    cal_gpu = [layer.to(device) for layer in cal_layers]
    y_cal_gpu = y_cal.to(device)

    with f.initialization_rng(head_seed + 101, device):
        for epoch in range(epochs):
            head.train()
            order = torch.randperm(n_cal, generator=gen)
            for rows in order.split(bs):
                opt.zero_grad(set_to_none=True)
                logits, _, _ = head([layer[rows] for layer in cal_gpu])
                loss = F.cross_entropy(logits, y_cal_gpu[rows])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite TASTEFUL probe loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), clip)
                opt.step()
            factor = 0.5 * (1.0 + math.cos(math.pi * (epoch + 1) / epochs))
            for group in opt.param_groups:
                group['lr'] = float(tf_cfg['probe_lr']) * factor

    head.eval()
    with torch.no_grad():
        cal_logits_l, cal_z_l, cal_pct_l, cal_pch_l, cal_pt_l = [], [], [], [], []
        cal_pch_mid_l, cal_pt_mid_l = [], []
        for start in range(0, n_cal, bs):
            end = min(start + bs, n_cal)
            lg, z, am = head([layer[start:end] for layer in cal_gpu])
            p_ct, p_ch, p_t = extract_tasteful_saliency(am)
            _, p_ch_m, p_t_m = extract_tasteful_saliency(am, layer_indices=range(4, len(cal_layers)))
            cal_logits_l.append(lg.cpu())
            cal_z_l.append(z.cpu())
            cal_pct_l.append(p_ct.cpu())
            cal_pch_l.append(p_ch.cpu())
            cal_pt_l.append(p_t.cpu())
            cal_pch_mid_l.append(p_ch_m.cpu())
            cal_pt_mid_l.append(p_t_m.cpu())

        cal_logits = torch.cat(cal_logits_l, dim=0)
        cal_z = torch.cat(cal_z_l, dim=0)
        cal_pct = torch.cat(cal_pct_l, dim=0)
        cal_pch = torch.cat(cal_pch_l, dim=0)
        cal_pt = torch.cat(cal_pt_l, dim=0)
        cal_pch_mid = torch.cat(cal_pch_mid_l, dim=0)
        cal_pt_mid = torch.cat(cal_pt_mid_l, dim=0)

        p1 = F.softmax(cal_logits, dim=-1)
        ent = -(p1 * p1.clamp_min(1e-12).log()).sum(dim=-1)
        gate = (1.0 - ent / math.log(classes)).clamp(0.0, 1.0)

        test_logits_l, test_z_l, test_pch_l, test_pt_l = [], [], [], []
        n_test = len(y_test)
        for start in range(0, n_test, bs):
            end = min(start + bs, n_test)
            lg, z, am = head([layer[start:end].to(device) for layer in test_layers])
            _, p_ch, p_t = extract_tasteful_saliency(am)
            test_logits_l.append(lg.cpu())
            test_z_l.append(z.cpu())
            test_pch_l.append(p_ch.cpu())
            test_pt_l.append(p_t.cpu())

        test_logits = torch.cat(test_logits_l, dim=0)
        test_z = torch.cat(test_z_l, dim=0)
        test_pch = torch.cat(test_pch_l, dim=0)
        test_pt = torch.cat(test_pt_l, dim=0)

    cal_pred = cal_logits.argmax(-1).numpy()
    test_pred = test_logits.argmax(-1).numpy()
    return dict(
        params=sum(v.numel() for v in head.parameters()),
        cal_metrics=p.metrics(y_cal.numpy(), cal_pred),
        test_metrics=p.metrics(y_test, test_pred),
        test_pred=test_pred,
        mean_cal_gate=float(gate.mean().item()),
        cal_saliency=_saliency_summary(cal_pch.numpy(), cal_pt.numpy()),
        cal_saliency_middeep=_saliency_summary(cal_pch_mid.numpy(), cal_pt_mid.numpy()),
        test_saliency=_saliency_summary(test_pch.numpy(), test_pt.numpy()),
        arrays=dict(
            z_tf=cal_z.numpy().astype(np.float32),
            p_ch=cal_pch.numpy().astype(np.float32),
            p_t=cal_pt.numpy().astype(np.float32),
            p_ct=cal_pct.numpy().astype(np.float32),
            tf_logits=cal_logits.numpy().astype(np.float32),
            entropy_gate=gate.numpy().astype(np.float32),
            z_tf_test=test_z.numpy().astype(np.float32),
            p_ch_test=test_pch.numpy().astype(np.float32),
            p_t_test=test_pt.numpy().astype(np.float32),
        ),
    )


def run_stage1(spec: dict, gpu: int, out: Path) -> dict:
    if out != p.folder(spec) or spec != p.stage1_job(spec['subject'], spec['seed']):
        raise ValueError('Unauthorized Stage 1 output or spec')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if p.validate_job(frozen, spec):
        return p.read(out / 'evaluation.json')

    protocol = frozen['protocol']
    subject, seed, dataset = spec['subject'], spec['seed'], spec['dataset']
    device = _setup_runtime(gpu, seed)
    started = time.monotonic()

    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    n_channels = int(split['x_cal_raw'].shape[1])
    ref = frozen['references'][p.ref_key('cbramod_ifnet', dataset, subject, seed)]['ce']['cbramod']
    for field, value in (
        ('source_manifest_sha256', source.source_manifest_sha256),
        ('train_uid_sha256', f.uid_hash(cal_uids)),
        ('test_uid_sha256', f.uid_hash(test_uids)),
    ):
        if value != ref['identity'][field]:
            raise ValueError('Broadband source or frozen split changed')

    adapter, model, stream, trace = build_ce_replay('cbramod', dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, prep = f.prepare_input('cbramod', dataset, split, adapter)
    native = ref['parameters']
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )
    batch_size = int(native['batch_size'])
    tf_cfg = frozen['parameters']['stage1_teacher'][dataset]['cbramod']['tasteful']

    # First evaluate diagnostic T2_diag (official pretrained frozen CBraMod + TASTEFUL, 0 backbone FT).
    with f.initialization_rng(seed + int(tf_cfg['probe_seed_offset']) + 503, device):
        t2_cal_layers = _extract_cbramod_layers(adapter, model, x_cal, batch_size, device)
        t2_test_layers = _extract_cbramod_layers(adapter, model, x_test, batch_size, device)
    y_cal_t = torch.as_tensor(split['y_cal'], dtype=torch.long)
    t2_diag = _train_tasteful_head(
        t2_cal_layers, y_cal_t, t2_test_layers, split['y_test'],
        classes, n_channels, tf_cfg, seed, device,
    )
    del t2_cal_layers, t2_test_layers

    # Exact native CBraMod CE replay (100 epochs).
    identity = dict(
        parameters=dict(cbramod=ref['parameters']),
        initial=dict(cbramod=trace),
        preprocessing=dict(cbramod=prep),
        protocol=protocol,
        tasteful=tf_cfg,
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

    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
    state_path = out / 'training_state.pt'
    start = 0
    if state_path.exists():
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        if st['identity'] != identity:
            raise ValueError('Stage 1 resume identity changed')
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['optimizer'])
        stream.load(st['stream'])
        generator.set_state(st['sampler'])
        start = int(st['epoch'])

    for epoch in range(start, 100):
        model.train()
        order = torch.randperm(len(y_cal_t), generator=generator)
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                z = adapter.forward(model, x_cal[rows].to(device))[1]
            y = y_cal_t[rows].to(device)
            ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(native['clip_grad_norm']))
            opt.step()
        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor
        if (epoch + 1) % 20 == 0 and epoch + 1 < 100:
            _save_state(state_path, dict(
                identity=identity, epoch=epoch + 1,
                model=model.state_dict(), optimizer=opt.state_dict(),
                stream=stream.save(), sampler=generator.get_state(),
            ))
        f.write_json(out / 'progress.json', dict(stage='stage1', epoch=epoch + 1, epochs=100, gpu=gpu))

    # Verify exact parity with frozen Teacher CE.
    model.eval()
    parts = []
    with torch.no_grad():
        for chunk in x_test.split(batch_size):
            z = adapter.forward(model, chunk.to(device))[1]
            parts.append(z.argmax(-1).cpu())
    teacher_pred = torch.cat(parts).numpy()
    _, _, baseline = p.prediction(ref['path'], 'cbramod')
    differing = int(np.count_nonzero(teacher_pred != baseline))
    if differing != 0:
        raise ValueError(f'Stage 1 CBraMod teacher deviated from frozen CE by {differing} predictions')
    teacher_metrics = p.metrics(split['y_test'], teacher_pred)

    # Freeze FT CBraMod, extract 12-layer x_resi, and train T1 TASTEFUL head.
    for param in model.parameters():
        param.requires_grad = False
    t1_cal_layers = _extract_cbramod_layers(adapter, model, x_cal, batch_size, device)
    t1_test_layers = _extract_cbramod_layers(adapter, model, x_test, batch_size, device)
    t1 = _train_tasteful_head(
        t1_cal_layers, y_cal_t, t1_test_layers, split['y_test'],
        classes, n_channels, tf_cfg, seed, device,
    )

    np.savez_compressed(
        out / 'targets.npz',
        cal_uids=np.asarray(cal_uids, dtype=str),
        y_cal=split['y_cal'],
        test_uids=np.asarray(test_uids, dtype=str),
        **t1['arrays'],
    )
    np.savez_compressed(
        out / 'predictions.npz',
        uids=np.asarray(test_uids, dtype=str),
        y=split['y_test'],
        cbramod=teacher_pred,
        t1_tasteful=t1['test_pred'],
        t2_frozen_tasteful=t2_diag['test_pred'],
    )
    result = dict(
        job=spec,
        identity=identity,
        dataset=dataset,
        subject=subject,
        seed=seed,
        evaluation_scope='test',
        models=dict(
            cbramod=teacher_metrics,
            t1_tasteful=t1['test_metrics'],
            t2_frozen_tasteful=t2_diag['test_metrics'],
        ),
        calibration_metrics=dict(
            t1_tasteful=t1['cal_metrics'],
            t2_frozen_tasteful=t2_diag['cal_metrics'],
        ),
        saliency=dict(
            t1_cal=t1['cal_saliency'],
            t1_cal_middeep=t1['cal_saliency_middeep'],
            t1_test=t1['test_saliency'],
            t2_cal=t2_diag['cal_saliency'],
            t2_test=t2_diag['test_saliency'],
        ),
        tasteful_parameters=t1['params'],
        mean_cal_gate=dict(t1=t1['mean_cal_gate'], t2=t2_diag['mean_cal_gate']),
        verification=dict(
            cbramod=dict(
                differing_predictions_vs_ce=differing,
                delta_vs_ce=teacher_metrics['accuracy'] - p.metrics(split['y_test'], baseline)['accuracy'],
            )
        ),
        wall_seconds=time.monotonic() - started,
    )
    f.write_json(out / 'evaluation.json', result)
    p.validate_stage1_result(frozen, spec)
    f.write_json(
        out / 'completion.json',
        dict(
            evaluation_sha256=f.sha(out / 'evaluation.json'),
            predictions_sha256=f.sha(out / 'predictions.npz'),
            targets_sha256=f.sha(out / 'targets.npz'),
            job=spec,
        ),
    )
    state_path.unlink(missing_ok=True)
    print(
        f'stage1 {dataset} s{subject} seed{seed}: '
        f'CBraMod_CE={teacher_metrics["accuracy"]:.2f} '
        f'T1_TF={t1["test_metrics"]["accuracy"]:.2f} '
        f'T2_Frozen_TF={t2_diag["test_metrics"]["accuracy"]:.2f}',
        flush=True,
    )
    return result


def run_stage2(spec: dict, gpu: int, out: Path) -> dict:
    if out != p.folder(spec) or spec != p.stage2_job(
        spec['pair'], spec['dataset'], spec['arm'], spec['subject'], spec['seed'], spec['parity']
    ):
        raise ValueError('Unauthorized Stage 2 output or spec')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if p.validate_job(frozen, spec):
        return p.read(out / 'evaluation.json')

    s1_spec = p.stage1_job(spec['subject'], spec['seed'])
    if not p.validate_job(frozen, s1_spec):
        raise RuntimeError(f'Stage 1 teacher targets missing or unverified for {s1_spec}')
    targets_path = p.folder(s1_spec) / 'targets.npz'

    module = p.expected_module(frozen, spec)
    protocol = frozen['protocol']
    pair, dataset, subject, seed = spec['pair'], spec['dataset'], spec['subject'], spec['seed']
    student_name = pair.split('_')[1]
    device = _setup_runtime(gpu, seed)
    started = time.monotonic()

    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    n_channels = int(split['x_cal_raw'].shape[1])
    ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][student_name]
    for field, value in (
        ('source_manifest_sha256', source.source_manifest_sha256),
        ('train_uid_sha256', f.uid_hash(cal_uids)),
        ('test_uid_sha256', f.uid_hash(test_uids)),
    ):
        if value != ref['identity'][field]:
            raise ValueError('Broadband source or frozen split changed')

    with np.load(targets_path, allow_pickle=False) as td:
        if not np.array_equal(td['cal_uids'], np.asarray(cal_uids, dtype=str)):
            raise ValueError('Stage 1 calibration UID alignment mismatch')
        if not np.array_equal(td['test_uids'], np.asarray(test_uids, dtype=str)):
            raise ValueError('Stage 1 test UID alignment mismatch')
        z_tf_cal = torch.as_tensor(td['z_tf'], dtype=torch.float32, device=device)
        p_ch_cal = torch.as_tensor(td['p_ch'], dtype=torch.float32, device=device)
        p_t_cal = torch.as_tensor(td['p_t'], dtype=torch.float32, device=device)
        gate_cal = torch.as_tensor(td['entropy_gate'], dtype=torch.float32, device=device)
        z_tf_test = torch.as_tensor(td['z_tf_test'], dtype=torch.float32, device=device)
        p_ch_test = torch.as_tensor(td['p_ch_test'], dtype=torch.float32, device=device)
        p_t_test = torch.as_tensor(td['p_t_test'], dtype=torch.float32, device=device)

    adapter, model, stream, trace = build_ce_replay(student_name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, prep = f.prepare_input(student_name, dataset, split, adapter)
    native = ref['parameters']
    opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
    opt = opt_cls(
        model.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    spatial_hook = StudentSpatialSaliencyHook(model, student_name, n_channels=n_channels, tau_s=float(module['tau_s']))
    aux_head = StudentTemporalFeatureHead(
        model,
        student_name,
        target_dim=int(module['q_dim']),
        seed=seed + int(module['head_seed_offset']) + int(protocol['model_seed_offsets'][student_name]),
        target_steps=int(module['target_steps']),
        hidden_dim=int(module['hidden_dim']),
        tau_t=float(module['tau_t']),
    ).to(device)
    aux_opt = torch.optim.AdamW(
        aux_head.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )
    rng_safe = torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))
    if not rng_safe:
        raise ValueError('Auxiliary head initialization perturbed native RNG')

    native_params = sum(v.numel() for v in model.parameters())
    aux_params = sum(v.numel() for v in aux_head.parameters())

    identity = dict(
        parameters={student_name: ref['parameters']},
        initial={student_name: trace},
        preprocessing={student_name: prep},
        protocol=protocol,
        module=module,
        stage1_targets_sha256=f.sha(targets_path),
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

    crit = TwoLevelTASTEFULAlignLoss(
        target_mode=module['target_mode'],
        use_entropy_gate=bool(module['use_entropy_gate']),
    )
    batch_size = int(native['batch_size'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

    state_path = out / 'training_state.pt'
    start, history, diagnostics = 0, [], []
    if state_path.exists():
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        if st['identity'] != identity:
            raise ValueError('Stage 2 resume identity changed')
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['optimizer'])
        aux_head.load_state_dict(st['aux_head'])
        aux_opt.load_state_dict(st['aux_optimizer'])
        stream.load(st['stream'])
        generator.set_state(st['sampler'])
        start, history, diagnostics = int(st['epoch']), st['history'], st['diagnostics']

    base_l_feat = float(module['lambda_feat'])
    base_l_space = float(module['lambda_space'])
    base_l_time = float(module['lambda_time'])
    has_any_align = (base_l_feat > 0.0) or (base_l_space > 0.0) or (base_l_time > 0.0)

    for epoch in range(start, 100):
        model.train()
        aux_head.train()
        order = torch.randperm(len(labels), generator=generator)
        ramp = effective_kd_weight(
            epoch + 1,
            kd_weight=1.0,
            warmup_epochs=int(module['warmup_epochs']),
            ramp_epochs=int(module['ramp_epochs']),
        )
        eff_feat = base_l_feat * ramp
        eff_space = base_l_space * ramp
        eff_time = base_l_time * ramp
        active_align = has_any_align and (eff_feat > 0.0 or eff_space > 0.0 or eff_time > 0.0)

        total_loss = 0.0
        for bi, rows in enumerate(order.split(batch_size)):
            opt.zero_grad(set_to_none=True)
            aux_opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                z = adapter.forward(model, x_cal[rows].to(device))[1]
            y = labels[rows].to(device)
            main_ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))

            sample_diag = (bi == 0) and ((epoch + 1) in p.DIAGNOSTIC_EPOCHS)
            if active_align:
                log_p_ch, _ = spatial_hook.take_log_probs(len(rows))
                log_p_t, _, proj = aux_head.take(len(rows))
                align_loss, diag = crit(
                    proj, log_p_ch, log_p_t,
                    z_tf_cal[rows], p_ch_cal[rows], p_t_cal[rows], gate_cal[rows],
                    eff_feat, eff_space, eff_time,
                    compute_diagnostics=sample_diag,
                )
            elif sample_diag:
                with torch.no_grad():
                    log_p_ch, _ = spatial_hook.take_log_probs(len(rows))
                    log_p_t, _, proj = aux_head.take(len(rows))
                    _, diag = crit(
                        proj, log_p_ch, log_p_t,
                        z_tf_cal[rows], p_ch_cal[rows], p_t_cal[rows], gate_cal[rows],
                        0.0, 0.0, 0.0,
                        compute_diagnostics=True,
                    )
                align_loss = None
            else:
                # Clear hooks without creating extra graph ops at zero alignment weight.
                spatial_hook._captured = {k: None for k in spatial_hook._captured}
                aux_head._feature = None
                align_loss, diag = None, {}

            if sample_diag:
                grad_info = (
                    gradient_probe(main_ce, align_loss, model)
                    if active_align and align_loss.requires_grad
                    else dict(gradient_parameter=None, main_gradient_norm=None, kd_gradient_norm=0.0, grad_cosine=None, kd_to_main_ratio=0.0)
                )
                diagnostics.append(dict(
                    epoch=epoch + 1,
                    scope='calibration_training_batch',
                    batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),
                    main_ce=float(main_ce.detach().item()),
                    ramp=float(ramp),
                    eff_feat=float(eff_feat),
                    eff_space=float(eff_space),
                    eff_time=float(eff_time),
                    **grad_info,
                    **diag,
                ))

            # Exact native CE backward at zero effective weight (preserves bitwise parity).
            loss = main_ce + align_loss if active_align else main_ce
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite Stage 2 loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(native['clip_grad_norm']))
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite student gradient')
            opt.step()
            if active_align and (eff_feat > 0.0 or eff_time > 0.0):
                torch.nn.utils.clip_grad_norm_(aux_head.parameters(), float(module['aux_clip']))
                aux_opt.step()
            total_loss += float(loss.detach().item()) * len(rows)

        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor
        for group in aux_opt.param_groups:
            group['lr'] = float(native['lr']) * factor
        history.append(dict(epoch=epoch + 1, student_loss=total_loss / len(labels)))
        if (epoch + 1) % 25 == 0 and epoch + 1 < 100:
            _save_state(state_path, dict(
                identity=identity, epoch=epoch + 1, history=history, diagnostics=diagnostics,
                model=model.state_dict(), optimizer=opt.state_dict(),
                aux_head=aux_head.state_dict(), aux_optimizer=aux_opt.state_dict(),
                stream=stream.save(), sampler=generator.get_state(),
            ))
        f.write_json(out / 'progress.json', dict(stage='stage2', epoch=epoch + 1, epochs=100, gpu=gpu))

    # Post-hoc alignment diagnostics on calibration & test (hooks still attached, eval no_grad).
    model.eval()
    aux_head.eval()
    def _eval_alignment(x_tensor, z_t, ch_t, tm_t):
        log_ch_l, log_t_l, proj_l = [], [], []
        with torch.no_grad():
            for chunk in x_tensor.split(batch_size):
                adapter.forward(model, chunk.to(device))
                l_ch, _ = spatial_hook.take_log_probs(len(chunk))
                l_t, _, pr = aux_head.take(len(chunk))
                log_ch_l.append(l_ch)
                log_t_l.append(l_t)
                proj_l.append(pr)
        log_ch = torch.cat(log_ch_l, dim=0)
        log_t = torch.cat(log_t_l, dim=0)
        pr_all = torch.cat(proj_l, dim=0)
        p_ch_hat = log_ch.exp()
        p_t_hat = log_t.exp()
        sal = _saliency_summary(p_ch_hat.cpu().numpy(), p_t_hat.cpu().numpy())
        return dict(
            space_kl=float(F.kl_div(log_ch, ch_t, reduction='none').sum(-1).mean().item()),
            space_spearman=batch_spearman(p_ch_hat, ch_t),
            time_kl=float(F.kl_div(log_t, tm_t, reduction='none').sum(-1).mean().item()),
            feat_cos_real=float(F.cosine_similarity(pr_all, z_t, dim=-1).mean().item()),
            feat_cos_shuffled=float(F.cosine_similarity(pr_all, z_t.roll(1, dims=0), dim=-1).mean().item()),
            saliency=sal,
        )

    alignment_eval = dict(
        calibration=_eval_alignment(x_cal, z_tf_cal, p_ch_cal, p_t_cal),
        test_posthoc=_eval_alignment(x_test, z_tf_test, p_ch_test, p_t_test),
    )

    # Detach ALL hooks before final native inference evaluation -> strictly zero overhead.
    spatial_hook.close()
    aux_head.close()
    hooks_remaining = sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        for m in model.modules()
    )
    eval_params = sum(v.numel() for v in model.parameters())
    if hooks_remaining != 0 or eval_params != native_params:
        raise RuntimeError('Native student inference graph was not cleanly restored')

    parts = []
    with torch.no_grad():
        for chunk in x_test.split(batch_size):
            z = adapter.forward(model, chunk.to(device))[1]
            parts.append(z.argmax(-1).cpu())
    pred = torch.cat(parts).numpy()
    measured = p.metrics(split['y_test'], pred)
    _, _, baseline = p.prediction(ref['path'], student_name)
    differing = int(np.count_nonzero(pred != baseline))
    verification = {
        student_name: dict(
            differing_predictions_vs_ce=differing,
            delta_vs_ce=measured['accuracy'] - p.metrics(split['y_test'], baseline)['accuracy'],
        )
    }
    if spec['parity'] and differing != 0:
        raise ValueError(f'Zero-weight parity failed on {pair} s{subject} seed{seed}: {differing} diffs')

    architecture = dict(
        student_parameters=native_params,
        training_auxiliary_parameters=aux_params,
        eval_extra_parameters=eval_params - native_params,
        eval_extra_inference_flops=0,
        eval_hooks_remaining=hooks_remaining,
        rng_unchanged_by_head_initialization=rng_safe,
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
        models={student_name: measured},
        diagnostics=diagnostics,
        alignment_eval=alignment_eval,
        architecture=architecture,
        verification=verification,
        wall_seconds=time.monotonic() - started,
    )
    np.savez_compressed(
        out / 'predictions.npz',
        uids=np.asarray(test_uids, dtype=str),
        y=split['y_test'],
        **{student_name: pred},
    )
    f.write_json(out / 'evaluation.json', result)
    f.write_json(out / 'training.json', dict(history=history))
    p.validate_stage2_result(frozen, spec)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    out = require_external_output(Path(args.folder))
    spec = p.read(out / 'job.json')
    try:
        with (out / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if spec['stage'] == 'stage1':
                run_stage1(spec, args.gpu, out)
            elif spec['stage'] == 'stage2':
                run_stage2(spec, args.gpu, out)
            else:
                raise ValueError(f'Unknown stage: {spec["stage"]}')
    except BaseException:
        f.write_json(
            out / 'failure.json',
            dict(pid=os.getpid(), error=traceback.format_exc(), updated_unix=time.time()),
        )
        raise


if __name__ == '__main__':
    main()
