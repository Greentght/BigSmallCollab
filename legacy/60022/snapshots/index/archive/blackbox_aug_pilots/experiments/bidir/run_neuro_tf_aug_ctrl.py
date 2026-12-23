"""Student-only no-teacher Aug-CE control worker (exact same 6 surrogate views)."""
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
from collab.direct_fc_kd import effective_kd_weight
from collab.neuro_tf_kd import (
    apply_spectral_band_surrogate,
    ece_from_logits,
    make_temporal_window_surrogates,
    preserve_bn_running_stats,
    sample_shared_phases,
)
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import neuro_tf_aug_ctrl_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def run_job(spec, gpu, out):
    if out != p.folder(spec) or spec != p.job(**spec):
        raise ValueError('Unauthorized Aug-CE output or invalid spec')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if p.validate_job(frozen, spec):
        return

    module = frozen['arms'][spec['arm']]
    protocol = frozen['protocol']
    seed, subject, pair, dataset = (spec[k] for k in ('seed', 'subject', 'pair', 'dataset'))
    s_name = pair.split('_')[1]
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
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][s_name]

    started = time.monotonic()
    for field, value in (
        ('source_manifest_sha256', source.source_manifest_sha256),
        ('train_uid_sha256', f.uid_hash(cal_uids)),
        ('test_uid_sha256', f.uid_hash(test_uids)),
    ):
        if value != ref['identity'][field]:
            raise ValueError('Broadband source or frozen split changed')

    adapter, model, stream, trace = build_ce_replay(s_name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, prep = f.prepare_input(s_name, dataset, split, adapter)
    native = ref['parameters']
    opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
    opt = opt_cls(
        model.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )

    identity = dict(
        parameters={s_name: native},
        initial={s_name: trace},
        preprocessing={s_name: prep},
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

    batch_size = int(native['batch_size'])
    label_smoothing = float(native['label_smoothing'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    n_cal = len(labels)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
    surr_gen = torch.Generator(device=device).manual_seed(seed + int(module['surrogate_seed_offset']))

    max_bins = x_cal.reshape(n_cal, x_cal.shape[1], -1).shape[-1] // 2 + 1
    duration_sec = float(module['duration_sec'])
    num_windows = int(module['num_windows'])
    evoked_band = tuple(float(v) for v in module['evoked_band_hz'])
    induced_band = tuple(float(v) for v in module['induced_band_hz'])

    for epoch in range(100):
        model.train()
        order = torch.randperm(n_cal, generator=generator)
        if module['mode'] == 'matched_schedule':
            eff = effective_kd_weight(
                epoch + 1,
                kd_weight=module['aug_weight'],
                warmup_epochs=module['warmup_epochs'],
                ramp_epochs=module['ramp_epochs'],
            )
        else:
            eff = float(module['aug_weight'])

        if eff > 0.0:
            phi_ind_all = sample_shared_phases(n_cal, max_bins, device, generator=surr_gen)
            phi_evk_all = sample_shared_phases(n_cal, max_bins, device, generator=surr_gen)
            phi_win_all = sample_shared_phases(n_cal, max_bins, device, generator=surr_gen)
        else:
            phi_ind_all = phi_evk_all = phi_win_all = None

        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            xs = x_cal[rows].to(device)
            y = labels[rows].to(device)
            with stream.use(len(rows)):
                z_broad = adapter.forward(model, xs)[1]
            main_ce = F.cross_entropy(z_broad, y, label_smoothing=label_smoothing)

            if eff > 0.0:
                si = apply_spectral_band_surrogate(
                    xs, duration_sec=duration_sec, keep_band_hz=induced_band, shared_phases=phi_ind_all[rows]
                )
                se = apply_spectral_band_surrogate(
                    xs, duration_sec=duration_sec, keep_band_hz=evoked_band, shared_phases=phi_evk_all[rows]
                )
                sw = make_temporal_window_surrogates(
                    xs, num_windows=num_windows, duration_sec=duration_sec, shared_phases=phi_win_all[rows]
                )
                aux_seed = int(torch.randint(0, 2**31 - 1, (1,), device=device, generator=surr_gen).item())
                with torch.random.fork_rng(devices=[device.index]), preserve_bn_running_stats(model):
                    torch.manual_seed(aux_seed)
                    torch.cuda.manual_seed(aux_seed)
                    z_ind = adapter.forward(model, si)[1]
                    z_evk = adapter.forward(model, se)[1]
                    z_wins = [adapter.forward(model, w)[1] for w in sw]

                ce_ind = F.cross_entropy(z_ind, y, label_smoothing=label_smoothing)
                ce_evk = F.cross_entropy(z_evk, y, label_smoothing=label_smoothing)
                ce_wins = sum(F.cross_entropy(zw, y, label_smoothing=label_smoothing) for zw in z_wins) / float(num_windows)

                if module['mode'] == 'matched_schedule':
                    # Exact same 1/3 broad + 1/3 spec + 1/3 temp balance as NeuroTF-KD, hard labels only
                    aug_loss = (1.0 / 3.0) * main_ce + (1.0 / 3.0) * (0.5 * (ce_ind + ce_evk)) + (1.0 / 3.0) * ce_wins
                    loss = main_ce + eff * aug_loss
                else:
                    # Standard equal-weight pure data augmentation across all 7 views
                    loss = (main_ce + ce_ind + ce_evk + float(num_windows) * ce_wins) / float(3 + num_windows)
            else:
                loss = main_ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), native['clip_grad_norm'])
            opt.step()

        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor

    model.eval()
    chunks = []
    with torch.no_grad():
        for chunk in x_test.split(batch_size):
            chunks.append(adapter.forward(model, chunk.to(device))[1].detach().cpu())
    z_test = torch.cat(chunks, dim=0)
    pred = z_test.argmax(-1).numpy()
    y_test = split['y_test']
    broad_m = p.metrics(y_test, pred)
    ece = ece_from_logits(z_test, torch.as_tensor(y_test, dtype=torch.long))
    baseline = p.prediction(ref['path'], s_name)[2]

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
        models={s_name: dict(broadband=broad_m, broadband_ece=ece)},
        verification={
            s_name: dict(
                differing_predictions_vs_ce=int(np.count_nonzero(pred != baseline)),
                delta_vs_ce=broad_m['accuracy'] - p.metrics(y_test, baseline)['accuracy'],
            )
        },
        wall_seconds=time.monotonic() - started,
    )
    np.savez_compressed(
        out / 'predictions.npz',
        uids=np.asarray(test_uids, dtype=str),
        y=y_test,
        **{s_name: pred},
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
