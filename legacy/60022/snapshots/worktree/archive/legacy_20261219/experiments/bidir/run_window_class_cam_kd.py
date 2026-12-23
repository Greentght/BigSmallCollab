"""WCC-KD: native CE replay teacher, exact standalone student CAM, class-axis KD."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
import argparse
import fcntl
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import config
from collab.window_class_cam_kd import (DetachedSpatialCAMProbe, WindowClassCAMKDLoss,
                                      TARGET_MODES, reparameterize_student_cam)
from collab.temporal_cam import TemporalCAM
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.protocol_utils import gradient_probe as _gradient_probe
from experiments.bidir.protocol_utils import load_ce_reference as _load_ce_reference
from experiments.bidir.protocol_utils import ramp as _ramp
from experiments.bidir.protocol_utils import save_state
from experiments.storage import require_external_output


def student_objective(main_ce, cam_ce, auxiliary, effective_weight, cam_weight=1.0):
    # Omit the graph entirely at zero: no hard-label gradient or AdamW update
    # reaches the CAM head during the zero-KD warmup.
    base = main_ce if cam_weight == 0 else main_ce + cam_weight * cam_ce
    return base if effective_weight == 0 else base + effective_weight * auxiliary


def effective_kd_weight(epoch, kd_weight=.5, warmup_epochs=10, ramp_epochs=10,
                        hold_end_epoch=None, decay_end_epoch=None):
    """One-based epochs; None endpoints preserve the exact historical flat ramp."""
    if (hold_end_epoch is None) != (decay_end_epoch is None):
        raise ValueError('Supply both hold_end_epoch and decay_end_epoch, or neither')
    if hold_end_epoch is not None:
        if hold_end_epoch < warmup_epochs + max(0, ramp_epochs) or decay_end_epoch <= hold_end_epoch:
            raise ValueError('Require ramp end <= hold end < decay end')
        if epoch >= decay_end_epoch:
            return 0.
        if epoch > hold_end_epoch:
            return kd_weight * .5 * (1. + math.cos(math.pi *
                    (epoch - hold_end_epoch) / (decay_end_epoch - hold_end_epoch)))
    return kd_weight * _ramp(epoch, warmup_epochs, ramp_epochs)


def run_job(pair, dataset, subject, seed, gpu, out_dir, target_mode='window_cam_kd',
            kd_weight=.5, temperature=4., warmup_epochs=10, ramp_epochs=10,
            hold_end_epoch=None, decay_end_epoch=None, recipe='v1', cam_weight=1.0):
    if recipe == 'v2_decayed':
        from experiments.bidir import window_class_cam_kd_v2_protocol as p
    elif recipe == 'v1':
        from experiments.bidir import window_class_cam_kd_protocol as p
    elif recipe == 'reparam_control':
        from experiments.bidir import wcc_reparam_control_protocol as p
    elif recipe == 'no_cam':
        from experiments.bidir import wcc_no_cam_protocol as p
    else:
        raise ValueError('Unknown WCC recipe')
    out_dir = require_external_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads((out_dir / 'job.json').read_text())
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if spec != p.job(pair, dataset, target_mode, subject, seed, spec['parity']):
        raise ValueError('Job identity mismatch')
    expected = p.expected_module(frozen, spec)
    if (kd_weight, temperature, warmup_epochs, ramp_epochs, hold_end_epoch, decay_end_epoch, cam_weight) != tuple(
            expected.get(k) for k in ('kd_weight', 'temperature', 'warmup_epochs', 'ramp_epochs',
                                     'hold_end_epoch', 'decay_end_epoch', 'cam_weight')):
        raise ValueError('Runner differs from fixed entry')
    effective_kd_weight(1, kd_weight, warmup_epochs, ramp_epochs, hold_end_epoch, decay_end_epoch)
    protocol = frozen['protocol']
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed); np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    names = pair.split('_')
    refs = [frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][name] for name in names]
    models, adapters, streams, inputs, tests, opts = [], [], [], [], [], []
    initial, preprocessing = {}, {}
    probe = s_cam = None
    started = time.monotonic()
    try:
        for name, ref in zip(names, refs):
            rid = ref['identity']
            if (source.source_manifest_sha256 != rid['source_manifest_sha256'] or
                    f.uid_hash(cal_uids) != rid['train_uid_sha256'] or f.uid_hash(test_uids) != rid['test_uid_sha256']):
                raise ValueError('Source/split differs from CE')
            a, m, stream, trace = build_ce_replay(name, dataset, split, classes, seed, device, ref, protocol)
            x, test, prep = f.prepare_input(name, dataset, split, a)
            adapters.append(a); models.append(m); streams.append(stream); inputs.append(x); tests.append(test)
            initial[name], preprocessing[name] = trace, prep
        probe = DetachedSpatialCAMProbe(models[0], names[0], classes, int(split['x_cal_raw'].shape[1]),
                    seed + 920003 + int(protocol['model_seed_offsets'][names[0]])).to(device)
        with f.initialization_rng(seed + 910007 + int(protocol['model_seed_offsets'][names[1]]), device):
            s_cam = TemporalCAM(models[1], names[1], classes).to(device)
        probe_opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
        crit = WindowClassCAMKDLoss(temperature, target_mode=target_mode)
        for i, ref in enumerate(refs):
            native = ref['parameters']
            params = list(models[i].parameters()) + (list(s_cam.parameters()) if i == 1 else [])
            cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
            opts.append(cls(params, lr=float(native['lr']), weight_decay=float(native['weight_decay']),
                            eps=float(native['optimizer_eps']), betas=tuple(native['optimizer_betas'])))
        batches = [int(ref['parameters']['batch_size']) for ref in refs]
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))
        module = dict(target_mode=target_mode, kd_weight=kd_weight, temperature=temperature,
                      warmup_epochs=warmup_epochs, ramp_epochs=ramp_epochs, cam_weight=cam_weight,
                      cam_head_seed_offset=910007, probe_lr=.001, probe_wd=.01,
                      probe_head_seed_offset=920003, target_steps=4, use_entropy_gate=True)
        if hold_end_epoch is not None:
            module.update(hold_end_epoch=hold_end_epoch, decay_end_epoch=decay_end_epoch)
        identity = dict(parameters={n: r['parameters'] for n, r in zip(names, refs)},
                        initial=initial, preprocessing=preprocessing, protocol=protocol, module=module,
                        source_manifest_sha256=source.source_manifest_sha256, train_uid_sha256=f.uid_hash(cal_uids),
                        test_uid_sha256=f.uid_hash(test_uids), epochs=100, CPU_threads=1, interop_threads=1,
                        dataloader_workers=0, runner_sha256=f.sha(__file__), frozen_sha256=f.digest(frozen),
                        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
                        target_timing='each teacher native training forward before its CE/probe update; same-epoch aligned rows',
                        avg_head_definition='argmax of equal-weight mean main and CAM logits')
        f.write_json(out_dir / 'resolved_identity.json', identity)
        start, history, diagnostics = 0, [], []
        state_path = out_dir / 'training_state.pt'
        if state_path.exists():
            state = torch.load(state_path, map_location='cpu', weights_only=False)
            if state['identity'] != identity:
                raise ValueError('Resume identity changed')
            for objects, key in ((models, 'models'), (opts, 'optimizers')):
                for obj, value in zip(objects, state[key]): obj.load_state_dict(value)
            probe.load_state_dict(state['probe']); s_cam.load_state_dict(state['cam'])
            probe_opt.load_state_dict(state['probe_optimizer'])
            for stream, value in zip(streams, state['streams']): stream.load(value)
            generator.set_state(state['sampler'])
            start, history, diagnostics = state['epoch'], state['history'], state['diagnostics']
        for epoch in range(start, 100):
            for m in models: m.train()
            probe.train(); s_cam.train()
            order = torch.randperm(len(labels), generator=generator)
            epoch_maps = torch.empty(len(labels), classes, 4, device=device)
            epoch_logits = torch.empty(len(labels), classes, device=device)
            probe_predictions = torch.empty(len(labels), dtype=torch.long, device=device)
            # Same model-native batch/update order as standalone cam_only.
            for rows in order.split(batches[0]):
                opts[0].zero_grad(set_to_none=True)
                with streams[0].use(len(rows)):
                    z = adapters[0].forward(models[0], inputs[0][rows].to(device))[1]
                probe_logits, maps = probe.take(len(rows))
                epoch_maps[rows] = F.adaptive_avg_pool1d(maps.detach(), 4)
                epoch_logits[rows] = z.detach()
                probe_predictions[rows] = probe_logits.detach().argmax(-1)
                y = labels[rows].to(device)
                ce = F.cross_entropy(z, y, label_smoothing=float(refs[0]['parameters']['label_smoothing']))
                ce.backward()
                torch.nn.utils.clip_grad_norm_(models[0].parameters(), refs[0]['parameters']['clip_grad_norm'])
                opts[0].step()
                probe_opt.zero_grad(set_to_none=True)
                probe_ce = F.cross_entropy(probe_logits, y)
                probe_ce.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.)
                probe_opt.step()
            effective = effective_kd_weight(epoch + 1, kd_weight, warmup_epochs, ramp_epochs,
                                             hold_end_epoch, decay_end_epoch)
            total = 0.
            for batch_index, rows in enumerate(order.split(batches[1])):
                opts[1].zero_grad(set_to_none=True)
                with streams[1].use(len(rows)):
                    z = adapters[1].forward(models[1], inputs[1][rows].to(device))[1]
                cam_logits, maps = s_cam.take(len(rows))
                y = labels[rows].to(device)
                main = F.cross_entropy(z, y, label_smoothing=float(refs[1]['parameters']['label_smoothing']))
                cam_ce = F.cross_entropy(cam_logits, y)
                diagnostic_epochs = (1, 10, 20, 35, 50, 100) if hold_end_epoch is not None else (1, 10, 20, 50, 100)
                sample = batch_index == 0 and epoch + 1 in diagnostic_epochs
                kd, diag = crit(epoch_maps[rows], maps, teacher_logits=epoch_logits[rows], compute_diagnostics=sample)
                if sample:
                    grad = _gradient_probe(main, effective * kd, models[1])
                    diagnostics.append(dict(epoch=epoch + 1, scope='calibration_training_batch',
                        kd_loss=float(kd.detach()), shuffled_kd_loss=diag['shuffled_loss'],
                        teacher_probe_acc=float((probe_predictions[rows] == y).float().mean() * 100),
                        grad_cosine=grad.get('cosine'), auxiliary_to_main_ratio=grad.get('auxiliary_to_main_ratio'),
                        effective_weight=effective, main_ce=float(main.detach()), cam_ce=float(cam_ce.detach()),
                        gradient_parameter=grad['parameter'], **diag))
                loss = student_objective(main, cam_ce, kd, effective, cam_weight=cam_weight)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite WCC loss')
                loss.backward()
                params = [v for group in opts[1].param_groups for v in group['params']]
                norm = torch.nn.utils.clip_grad_norm_(params, refs[1]['parameters']['clip_grad_norm'])
                if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                opts[1].step()
                total += float(loss.detach()) * len(rows)
            factor = .5 * (1 + np.cos(np.pi * (epoch + 1) / 100))
            for i, opt in enumerate(opts):
                for group in opt.param_groups: group['lr'] = float(refs[i]['parameters']['lr']) * factor
            for group in probe_opt.param_groups: group['lr'] = .001 * factor
            history.append(dict(epoch=epoch + 1, student_loss=total / len(labels)))
            if (epoch + 1) % 10 == 0 and epoch + 1 < 100:
                save_state(state_path, dict(identity=identity, epoch=epoch + 1, history=history, diagnostics=diagnostics,
                    models=[m.state_dict() for m in models], optimizers=[o.state_dict() for o in opts],
                    probe=probe.state_dict(), cam=s_cam.state_dict(), probe_optimizer=probe_opt.state_dict(),
                    streams=[s.save() for s in streams], sampler=generator.get_state()))
            f.write_json(out_dir / 'progress.json', dict(epoch=epoch + 1, epochs=100, gpu=gpu))
            print(f'{pair} {target_mode} s{subject} seed{seed} epoch={epoch + 1}/100', flush=True)
        predictions, metrics = {}, {}
        reparameterization = None
        for i, name in enumerate(names):
            models[i].eval()
            parts, aux, avg, windows, folded = [], [], [], [], []
            if i == 1:
                native = reparameterize_student_cam(models[i], s_cam, name, alpha=.5)
                count = sum(v.numel() for v in models[i].parameters())
                folded_count = sum(v.numel() for v in native.parameters())
                hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
                            for m in native.modules())
                assert count == folded_count and hooks == 0
                reparameterization = dict(alpha=.5, native_parameters=count, folded_parameters=folded_count,
                    extra_parameters=0, extra_inference_flops=0, hooks=hooks, max_abs_logit_diff=0.,
                    differing_predictions=0, classifier='fc' if name == 'ifnet' else 'fc1',
                    native_module_types_preserved=all(type(a) is type(b) for a, b in
                        zip(models[i].modules(), native.modules())),
                    constraint_policy='effective native norm projection materialized; folded cap disabled'
                        if name == 'ifnet' else 'native unconstrained linear',
                    forward='native model(x); no CAM module or feature hook')
            with torch.no_grad():
                for chunk in tests[i].split(batches[i]):
                    z = adapters[i].forward(models[i], chunk.to(device))[1]
                    parts.append(z.argmax(-1).cpu())
                    if i == 1:
                        cam_z, cam_maps = s_cam.take(len(chunk))
                        aux.append(cam_z.argmax(-1).cpu())
                        avg_z = (z + cam_z) / 2
                        avg.append(avg_z.argmax(-1).cpu())
                        folded_z = native(chunk.to(device))
                        difference = float((folded_z - avg_z).abs().max())
                        differing = int((folded_z.argmax(-1) != avg_z.argmax(-1)).sum())
                        assert difference < 1e-4 and differing == 0, (difference, differing)
                        reparameterization['max_abs_logit_diff'] = max(
                            difference, reparameterization['max_abs_logit_diff'])
                        reparameterization['differing_predictions'] += differing
                        folded.append(folded_z.argmax(-1).cpu())
                        windows.append(F.adaptive_avg_pool1d(cam_maps, 4).argmax(1).cpu())
            pred = torch.cat(parts).numpy()
            predictions[name] = pred
            metrics[name] = p.metrics(split['y_test'], pred)
            if i == 1:
                for key, values in (('cam_aux', aux), ('avg_head', avg), ('cam_windows', windows), ('reparam', folded)):
                    predictions[name + '_' + key] = torch.cat(values).numpy()
                metrics[name].update(cam_aux_accuracy=p.metrics(split['y_test'], predictions[name + '_cam_aux'])['accuracy'],
                    avg_head_accuracy=p.metrics(split['y_test'], predictions[name + '_avg_head'])['accuracy'],
                    window_accuracy=(predictions[name + '_cam_windows'] == split['y_test'][:, None]).mean(0).tolist())
                metrics[name]['window_accuracy'] = [v * 100 for v in metrics[name]['window_accuracy']]
                reparam_metrics = p.metrics(split['y_test'], predictions[name + '_reparam'])
                metrics[name].update({'reparam_' + k: v for k, v in reparam_metrics.items()})
        result = dict(job=spec, identity=identity, pair=pair, dataset=dataset, subject=subject, seed=seed,
                      module=module, epochs=100, evaluation_scope='test', models=metrics,
                      diagnostics=diagnostics, reparameterization=reparameterization,
                      wall_seconds=time.monotonic() - started)
        np.savez_compressed(out_dir / 'predictions.npz', uids=np.asarray(test_uids, dtype=str), y=split['y_test'], **predictions)
        f.write_json(out_dir / 'evaluation.json', result)
        f.write_json(out_dir / 'training.json', dict(history=history))
        p.validate_result(frozen, spec)
        f.write_json(out_dir / 'completion.json', dict(evaluation_sha256=f.sha(out_dir / 'evaluation.json'),
                     predictions_sha256=f.sha(out_dir / 'predictions.npz'), job=spec))
        state_path.unlink(missing_ok=True)
        return result
    finally:
        for obj in (probe, s_cam):
            if obj is not None: obj.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--recipe', choices=('v1', 'v2_decayed', 'reparam_control', 'no_cam'), default='v1')
    parser.add_argument('--cam-weight', type=float, default=None)
    parser.add_argument('--kd-weight', type=float, default=None)
    parser.add_argument('--temperature', type=float, default=None)
    parser.add_argument('--warmup-epochs', type=int, default=None)
    parser.add_argument('--ramp-epochs', type=int, default=None)
    parser.add_argument('--hold-end-epoch', type=int, default=None)
    parser.add_argument('--decay-end-epoch', type=int, default=None)
    args = parser.parse_args()
    out = require_external_output(Path(args.folder))
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = json.loads((out / 'job.json').read_text())
        if args.recipe == 'v2_decayed':
            from experiments.bidir import window_class_cam_kd_v2_protocol as p
        elif args.recipe == 'reparam_control':
            from experiments.bidir import wcc_reparam_control_protocol as p
        elif args.recipe == 'no_cam':
            from experiments.bidir import wcc_no_cam_protocol as p
        else:
            from experiments.bidir import window_class_cam_kd_protocol as p
        values = p.expected_module(p.read(p.ROOT / 'frozen.json'), spec)
        options = {k: getattr(args, k) if getattr(args, k) is not None else values.get(k)
                   for k in ('kd_weight', 'temperature', 'warmup_epochs', 'ramp_epochs',
                             'hold_end_epoch', 'decay_end_epoch', 'cam_weight')}
        run_job(spec['pair'], spec['dataset'], spec['subject'], spec['seed'], args.gpu, out,
                target_mode=spec['arm'], recipe=args.recipe, **options)


if __name__ == '__main__':
    main()
