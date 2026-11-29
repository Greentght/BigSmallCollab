"""One fixed-GPU DML-DS+AT training unit, matched to retained 100-epoch baselines."""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['BIGSMALLCOLLAB_CPU_THREADS'] = '1'

import argparse
import fcntl
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

import config
from models import get_adapter
from collab.attention_transfer_all import AttentionTransferAll, LAYERS
from collab.dcm import mutual_losses
from collab.dml_ds_heads import build_heads
from experiments.bidir.at_all_protocol import actual_training, complete, fingerprint, roots, settings, sha, write_json
from experiments.bidir.run_dml_ds_cross_hfd_all import make_models, source_and_split
from experiments.bidir.run_dml_ds_cross_hfd_fewshot import atomic_save, state_digest, uid_hash
from experiments.bidir.run_mirepnet_fewshot_8_30 import ModelRNG, STUDENT_OFFSET, prepare_teacher, state_hash


def models_for(job, cfg, channels, classes, device):
    big, small = job['pair'].split('_'); seed = job['seed']
    bt, st, batch, source = actual_training(job, cfg)
    if big != 'mirepnet':
        adapters, models, heads, unused, opts = make_models(job['dataset'], job['pair'], channels, classes, source, seed, device)
        unused.close()
        for opt in opts: opt.param_groups.pop()
        del unused
        return adapters, models, heads, opts, [], [], source
    random.seed(seed); np.random.seed(seed)
    model_seeds = [seed, seed + STUDENT_OFFSET[small]]
    adapters, models, rng, heads, head_rng = [], [], [], [], []
    for name, model_seed in zip((big, small), model_seeds):
        options = config.load_model_config(name, job['dataset'], 'fewshot')
        options.update(in_channels=45 if name == big else channels, samples=1000, skip_preprocess=name == big)
        adapter = get_adapter(name, device=device, dataset_name=job['dataset'], **options)
        torch.manual_seed(model_seed); torch.cuda.manual_seed_all(model_seed)
        models.append(adapter.build(classes)); adapters.append(adapter); rng.append(ModelRNG(model_seed + 40001, device))
    for name, model, model_seed in zip((big, small), models, model_seeds):
        torch.manual_seed(model_seed + 50021); torch.cuda.manual_seed_all(model_seed + 50021)
        heads.append(build_heads(model, name, classes).to(device)); head_rng.append(ModelRNG(model_seed + 60013, device))
    opts = []
    for model, head, training in zip(models, heads, (bt, st)):
        cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[training['optimizer']]
        opts.append(cls(list(model.parameters()) + list(head.parameters()), lr=float(training['lr']), weight_decay=float(training['weight_decay'])))
    return adapters, models, heads, opts, rng, head_rng, source


def check_at_gradients(feature, maps, losses):
    for side in range(2):
        grads = torch.autograd.grad(losses[side], maps[side] + maps[1-side], retain_graph=True, allow_unused=True)
        if (any(g is None or not torch.isfinite(g).all() for g in grads[:3]) or
                not any(g.abs().sum() > 0 for g in grads[:3]) or any(g is not None for g in grads[3:])):
            raise RuntimeError('AT directional gradient isolation failed')
    if list(feature.parameters()): raise RuntimeError('AT must not add learned projectors')


def run(job, cfg, frozen, args, out):
    device = torch.device(f'cuda:{args.gpu}'); torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1: raise RuntimeError('Expected one inter-op CPU thread')
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    for item in frozen['weights'].values():
        stat = Path(item['path']).stat()
        if stat.st_size != item['bytes'] or stat.st_mtime_ns != item['mtime_ns']: raise ValueError('Pretrained weights changed')
    baseline_path = Path(job['baseline'])
    if sha(baseline_path) != job['baseline_sha256']: raise ValueError('Baseline changed')
    if sha(baseline_path.parent / 'predictions.npz') != job['baseline_predictions_sha256']:
        raise ValueError('Baseline predictions changed')
    baseline = json.loads(baseline_path.read_text()); bi = baseline['identity']
    if bi.get('epochs') != 100 or bi.get('smoke'): raise ValueError('Baseline must be formal 100 epochs')
    for path, value in bi['code_sha256'].items():
        from experiments.bidir.at_all_protocol import ROOT
        if sha(ROOT / path) != value: raise ValueError(f'Baseline source code changed: {path}')
    big, small = job['pair'].split('_')
    bt, st, batch_size, source_cfg = actual_training(job, cfg)
    source, split = source_and_split(job['dataset'], job['subject'], job['seed'], source_cfg)
    if (source.source_manifest_sha256 != bi['source_manifest_sha256'] or
            uid_hash(split['trial_uid_cal'].tolist()) != bi['train_uid_sha256'] or
            uid_hash(split['trial_uid_test'].tolist()) != bi['test_uid_sha256']):
        raise ValueError('Calibration source or trial order differs from baseline')
    if bi['pretrained_sha256'] != frozen['weights'][big]['sha256']: raise ValueError('Pretrained source differs from baseline')
    classes = int(config.load_dataset_config(job['dataset'])['num_classes'])
    adapters, models, heads, opts, rng, head_rng, _ = models_for(job, cfg, split['x_cal_raw'].shape[1], classes, device)
    initial = [state_digest(m) for m in models]; initial_heads = [state_digest(h) for h in heads]
    if big == 'mirepnet':
        actual = {name: state_hash(model) for name, model in zip((big, small), models)}
        if actual != bi['initial_hashes']: raise ValueError('Corrected MIRepNet initialization differs')
    else:
        reference_path = Path(job['initial_reference'])
        if sha(reference_path) != job['initial_reference_sha256']: raise ValueError('Initialization reference changed')
        ri = json.loads(reference_path.read_text())['identity']
        if ri['initial_model_sha256'] != initial or ri['initial_head_sha256'] != initial_heads:
            raise ValueError('Model or DS-head initialization differs from the matched reference')
    if 'big_training' in bi and (bi['big_training'] != bt or bi['small_training'] != st):
        raise ValueError('Baseline optimizer differs')
    if bi['batch_size'] != batch_size: raise ValueError('Baseline batch size differs')
    feature = AttentionTransferAll(*models, big, small).to(device)
    try:
        if big == 'mirepnet':
            train_big, test_big, ea = prepare_teacher(job['dataset'], split, adapters[0])
            if ea != bi['mirepnet_ea_sha256']: raise ValueError('Calibration EA differs from corrected baseline')
        else:
            train_big, test_big, ea = split['x_cal_raw'], split['x_test_raw'], None
        inputs = [adapters[0].preprocess(train_big), adapters[1].preprocess(split['x_cal_raw'])]
        tests = [adapters[0].preprocess(test_big), adapters[1].preprocess(split['x_test_raw'])]
        with np.load(baseline_path.parent / 'predictions.npz', allow_pickle=False) as p:
            if p['uids'].tolist() != split['trial_uid_test'].tolist() or not np.array_equal(p['y'], split['y_test']):
                raise ValueError('Baseline test trial identities differ')
        epochs = 2 if args.smoke else 100
        weight = 0. if args.zero_at else cfg['at_weight']
        identity = {'experiment_id': cfg['experiment_id'], 'dataset': job['dataset'], 'pair': job['pair'],
                    'subject': job['subject'], 'seed': job['seed'], 'method': 'dml_ds_at', 'epochs': epochs,
                    'smoke': args.smoke, 'batch_size': batch_size, 'big_training': bt, 'small_training': st,
                    'feature_weight': weight, 'warmup_epochs': cfg['warmup_epochs'], 'ramp_epochs': cfg['ramp_epochs'],
                    'source_manifest_sha256': source.source_manifest_sha256,
                    'train_uid_sha256': bi['train_uid_sha256'], 'test_uid_sha256': bi['test_uid_sha256'],
                    'baseline_result_path': str(baseline_path), 'baseline_result_sha256': sha(baseline_path),
                    'mirepnet_ea_sha256': ea, 'mirepnet_input': cfg['mirepnet_input'] if big == 'mirepnet' else None,
                    'pretrained_sha256': frozen['weights'][big]['sha256'], 'runtime_sha256': frozen['runtime_sha256'],
                    'initial_model_sha256': initial, 'initial_head_sha256': initial_heads,
                    'big_layers': list(LAYERS[big]), 'small_layers': list(LAYERS[small]),
                    'cpu_threads': 1, 'num_workers': 0, 'selection': 'fixed_final_epoch',
                    'temperature': source_cfg['temperature'], 'alpha': source_cfg['alpha'], 'lambda': source_cfg['lambda']}
        if (out / 'evaluation.json').exists():
            old = json.loads((out / 'evaluation.json').read_text())
            if old['identity'] != identity or old['predictions_sha256'] != sha(out / 'predictions.npz'):
                raise ValueError('Completed AT result differs')
            return
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        generator = torch.Generator().manual_seed(job['seed'] + 100003)
        state_path = out / 'training_state.pt'; start = 0; history = []
        if state_path.exists():
            saved = torch.load(state_path, map_location='cpu', weights_only=False)
            if saved['identity'] != identity: raise ValueError('AT resume identity differs')
            for objects, key in ((models, 'models'), (heads, 'heads'), (opts, 'optimizers')):
                for obj, value in zip(objects, saved[key]): obj.load_state_dict(value)
            for objects, key in ((rng, 'model_rng'), (head_rng, 'head_rng')):
                for obj, value in zip(objects, saved[key]): obj.load(value)
            generator.set_state(saved['generator']); random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state(saved['cuda_rng'], device)
            start, history = saved['epoch'], saved['history']
        for epoch in range(start, epochs):
            for module in models + heads + [feature]: module.train()
            order = torch.randperm(len(labels), generator=generator)
            ramp = 1. if args.smoke else min(1., max(0., (epoch + 1 - cfg['warmup_epochs']) / cfg['ramp_epochs']))
            sums = np.zeros(4); terms = np.zeros((2, 3)); seen = 0; shapes = None
            for index, rows in enumerate(order.split(batch_size)):
                y = labels[rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
                feature.clear()
                if rng:
                    outputs = []
                    for i, (adapter, model, x) in enumerate(zip(adapters, models, inputs)):
                        with rng[i].use(): _, z = adapter.forward(model, x[rows].to(device))
                        with head_rng[i].use(): outputs.append([z] + heads[i](len(rows)))
                else:
                    logits = [adapter.forward(model, x[rows].to(device))[1] for adapter, model, x in zip(adapters, models, inputs)]
                    outputs = [[z] + heads[i](len(rows)) for i, z in enumerate(logits)]
                if any(any(z.shape != (len(rows), classes) for z in side) for side in outputs): raise ValueError('Full-trial classifier shape differs')
                losses = mutual_losses(outputs, y, 'dml_ds', source_cfg['temperature'], source_cfg['alpha'], source_cfg['lambda'])
                maps = feature.take(len(rows)); aux = [y.new_zeros((), dtype=torch.float32)] * 2
                if ramp:
                    details = []
                    for i, direction in enumerate(feature.directions):
                        aux[i], info = direction(maps[i], maps[1-i]); details.append(info)
                    if args.smoke and epoch == 0 and index == 0: check_at_gradients(feature, maps, aux)
                    terms += np.stack([x['layer_mse'].cpu().numpy() for x in details]) * len(rows)
                loss = sum(losses) + ramp * weight * sum(aux)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite DML-DS+AT loss')
                loss.backward()
                for opt in opts:
                    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'], 1.); opt.step()
                sums += np.asarray([x.item() for x in losses + aux]) * len(rows); seen += len(rows)
                shapes = [[list(x.shape) for x in side] for side in maps]
                del loss, maps, aux, outputs
                if args.smoke and index == 1: break
            for opt, training in zip(opts, (bt, st)):
                for group in opt.param_groups: group['lr'] = float(training['lr']) * .5 * (1 + np.cos(np.pi * (epoch + 1) / epochs))
            history.append({'epoch': epoch + 1, 'mean_losses': (sums / seen).tolist(), 'layer_mse': (terms / seen).tolist(), 'ramp': ramp, 'feature_shapes': shapes})
            if (epoch + 1) % cfg['checkpoint_interval'] == 0 or epoch + 1 == epochs or args.stop_after == epoch + 1:
                atomic_save(state_path, {'identity': identity, 'epoch': epoch + 1, 'history': history,
                    'models': [m.state_dict() for m in models], 'heads': [h.state_dict() for h in heads],
                    'optimizers': [o.state_dict() for o in opts], 'generator': generator.get_state(),
                    'model_rng': [r.save() for r in rng], 'head_rng': [r.save() for r in head_rng],
                    'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device)})
            print(f"{job['dataset']} {job['pair']} subject={job['subject']} seed={job['seed']} epoch={epoch+1}/{epochs} losses={sums/seen}", flush=True)
            write_json(out / 'progress.json', {'epoch': epoch + 1, 'epochs': epochs, 'gpu': args.gpu})
            if args.stop_after and epoch + 1 >= args.stop_after: return
        hashes = {'model_sha256': [state_digest(m) for m in models], 'head_sha256': [state_digest(h) for h in heads]}
        for head in heads: head.close()
        feature.close()
        arrays = inputs if args.smoke else tests
        truth = split['y_cal'] if args.smoke else split['y_test']; uids = split['trial_uid_cal'] if args.smoke else split['trial_uid_test']
        predictions = []
        for adapter, model, x in zip(adapters, models, arrays):
            model.eval(); parts = []
            with torch.no_grad():
                for pos in range(0, len(x), batch_size): parts.append(adapter.forward(model, x[pos:pos+batch_size].to(device))[1].argmax(1).cpu())
            predictions.append(torch.cat(parts).numpy())
        tmp = out / 'predictions.tmp.npz'; np.savez_compressed(tmp, uids=np.asarray(uids, dtype=str), y=truth, big=predictions[0], small=predictions[1]); tmp.replace(out / 'predictions.npz')
        result = {'identity': identity, 'evaluation_split': 'calibration' if args.smoke else 'test',
                  'predictions_sha256': sha(out / 'predictions.npz'), **hashes}
        for role, prediction in zip(('big', 'small'), predictions):
            result[role] = {'accuracy': float(np.mean(prediction == truth) * 100),
                            'balanced_accuracy': float(balanced_accuracy_score(truth, prediction) * 100), 'selected_epoch': epochs}
        write_json(out / 'training.json', {'identity': identity, 'history': history}); write_json(out / 'evaluation.json', result)
        if not args.smoke:
            write_json(out / 'at_completion.json', {'job_id': job['id'], 'evaluation_sha256': sha(out / 'evaluation.json'), 'predictions_sha256': sha(out / 'predictions.npz')})
        state_path.unlink(missing_ok=True)
    finally:
        for head in heads: head.close()
        feature.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True); p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--smoke', action='store_true'); p.add_argument('--smoke-tag', default='preflight')
    p.add_argument('--stop-after', type=int); p.add_argument('--zero-at', action='store_true')
    p.add_argument('--reference-cbramod-eegnet', action='store_true')
    args = p.parse_args(); cfg = settings(); artifact, report = roots(cfg)
    frozen = json.loads((artifact / 'frozen.json').read_text())
    if fingerprint()[0] != frozen['runtime_sha256']: raise ValueError('Frozen AT code changed')
    job = json.loads(args.job.read_text())
    manifest_path = report / 'manifest.json'
    if sha(manifest_path) != frozen['manifest_sha256']: raise ValueError('Frozen AT manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if job != next(j for j in manifest['jobs'] if j['id'] == job['id']): raise ValueError('AT job spec changed')
    if not args.smoke and (args.zero_at or args.stop_after): p.error('Diagnostic switches are smoke-only')
    if not args.smoke_tag.isalnum(): p.error('Invalid smoke tag')
    if not args.smoke and complete(job): return
    out = artifact / 'smoke' / args.smoke_tag / job['dataset'] / job['pair'] if args.smoke else Path(job['output'])
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.reference_cbramod_eegnet:
            import yaml
            from experiments.bidir.at_all_protocol import ROOT
            from experiments.bidir.run_cross_domain_features_fewshot import train
            if not args.smoke or job['pair'] != 'cbramod_eegnet': p.error('Reference is a CBraMod–EEGNet smoke only')
            args.config = ROOT / 'configs/experiments/budget100/fewshot_cross_domain_features_v1.yaml'
            old = yaml.safe_load(args.config.read_text()); base = yaml.safe_load((ROOT / old['baseline_config']).read_text())
            args.dataset = job['dataset']; args.subject = job['subject']; args.seed = job['seed']; args.method = 'at'
            args.device = torch.device(f'cuda:{args.gpu}'); args.stop_file = None; args.progress = None
            torch.cuda.set_device(args.device); train(old, base, args, out)
        else: run(job, cfg, frozen, args, out)


if __name__ == '__main__': main()
