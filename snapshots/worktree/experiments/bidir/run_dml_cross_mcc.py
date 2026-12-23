"""BNCI2014004 paired LOSO mutual-learning experiment.

Each invocation handles one fold and stage so a resource-aware queue can dispatch it.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml
from sklearn.metrics import cohen_kappa_score

from collab.cross_mcc import cross_mcc
from collab.mcc_diffkd import minimum_class_confusion
from collab.mutual import _kd
from collab.seed import set_seed
from data.loso_source import sha256_file
from experiments.distill.mirepnet_t2s_data import load_inputs
from experiments.distill.sample_utility_splits import fold_masks
from experiments.storage import require_external_output
from models import get_adapter


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/loso/dml_cross_mcc.yaml')
    p.add_argument('--stage', required=True, choices=['preflight', 'tune', 'select', 'replicate', 'evaluate', 'all'])
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--seed', type=int, default=666)
    p.add_argument('--condition', choices=['ce', 'dml_kl', 'ce_mcc', 'dml_cross_mcc'], default='ce')
    p.add_argument('--lambda-value', type=float, default=0.25)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--cpu', action='store_true', help='run the preflight on CPU')
    p.add_argument('--progress', type=Path)
    p.add_argument('--stop-file', type=Path)
    p.add_argument('--expected-config-sha256')
    return p.parse_args()


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def candidate_dir(root, condition, fold, lam):
    return root / 'candidates' / condition / f'fold_{fold}' / f'lambda_{lam:g}'


def unit_dir(root, condition, fold, seed):
    return root / condition / f'fold_{fold}' / f'seed_{seed}'


def load_data(cfg):
    big, small = load_inputs(cfg['dataset'], 'ifnet', auto_prepare=False)
    if big.input_manifest_path is None or small.input_manifest_path is None:
        raise RuntimeError('Both validated canonical model input caches are required')
    if big.class_mapping != cfg['protocol']['class_mapping']:
        raise RuntimeError('Unexpected class mapping')
    pair = cfg['pairs'][cfg['pair']]
    big_ad = get_adapter('mirepnet', device='cpu', dataset_name=cfg['dataset'], **{
        k: v for k, v in pair['big'].items() if k not in ('model', 'pretrained')})
    small_ad = get_adapter('ifnet', device='cpu', dataset_name=cfg['dataset'], **{
        k: v for k, v in pair['small'].items() if k != 'model'})
    x_big = big_ad.preprocess(big.x)
    x_small = small_ad.preprocess(small.x)
    if tuple(x_big.shape) != (1400, 45, 1000) or tuple(x_small.shape) != (1400, 6, 1000):
        raise ValueError(f'unexpected input shapes {x_big.shape} {x_small.shape}')
    identity = {'config_sha256': sha256_file(cfg['_config_path']),
                'source_manifest_sha256': big.source_manifest_sha256,
                'big_input_manifest_sha256': big.input_manifest_sha256,
                'small_input_manifest_sha256': small.input_manifest_sha256,
                'pretrained_sha256': sha256_file(pair['big']['pretrained'])}
    return x_big, x_small, torch.as_tensor(big.y, dtype=torch.long), big.subjects, big.trial_uid, identity


def build(cfg, seed, device):
    set_seed(seed)
    pair = cfg['pairs'][cfg['pair']]
    adapters, models, optimizers, schedulers = [], [], [], []
    for role in ('big', 'small'):
        model_cfg = dict(pair[role])
        name = model_cfg.pop('model')
        if role == 'big':
            model_cfg['pretrain'] = model_cfg.pop('pretrained')
        adapter = get_adapter(name, device=device, dataset_name=cfg['dataset'], **model_cfg)
        model = adapter.build(2)
        opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[model_cfg['optimizer']]
        optimizer = opt_cls(model.parameters(), lr=float(model_cfg['lr']), weight_decay=float(model_cfg['weight_decay']))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(cfg['epochs']), eta_min=float(model_cfg['min_lr']))
        adapters.append(adapter)
        models.append(model)
        optimizers.append(optimizer)
        schedulers.append(scheduler)
    return adapters, models, optimizers, schedulers


def loss_pair(logits, labels, condition, lam, temp):
    terms = [F.cross_entropy(z, labels) for z in logits]
    diagnostics = []
    if condition == 'dml_kl':
        for i in range(2):
            terms[i] = terms[i] + lam * temp * temp * _kd(logits[i], logits[1-i], temp).mean()
    elif condition == 'ce_mcc':
        for i in range(2):
            term, diag = minimum_class_confusion(logits[i], temp)
            terms[i] = terms[i] + lam * term
            diagnostics.append(diag)
    elif condition == 'dml_cross_mcc':
        for i in range(2):
            term, diag = cross_mcc(logits[i], logits[1-i], temp)
            terms[i] = terms[i] + lam * term
            diagnostics.append(diag)
    return terms, diagnostics


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def infer(adapter, model, x, indices, batch_size, device):
    # IFNet's constrained layer mutates weights even under eval/no_grad.
    snapshot = cpu_state(model)
    model.eval()
    result = []
    for rows in np.array_split(indices, max(1, int(np.ceil(len(indices) / batch_size)))):
        result.append(adapter.forward(model, x[rows].to(device))[1].detach().cpu())
    model.load_state_dict(snapshot)
    return torch.cat(result).argmax(1).numpy()


def metrics(y, pred):
    return float(np.mean(y == pred) * 100), float(cohen_kappa_score(y, pred))


def state_identity(identity, cfg, fold, seed, condition, lam):
    return dict(identity, fold=fold, seed=seed, condition=condition, lambda_value=lam,
                experiment_id=cfg['experiment_id'], pair=cfg['pair'])


def train(cfg, data, fold, seed, condition, lam, folder, device, preflight=False, stop_file=None):
    xb, xs, y, subjects, uids, identity = data
    val_subject, masks = fold_masks(subjects, fold)
    train_idx = np.flatnonzero(masks['train'])
    val_idx = np.flatnonzero(masks['feedback'])
    if set(uids[train_idx]) & set(uids[val_idx]):
        raise ValueError('Overlapping train and validation trials')
    ident = state_identity(identity, cfg, fold, seed, condition, lam)
    state_path = folder / 'state.pt'
    summary_path = folder / 'training.json'
    best_path = folder / 'best.pt'
    if not preflight and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary['identity'] != ident:
            raise RuntimeError(f'Completed run identity or checkpoint missing: {folder}')
        if not best_path.exists():
            selection_path = require_external_output(cfg['output_root']) / 'selection' / condition / f'fold_{fold}.json'
            evaluation_path = unit_dir(require_external_output(cfg['output_root']), condition, fold, seed) / 'evaluation.json'
            rejected = selection_path.exists() and float(json.loads(selection_path.read_text())['lambda']) != lam
            evaluated = evaluation_path.exists() and json.loads(evaluation_path.read_text())['identity'] == ident
            if not (rejected or evaluated):
                raise RuntimeError(f'Completed run lacks its required best checkpoint: {folder}')
        # A crash after writing the completion record may leave its resume state.
        if best_path.exists():
            state_path.unlink(missing_ok=True)
        return summary
    adapters, models, optimizers, schedulers = build(cfg, seed, device)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(xb[train_idx], xs[train_idx], y[train_idx], torch.as_tensor(train_idx))
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        num_workers=0, generator=generator, drop_last=False)
    start = 0
    best_scores = [-1.0, -1.0]
    best_epochs = [0, 0]
    best_states = [None, None]
    history = []
    if not preflight and state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['identity'] != ident:
            raise RuntimeError(f'Checkpoint identity mismatch: {folder}')
        for model, value in zip(models, state['models']): model.load_state_dict(value)
        for opt, value in zip(optimizers, state['optimizers']): opt.load_state_dict(value)
        for scheduler, value in zip(schedulers, state['schedulers']): scheduler.load_state_dict(value)
        start = state['epoch']
        best_scores, best_epochs, best_states, history = (state[k] for k in ('best_scores', 'best_epochs', 'best_states', 'history'))
        random.setstate(state['rng_python'])
        np.random.set_state(state['rng_numpy'])
        torch.set_rng_state(state['rng_torch'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['rng_cuda'], device)
        generator.set_state(state['rng_loader'])
    for epoch in range(start, int(cfg['epochs'])):
        for model in models: model.train()
        totals = [0.0, 0.0]
        batches = 0
        coverage = [0, 0]
        for big_batch, small_batch, labels, rows in loader:
            if len(set(uids[rows.numpy()].tolist())) != len(rows):
                raise RuntimeError('duplicate trial UID in training batch')
            inputs = [big_batch.to(device), small_batch.to(device)]
            labels = labels.to(device)
            for optimizer in optimizers: optimizer.zero_grad(set_to_none=True)
            logits = [ad.forward(model, x)[1] for ad, model, x in zip(adapters, models, inputs)]
            terms, diag = loss_pair(logits, labels, condition, lam, float(cfg['temperature']))
            total = sum(terms)
            if not torch.isfinite(total): raise FloatingPointError('Non-finite loss')
            if preflight and batches == 0 and condition in ('dml_kl', 'dml_cross_mcc'):
                for i in range(2):
                    if condition == 'dml_kl':
                        aux = _kd(logits[i], logits[1-i], float(cfg['temperature'])).mean()
                    else:
                        aux = cross_mcc(logits[i], logits[1-i], float(cfg['temperature']))[0]
                    grads = torch.autograd.grad(aux, (logits[i], logits[1-i]),
                                                allow_unused=True, retain_graph=True)
                    if grads[0] is None or not torch.isfinite(grads[0]).all() or not grads[0].abs().sum() > 0 or grads[1] is not None:
                        raise RuntimeError('directional gradient isolation failed')
            before = [cpu_state(m) for m in models] if preflight and batches == 0 else None
            total.backward()
            for optimizer in optimizers: optimizer.step()
            if before is not None:
                for model, previous in zip(models, before):
                    if not any(not torch.equal(value.detach().cpu(), previous[name])
                               for name, value in model.named_parameters()):
                        raise RuntimeError('model parameters did not update')
            totals = [a + float(b.detach()) for a, b in zip(totals, terms)]
            for i in range(2): coverage[i] += len(torch.unique(logits[1-i].detach().argmax(1)))
            batches += 1
            if preflight and batches == 2: break
        if preflight:
            print(json.dumps({'fold': fold, 'batches': batches, 'shapes': [list(z.shape) for z in logits],
                              'loss': totals, 'gpu_peak_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                              'peer_class_coverage_mean': [v / batches for v in coverage], 'identity': identity}), flush=True)
            return
        for scheduler in schedulers: scheduler.step()
        for i in range(2):
            predictions = infer(adapters[i], models[i], [xb, xs][i], val_idx, cfg['batch_size'], device)
            score = float(np.mean(predictions == y[val_idx].numpy()) * 100)
            if score > best_scores[i]:
                best_scores[i], best_epochs[i], best_states[i] = score, epoch + 1, cpu_state(models[i])
        history.append({'epoch': epoch + 1, 'loss_big': totals[0]/batches, 'loss_small': totals[1]/batches,
                        'best_big_accuracy': best_scores[0], 'best_small_accuracy': best_scores[1],
                        'mean_peer_class_coverage': [v / batches for v in coverage]})
        state = dict(identity=ident, epoch=epoch+1, models=[cpu_state(m) for m in models],
                     optimizers=[o.state_dict() for o in optimizers], schedulers=[s.state_dict() for s in schedulers],
                     best_scores=best_scores, best_epochs=best_epochs, best_states=best_states, history=history,
                     rng_python=random.getstate(), rng_numpy=np.random.get_state(), rng_torch=torch.get_rng_state(),
                     rng_cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                     rng_loader=generator.get_state())
        atomic_save(state, state_path)
        print(f'{condition} fold={fold} seed={seed} lambda={lam:g} epoch={epoch+1} val={best_scores}', flush=True)
        if stop_file and stop_file.exists():
            raise SystemExit(75)
    summary = {'identity': ident, 'validation_subject': int(val_subject), 'best_scores': best_scores,
               'best_epochs': best_epochs, 'history': history}
    atomic_save({'identity': ident, 'best_states': best_states, 'best_epochs': best_epochs}, best_path)
    atomic_json(summary, summary_path)
    state_path.unlink(missing_ok=True)
    return summary


def main():
    args = parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.expected_config_sha256 and sha256_file(args.config) != args.expected_config_sha256:
        raise RuntimeError('configuration differs from the queued configuration')
    cfg = yaml.safe_load(args.config.read_text())
    cfg['_config_path'] = str(args.config.resolve())
    cfg['epochs'] = cfg['pairs'][cfg['pair']]['epochs']
    cfg['batch_size'] = cfg['pairs'][cfg['pair']]['batch_size']
    root = require_external_output(cfg['output_root'])
    if args.fold not in cfg['folds'] or args.seed not in cfg['seeds']:
        raise ValueError('fold/seed is outside configured protocol')
    if args.stage == 'all':
        def run_stage(stage, condition, seed, value=0.25):
            if args.stop_file and args.stop_file.exists():
                if args.progress: atomic_json({'status': 'paused', 'fold': args.fold}, args.progress)
                raise SystemExit(75)
            command = [sys.executable, str(Path(__file__).resolve()), '--config', str(args.config),
                       '--stage', stage, '--fold', str(args.fold), '--seed', str(seed),
                       '--condition', condition, '--lambda-value', str(value), '--gpu', str(args.gpu)]
            if args.expected_config_sha256:
                command.extend(['--expected-config-sha256', args.expected_config_sha256])
            if args.stop_file:
                command.extend(['--stop-file', str(args.stop_file)])
            completed = subprocess.run(command)
            if completed.returncode == 75:
                if args.progress: atomic_json({'status': 'paused', 'fold': args.fold}, args.progress)
                raise SystemExit(75)
            if completed.returncode:
                raise subprocess.CalledProcessError(completed.returncode, command)
        if args.progress: atomic_json({'status': 'running', 'fold': args.fold}, args.progress)
        for condition in cfg['conditions']:
            for value in ([0.0] if condition == 'ce' else cfg['lambdas']):
                run_stage('tune', condition, cfg['selection_seed'], value)
            run_stage('select', condition, cfg['selection_seed'])
            for seed in cfg['seeds']:
                if seed != cfg['selection_seed']: run_stage('replicate', condition, seed)
        for condition in cfg['conditions']:
            for seed in cfg['seeds']: run_stage('evaluate', condition, seed)
        if args.progress: atomic_json({'status': 'completed', 'fold': args.fold}, args.progress)
        return
    lam = 0.0 if args.condition == 'ce' else args.lambda_value
    if args.condition != 'ce' and lam not in cfg['lambdas'] and args.stage in ('tune', 'preflight'):
        raise ValueError('lambda is not a candidate')
    if args.stage == 'select':
        choices = [0.0] if args.condition == 'ce' else cfg['lambdas']
        summaries = [json.loads((candidate_dir(root, args.condition, args.fold, x) / 'training.json').read_text()) for x in choices]
        expected_config_hash = sha256_file(cfg['_config_path'])
        reference = summaries[0]['identity'].copy()
        for value, summary in zip(choices, summaries):
            expected = dict(reference, condition=args.condition, fold=args.fold,
                            seed=cfg['selection_seed'], lambda_value=value,
                            config_sha256=expected_config_hash, experiment_id=cfg['experiment_id'], pair=cfg['pair'])
            if summary['identity'] != expected or len(summary['history']) != cfg['epochs']:
                raise ValueError('candidate identity or completion mismatch')
        best = max(zip(choices, summaries), key=lambda item: (item[1]['best_scores'][1], -item[0]))
        path = root / 'selection' / args.condition / f'fold_{args.fold}.json'
        atomic_json({'condition': args.condition, 'fold': args.fold, 'lambda': best[0],
                     'validation_accuracy': best[1]['best_scores'][1], 'identity': best[1]['identity']}, path)
        for value in choices:
            if value != best[0]:
                (candidate_dir(root, args.condition, args.fold, value) / 'best.pt').unlink(missing_ok=True)
        print(f'selected {path}: {best[0]}', flush=True)
        return
    if not args.cpu and not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    if not args.cpu: torch.cuda.set_device(args.gpu)
    device = torch.device('cpu' if args.cpu else f'cuda:{args.gpu}')
    data = load_data(cfg)
    if args.stage == 'preflight':
        for condition in cfg['conditions']:
            train(cfg, data, args.fold, args.seed, condition, 0.5, root / 'unused', device, preflight=True)
        if args.progress:
            atomic_json({'status': 'completed', 'fold': args.fold, 'stage': 'preflight',
                         'device': str(device)}, args.progress)
        return
    if args.stage == 'tune':
        if args.seed != cfg['selection_seed']: raise ValueError('tuning uses selection seed only')
        train(cfg, data, args.fold, args.seed, args.condition, lam,
              candidate_dir(root, args.condition, args.fold, lam), device, stop_file=args.stop_file)
        return
    selection = json.loads((root / 'selection' / args.condition / f'fold_{args.fold}.json').read_text())
    lam = float(selection['lambda'])
    if selection['identity'] != state_identity(data[-1], cfg, args.fold, cfg['selection_seed'], args.condition, lam):
        raise RuntimeError('selection identity mismatch')
    folder = (candidate_dir(root, args.condition, args.fold, lam) if args.seed == cfg['selection_seed']
              else unit_dir(root, args.condition, args.fold, args.seed))
    if args.stage == 'replicate':
        train(cfg, data, args.fold, args.seed, args.condition, lam, folder, device, stop_file=args.stop_file)
        return
    ident = state_identity(data[-1], cfg, args.fold, args.seed, args.condition, lam)
    out = unit_dir(root, args.condition, args.fold, args.seed)
    completed_eval = out / 'evaluation.json'
    if completed_eval.exists():
        if json.loads(completed_eval.read_text())['identity'] != ident or not (out / 'predictions.npz').exists():
            raise RuntimeError('evaluation identity or predictions mismatch')
        (folder / 'best.pt').unlink(missing_ok=True)
        print(f'already evaluated {out}', flush=True)
        return
    summary = json.loads((folder / 'training.json').read_text())
    state = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    if state['identity'] != ident or summary['identity'] != ident or len(summary['history']) != cfg['epochs']:
        raise RuntimeError('checkpoint identity or completion mismatch')
    adapters, models, _, _ = build(cfg, args.seed, device)
    xb, xs, y, subjects, uids, _ = data
    _, masks = fold_masks(subjects, args.fold)
    idx = np.flatnonzero(masks['test'])
    predictions = []
    for adapter, model, inputs, weights in zip(adapters, models, [xb, xs], state['best_states']):
        model.load_state_dict(weights)
        predictions.append(infer(adapter, model, inputs, idx, cfg['batch_size'], device))
    big_acc, big_kappa = metrics(y[idx].numpy(), predictions[0])
    small_acc, small_kappa = metrics(y[idx].numpy(), predictions[1])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'predictions.npz', uids=uids[idx].astype(str), y=y[idx].numpy(),
                        big=predictions[0], small=predictions[1])
    atomic_json({'dataset': cfg['dataset'], 'condition': args.condition, 'fold': args.fold, 'seed': args.seed,
                 'lambda': lam, 'big_accuracy': big_acc, 'big_kappa': big_kappa,
                 'small_accuracy': small_acc, 'small_kappa': small_kappa,
                 'best_epochs': state['best_epochs'], 'identity': state['identity']}, out / 'evaluation.json')
    (folder / 'best.pt').unlink(missing_ok=True)
    print(f'evaluated {out}', flush=True)


if __name__ == '__main__':
    main()
