"""Screen LaBraM regularization with a fixed flatten head and fixed 20 epochs."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset
import yaml

import config
from collab.seed import set_seed
from data import loso_source
from experiments.distill.run_fewshot_structure_kd import _split_subject
from experiments.finetune.run_labram_broadband_fewshot import (
    BroadbandLaBraMAdapter, preprocess, scheduler_for,
    write_json, write_predictions, file_hash, digest_json, CODE_FILES)
from experiments.storage import PROJECT_ROOT, RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

CONFIG = PROJECT_ROOT / 'configs/experiments/fewshot/labram_regularization_tune_v1.yaml'
COUNTS = {'BNCI2014001-4': 9, 'BNCI2014004': 9, 'BNCI2015001': 12}
EXTRA_FILES = ('experiments/finetune/tune_labram_regularization.py',
               'experiments/finetune/dispatch_labram_regularization_tuning.py',
               'configs/experiments/fewshot/labram_regularization_tune_v1.yaml')


def spec():
    cfg = yaml.safe_load(CONFIG.read_text())
    allowed = {'dropout_rate', 'weight_decay', 'batch_size', 'layer_decay'}
    if cfg['fixed']['readout'] != 'flatten' or any(set(c) != allowed for c in cfg['candidates'].values()):
        raise ValueError('classifier type must stay fixed; only the four allowed factors may vary')
    cfg.update(cfg['fixed'])
    cfg['selection_seeds'] = cfg['evaluation_seeds'] = cfg['seeds']
    return cfg


def implementation():
    names = sorted(set(CODE_FILES + EXTRA_FILES + tuple(f'configs/datasets/{ds}.yaml' for ds in COUNTS)))
    return {name: file_hash(PROJECT_ROOT / name) for name in names}


def root_for(run_id):
    return require_external_output(RESULTS_ROOT / 'labram_regularization_tuning' / run_id)


def cell_path(run_id, mode, dataset, subject, seed, candidate=None):
    key = candidate if mode == 'search' else 'selected'
    return root_for(run_id) / mode / dataset / key / f'subject{subject+1:02d}' / f'seed{seed}' / 'completed.json'


def inner_split(labels, seed, fraction):
    labels = np.asarray(labels)
    fit, val = next(StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(np.zeros(len(labels)), labels))
    if set(fit) & set(val) or set(labels[fit]) != set(labels) or set(labels[val]) != set(labels):
        raise ValueError('inner split must be disjoint and cover every class')
    return np.sort(fit), np.sort(val)


def build_optimizer(model, learning_rate, weight_decay, layer_decay):
    """Layer decay without changing the baseline's all-parameter WD policy."""
    if not 0 < layer_decay <= 1:
        raise ValueError('layer_decay must be in (0,1]')
    last = model.get_num_layers() + 1
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name in ('cls_token', 'pos_embed', 'time_embed', 'mask_token') or name.startswith('patch_embed.'):
            layer = 0
        elif name.startswith('blocks.'):
            layer = int(name.split('.')[1]) + 1
        else:
            layer = last
        if layer not in groups:
            scale = layer_decay ** (last-layer)
            groups[layer] = dict(params=[], lr=learning_rate*scale, lr_scale=scale,
                                 layer_id=layer, weight_decay=weight_decay)
        groups[layer]['params'].append(parameter)
    return torch.optim.AdamW(list(groups.values()), lr=learning_rate, weight_decay=weight_decay, eps=1e-8)


def apply_lr(optimizer, base_lr):
    for group in optimizer.param_groups:
        group['lr'] = float(base_lr) * group['lr_scale']


def choose(results):
    """Select by final validation accuracy; test metrics never enter selection."""
    if not results or any(not records for records in results.values()):
        raise ValueError('no validation records')
    candidates = []
    for candidate, records in results.items():
        if any(not r['history'] for r in records):
            raise ValueError('missing history')
        losses = [r['history'][-1]['validation_loss'] for r in records]
        scores = [r['history'][-1]['validation_accuracy_pct'] for r in records]
        if not np.isfinite(losses + scores).all():
            raise ValueError('non-finite validation metrics')
        candidates.append((-float(np.mean(scores)), float(np.mean(losses)), candidate))
    negative_accuracy, loss, candidate = min(candidates)
    return dict(candidate=candidate, validation_accuracy_pct=-negative_accuracy,
                validation_loss=loss, criterion='equal_subject_mean_final_validation_accuracy_then_cross_entropy')


@torch.no_grad()
def evaluate(adapter, model, values, labels, device):
    model.eval()
    predictions, total_loss = [], 0.
    for start in range(0, len(values), 16):
        logits = adapter.forward(model, values[start:start+16].to(device))[1]
        batch_labels = labels[start:start+16].to(device)
        total_loss += float(F.cross_entropy(logits, batch_labels, reduction='sum'))
        predictions.extend(logits.argmax(1).cpu().tolist())
    return predictions, total_loss / len(values)


def validate_completed(path, campaign):
    path = Path(path)
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    identity = rec['identity']
    if rec['identity_sha256'] != digest_json(identity) or identity['implementation'] != campaign['implementation']:
        raise ValueError(f'result code/identity mismatch: {path}')
    fit, val, outer_test = rec['fit_trial_uids'], rec['validation_trial_uids'], rec['outer_test_trial_uids']
    if any(len(x) != len(set(x)) for x in (fit, val, outer_test)) or set(fit) & set(val) or (set(fit) | set(val)) & set(outer_test):
        raise ValueError(f'overlapping trial partitions: {path}')
    if identity['mode'] == 'search':
        if len(rec['history']) != identity['epochs'] or rec.get('outer_test_evaluated') is not False:
            raise ValueError(f'invalid validation run: {path}')
        if not np.isfinite([h['validation_loss'] for h in rec['history']]).all():
            raise ValueError(f'invalid validation losses: {path}')
    else:
        report = Path(rec['predictions_path'])
        if file_hash(report) != rec['predictions_sha256']:
            raise ValueError(f'prediction digest mismatch: {report}')
        with report.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        acc = np.mean([int(r['y_true']) == int(r['y_pred']) for r in rows]) * 100
        if [r['trial_uid'] for r in rows] != outer_test or abs(acc-rec['accuracy_pct']) > 1e-8:
            raise ValueError(f'prediction accuracy/order mismatch: {report}')
    return rec


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = spec()
    if args.dataset not in cfg['datasets'] or not 0 <= args.subject < COUNTS[args.dataset]:
        raise ValueError('invalid dataset/subject')
    if args.seed not in cfg['evaluation_seeds'] or Path(args.run_id).name != args.run_id:
        raise ValueError('invalid seed/run ID')
    if args.mode == 'search' and (args.candidate not in cfg['candidates'] or args.seed not in cfg['selection_seeds']):
        raise ValueError('invalid search learning rate or seed')
    device = torch.device('cpu' if args.gpu is None else f'cuda:{args.gpu}')
    campaign_path = root_for(args.run_id) / 'controller/campaign.json'
    campaign = json.loads(campaign_path.read_text())
    if campaign['implementation'] != implementation():
        raise ValueError('tuning implementation changed')
    selected = None
    if args.mode == 'refit':
        selected_path = root_for(args.run_id) / 'selection.json'
        selected_document = json.loads(selected_path.read_text())
        if selected_document['campaign_sha256'] != digest_json(campaign):
            raise ValueError('selection does not belong to this campaign')
        selected = selected_document['datasets'][args.dataset][str(args.seed)]
    candidate = args.candidate if args.mode == 'search' else selected['candidate']
    learning_rate = float(cfg['lr'])
    epochs = int(cfg['epochs'])
    path = cell_path(args.run_id, args.mode, args.dataset, args.subject, args.seed, candidate)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if validate_completed(path, campaign):
            print('[skip] validated completed cell', flush=True)
            return
        source = loso_source.load_dataset(args.dataset, model=None)
        raw = _split_subject(source, args.dataset, args.subject, args.seed, .3, .7)
        support_uids = raw['trial_uid_cal'].tolist()
        test_uids = raw['trial_uid_test'].tolist()
        baseline_path = RESULTS_ROOT / 'labram_broadband_fewshot' / cfg['baseline_run'] / args.dataset / f'subject{args.subject+1:02d}' / f'seed{args.seed}' / 'completed.json'
        baseline = json.loads(baseline_path.read_text())
        if (baseline['train_trial_uids'] != support_uids or baseline['test_trial_uids'] != test_uids
                or baseline['identity']['source_manifest_sha256'] != source.source_manifest_sha256):
            raise ValueError('outer split/source differs from previous baseline')
        if (campaign['source_manifest_sha256'][args.dataset] != source.source_manifest_sha256 or
                campaign['pretrained_sha256'] != file_hash(config.weight_path('labram'))):
            raise ValueError('source or pretrained weights changed')
        fit, val = (inner_split(raw['y_cal'], args.seed, cfg['inner_validation_fraction']) if args.mode == 'search'
                    else (np.arange(len(support_uids)), np.array([], dtype=int)))
        tcfg = config.load_model_config('labram', args.dataset, 'fewshot')
        tcfg.update(cfg['fixed'])
        tcfg.update(cfg['candidates'][candidate])
        tcfg.update(lr=learning_rate, epochs=epochs)
        identity = dict(mode=args.mode, dataset=args.dataset, subject=args.subject, seed=args.seed,
                        protocol=cfg['protocol'], candidate=candidate, lr=learning_rate, epochs=epochs, model_config=tcfg,
                        implementation=campaign['implementation'], campaign_sha256=digest_json(campaign),
                        source_manifest_sha256=source.source_manifest_sha256,
                        pretrained_sha256=campaign['pretrained_sha256'], baseline_record_sha256=file_hash(baseline_path),
                        support_uid_sha256=digest_json(support_uids), test_uid_sha256=digest_json(test_uids),
                        inner_validation_fraction=cfg['inner_validation_fraction'] if args.mode == 'search' else 0,
                        selection=selected, schedule_horizon_epochs=int(cfg['epochs']),
                        cpu_threads=1, dataloader_workers=0)
        adapter = BroadbandLaBraMAdapter(device=str(device), **dict(tcfg, dataset_name=args.dataset, patch_num=4,
                                             samples=1000, in_channels=raw['x_cal_raw'].shape[1]))
        x = preprocess(adapter, raw['x_cal_raw'], args.dataset)
        labels = torch.as_tensor(raw['y_cal'], dtype=torch.long)
        set_seed(args.seed)
        model = adapter.build(int(config.load_dataset_config(args.dataset)['num_classes']))
        if not all(p.requires_grad for p in model.parameters()):
            raise ValueError('full fine-tuning requires trainable backbone and head')
        optimizer = build_optimizer(model, learning_rate, tcfg['weight_decay'], tcfg['layer_decay'])
        identity['optimizer_groups'] = [dict(layer_id=g['layer_id'], lr_scale=g['lr_scale'], weight_decay=g['weight_decay'], parameter_count=sum(p.numel() for p in g['params'])) for g in optimizer.param_groups]
        generator = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(TensorDataset(x[fit], labels[fit]), batch_size=tcfg['batch_size'], shuffle=True, generator=generator, num_workers=0)
        # Preserve per-layer LR ratios through all benchmark epoch-end updates.
        schedule = scheduler_for(cfg['epochs'], cfg['warmup_epochs'], learning_rate, cfg['min_lr'], len(loader))
        global_step, history = 0, []
        for epoch in range(epochs):
            model.train()
            total_loss, correct = 0., 0
            used_lr = float(optimizer.param_groups[0]['lr'])
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = adapter.forward(model, xb)[1]
                loss = F.cross_entropy(logits, yb, label_smoothing=cfg['label_smoothing'])
                if not torch.isfinite(loss):
                    raise ValueError('non-finite training loss')
                loss.backward()
                optimizer.step()
                total_loss += float(loss) * len(yb)
                correct += int((logits.argmax(1) == yb).sum())
                global_step += 1
            apply_lr(optimizer, schedule[min(global_step, len(schedule)-1)])
            record = dict(epoch=epoch+1, lr=used_lr, train_loss=total_loss/len(fit), train_accuracy_pct=100*correct/len(fit))
            if args.mode == 'search':
                predictions, val_loss = evaluate(adapter, model, x[val], labels[val], device)
                record.update(validation_loss=val_loss, validation_accuracy_pct=100*np.mean(np.array(predictions)==labels[val].numpy()))
            history.append(record)
            if epoch == 0 or (epoch+1) % 20 == 0:
                print(json.dumps(record), flush=True)
        result = dict(identity=identity, identity_sha256=digest_json(identity), history=history,
                      fit_trial_uids=[support_uids[i] for i in fit],
                      validation_trial_uids=[support_uids[i] for i in val], outer_test_trial_uids=test_uids,
                      outer_test_evaluated=args.mode == 'refit')
        if args.mode == 'refit':
            xtest = preprocess(adapter, raw['x_test_raw'], args.dataset)
            predictions, _ = evaluate(adapter, model, xtest, torch.as_tensor(raw['y_test'], dtype=torch.long), device)
            output = require_report_output(REPORTS_ROOT / 'fewshot/labram_regularization_tuning' / args.run_id / args.dataset / f'subject{args.subject+1:02d}' / f'seed{args.seed}' / 'predictions.csv')
            write_predictions(output, test_uids, raw['y_test'], predictions)
            result.update(predictions_path=str(output), predictions_sha256=file_hash(output),
                          accuracy_pct=float(100*np.mean(np.array(predictions)==raw['y_test'])),
                          balanced_accuracy_pct=float(100*balanced_accuracy_score(raw['y_test'], predictions)))
        write_json(path, result)
        print(f'[completed] {args.mode} {args.dataset} S{args.subject+1:02d} seed={args.seed} lr={learning_rate}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('search','refit'), required=True)
    p.add_argument('--dataset', choices=COUNTS, required=True)
    p.add_argument('--subject', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--candidate')
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', type=int)
    run(p.parse_args())


if __name__ == '__main__':
    main()
