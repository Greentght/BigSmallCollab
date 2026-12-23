"""Pre-registered calibration-only AP-FT CV. Never materializes outer-test EEG."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import config
from data import loso_source
from data.split import split_indices_with_val_ratio
from experiments.finetune import run_universal_brain as run
from experiments.storage import require_external_output, require_report_output
from models.universal_brain.adapter import UniversalBrainAdapter, enforce_threads

TAG = 'cv_tune_v1'
DATASETS = ('BNCI2014001', 'BNCI2014004')
CANDIDATES = {
    'C0_default': dict(probe_epochs=3, probe_lr=5e-4, lr=1e-4, epochs=40),
    'C1_p10_lr3e5_e30': dict(probe_epochs=10, probe_lr=5e-4, lr=3e-5, epochs=30),
    'C2_p10_lr1e5_e30': dict(probe_epochs=10, probe_lr=5e-4, lr=1e-5, epochs=30),
    'C3_p15_lr3e5_e40': dict(probe_epochs=15, probe_lr=5e-4, lr=3e-5, epochs=40),
    'C4_p10_plr1e3_lr3e5_e30': dict(probe_epochs=10, probe_lr=1e-3, lr=3e-5, epochs=30),
}
SELECTION = ('Equal-weight folds within subject, subjects within dataset, then the two datasets; '
             'rank final-epoch CV Balanced Accuracy descending, then BNCI2014001 descending, '
             'then total epochs ascending, then candidate order (simpler probe first). '
             'No early stopping, epoch selection, outer-test signals/predictions/scores or adaptive candidates.')


def load_calibration(dataset, subject):
    """Use identical canonical metadata/split, read/window only calibration rows.

    Full-file integrity hashing and split-label metadata are necessary to verify
    the source; no outer-test signal is indexed, transformed, fitted or scored.
    """
    fixed = run.protocol_settings()
    cfg = config.load_loso_dataset_config(dataset)
    index = loso_source._load_source_index(dataset, cfg, Path(cfg['source_directory']))
    subject_rows = np.flatnonzero(index['subjects'] == subject)
    local, _ = split_indices_with_val_ratio(np.arange(len(subject_rows)),
                                            index['y'][subject_rows], fixed['test_fraction'], 666)
    selected = subject_rows[local]
    source = np.load(Path(cfg['source_directory']) / 'X.npy', mmap_mode='r', allow_pickle=False)
    x = loso_source._canonical_window(source[index['source_rows'][selected]],
                                      int(cfg['native_sampling_rate_hz']))
    block = dict(x=x, y=index['y'][selected], uid=index['sample_uid'][selected],
                 trial_uid=index['trial_uid'][selected])
    evidence = dict(source_manifest_sha256=index['manifest_sha256'],
                    source_directory=str(index['source_dir']), selected_session=index['session'],
                    protocol_sha256=run.sha256(run.PROTOCOL_FILE),
                    outer_test_eeg_materialized=False, outer_test_scores_accessed=False)
    return block, evidence


def preregistration():
    return dict(schema=1, tag=TAG, seed=666, datasets=list(DATASETS), subjects_zero_based=list(range(9)),
                folds=3, inner_split='StratifiedKFold(3, shuffle=True, random_state=666)',
                scaler_fit='inner-train EEG only, freshly fitted per fold; reused across candidates',
                training_seed=666, dropout_seed=40667, batch_size=16, weight_decay=.05,
                probe_weight_decay=0., grad_clip=1., label_smoothing=.1,
                candidates=CANDIDATES, selection=SELECTION,
                alexmi_batch_decision='Uniform batch 16; drop_last=False, 12 trials give one update/epoch; no batch tuning.')


def verify(record, identity=None):
    if run.digest_json(record['identity']) != record['identity_sha256']:
        raise ValueError('CV identity digest mismatch')
    if identity is not None and identity != record['identity']:
        raise ValueError('CV identity mismatch; refusing reuse')
    artifact = record['validation_artifact']
    path = require_external_output(artifact['path'])
    if run.sha256(path) != artifact['sha256']:
        raise ValueError('CV prediction SHA256 mismatch')
    with np.load(path, allow_pickle=False) as arrays:
        for name in ('feats', 'logits'):
            if not np.isfinite(arrays[name]).all():
                raise ValueError('non-finite CV features/logits')
        expected = record['identity']['inner_val']
        for key in ('y', 'uid', 'trial_uid'):
            if arrays[key].tolist() != expected[key]:
                raise ValueError('CV validation split mismatch')
        if run.metrics(arrays['y'], arrays['logits'].argmax(1)) != record['metrics']:
            raise ValueError('CV metrics mismatch')


def worker(args):
    device = torch.device(f'cuda:{args.gpu}')
    if args.gpu == 0:
        raise ValueError('GPU 0 is excluded')
    # Controller admits idle >=20 GiB GPUs, then registers one worker per GPU.
    torch.cuda.set_device(device)
    torch.empty(1, device=device)
    torch.cuda.synchronize(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    code = {**run.execution_code_hashes(), __file__: run.sha256(__file__)}
    weight = Path(config.weight_path('universal_brain'))
    weight_hash = run.sha256(weight / 'model.safetensors')
    runtime = run.runtime_evidence()
    jobs = [(dataset, subject) for dataset in DATASETS for subject in range(9)]
    for job_index, (dataset, subject) in enumerate(jobs):
        if job_index % args.worker_count != args.worker_index:
            continue
        block, source = load_calibration(dataset, subject)
        folds = StratifiedKFold(3, shuffle=True, random_state=666).split(block['x'], block['y'])
        for fold, (train, val) in enumerate(folds):
            base = config.load_model_config('universal_brain', dataset, 'fewshot')
            prep = UniversalBrainAdapter(device=str(device), **dict(base, dataset_name=dataset,
                seed=666, protocol='fewshot', source_band=([0.,120.] if dataset == 'BNCI2014004' else [.1,75.])))
            # Critically, fit only these inner-train epochs, never all calibration.
            train_x = prep.fit_preprocess(block['x'][train])
            val_x = prep.preprocess(block['x'][val])
            preprocessing = prep.preprocessor.provenance()
            for candidate, values in CANDIDATES.items():
                cfg = dict(base, **values)
                identity = dict(schema=1, dataset=dataset, subject=subject, fold=fold,
                    candidate=candidate, seed=666, training=cfg, source=source,
                    pretrained_sha256=weight_hash, code_sha256=code, runtime=runtime,
                    gpu_name=torch.cuda.get_device_name(device), preregistration=preregistration(),
                    preprocessing=preprocessing,
                    inner_train={k:block[k][train].tolist() for k in ('y','uid','trial_uid')},
                    inner_val={k:block[k][val].tolist() for k in ('y','uid','trial_uid')})
                relative = Path(TAG) / dataset / f'subject{subject+1:02d}' / f'fold{fold}' / candidate
                completion = run.ARTIFACT_ROOT / relative / 'completed.json'
                if completion.exists():
                    verify(json.loads(completion.read_text()), identity)
                    continue
                random.seed(666)
                np.random.seed(666)
                torch.default_generator.manual_seed(666)
                torch.cuda.manual_seed(666)
                adapter = UniversalBrainAdapter(device=str(device), **dict(cfg,
                    dataset_name=dataset, seed=666, protocol='fewshot', checkpoint_dir=str(weight)))
                started = time.monotonic()
                model = adapter.build(2)
                torch.default_generator.manual_seed(40667)
                torch.cuda.manual_seed(40667)
                # No validation enters optimization or checkpoint/epoch selection.
                adapter.finetune(model, train_x, block['y'][train], 2,
                                 preprocessed=True, progress=False)
                feats, logits = adapter.predict_preprocessed(model, val_x)
                artifact = run.export_artifact(run.CACHE_ROOT / relative / 'inner_val.npz',
                    feats=feats, logits=logits, block={k:block[k][val] for k in ('y','uid','trial_uid')},
                    protocol='fewshot')
                record = dict(identity=identity, identity_sha256=run.digest_json(identity),
                    validation_artifact=artifact, metrics=run.metrics(block['y'][val],logits.argmax(1)),
                    history=adapter.history, elapsed_seconds=time.monotonic()-started)
                verify(record, identity)
                run.write_json(completion, record)
                print(json.dumps(dict(dataset=dataset, subject=subject, fold=fold,
                    candidate=candidate, **record['metrics'], elapsed_seconds=record['elapsed_seconds'])),flush=True)
                del model, adapter
                gc.collect()
                torch.cuda.empty_cache()


def summarize():
    records = []
    seen = set()
    for path in sorted((run.ARTIFACT_ROOT / TAG).glob('*/subject*/fold*/*/completed.json')):
        record = json.loads(path.read_text())
        verify(record)
        item = record['identity']
        key = (item['dataset'], item['subject'], item['fold'], item['candidate'])
        if key in seen:
            raise ValueError('duplicate CV cell')
        seen.add(key)
        records.append(record)
    expected = {(d,s,f,c) for d in DATASETS for s in range(9) for f in range(3) for c in CANDIDATES}
    if seen != expected:
        raise ValueError(f'incomplete CV grid: {len(seen)}/{len(expected)}; missing={sorted(expected-seen)}')
    rows=[]
    for candidate, values in CANDIDATES.items():
        row=dict(candidate=candidate, **values)
        for dataset in DATASETS:
            subject_means=[np.mean([r['metrics']['balanced_accuracy_pct'] for r in records
                if r['identity']['candidate']==candidate and r['identity']['dataset']==dataset
                and r['identity']['subject']==subject]) for subject in range(9)]
            row[dataset+'_cv_balanced_accuracy_pct']=float(np.mean(subject_means))
        row['selection_score_pct']=float(np.mean([row[d+'_cv_balanced_accuracy_pct'] for d in DATASETS]))
        rows.append(row)
    ranked=sorted(rows,key=lambda r:(-r['selection_score_pct'],
        -r[DATASETS[0]+'_cv_balanced_accuracy_pct'],r['epochs'],list(CANDIDATES).index(r['candidate'])))
    result=dict(preregistration=preregistration(), complete_cells=len(records), expected_cells=270,
                candidates=rows, ranking=[r['candidate'] for r in ranked], selected=ranked[0],
                fold_records=[dict(completion_identity=r['identity_sha256'],
                    dataset=r['identity']['dataset'],subject=r['identity']['subject'],fold=r['identity']['fold'],
                    candidate=r['identity']['candidate'],**r['metrics']) for r in records])
    dest=require_report_output(run.REPORT_ROOT / TAG / 'cv_summary.json').parent
    run.write_json(dest/'cv_summary.json',result,report=True)
    with require_report_output(dest/'cv_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines=['# Calibration-only AP-FT CV', '', SELECTION, '',
        '| Candidate | Probe epochs | Probe LR | FT LR | Epochs | 001 CV BA (%) | 004 CV BA (%) | Selection (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['candidate']} | {r['probe_epochs']} | {r['probe_lr']:g} | {r['lr']:g} | {r['epochs']} | "
            f"{r[DATASETS[0]+'_cv_balanced_accuracy_pct']:.8f} | {r[DATASETS[1]+'_cv_balanced_accuracy_pct']:.8f} | {r['selection_score_pct']:.8f} |")
    lines += ['',f"Selected: **{ranked[0]['candidate']}**. Verified 270/270 inner-validation artifacts.", '',
              'Seed 666 calibration only; 9 subjects per dataset, 3 stratified folds per subject. '
              'Scalers fit inner-train only. Fixed final epoch. No outer-test EEG or scores accessed. '
              'Uniform batch 16 is frozen before evaluation, including AlexMI (one update per epoch).']
    require_report_output(dest/'cv_summary.md').write_text('\n'.join(lines)+'\n')
    run.write_json(run.ARTIFACT_ROOT/TAG/'decision.json',result)
    print(json.dumps(result['selected']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=['preregister','worker','summarize'],required=True)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--worker-index',type=int,default=0)
    parser.add_argument('--worker-count',type=int,default=3)
    parser.add_argument('--folder',help=argparse.SUPPRESS)  # shared resource reservation
    args=parser.parse_args()
    enforce_threads()
    if args.action=='preregister':
        path=run.ARTIFACT_ROOT/TAG/'preregistration.json'
        value=preregistration()
        if path.exists() and json.loads(path.read_text())!=value:
            raise ValueError('preregistration already frozen')
        run.write_json(path,value)
    elif args.action=='worker':
        if args.gpu is None or not 0<=args.worker_index<args.worker_count:
            parser.error('worker requires GPU and valid worker index/count')
        worker(args)
    else:
        summarize()


if __name__=='__main__':
    main()
