"""Frozen BNCI2014001-only calibration CV and selected-winner workers."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import gc
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import config
from experiments.finetune import run_universal_brain as run
from experiments.finetune.tune_universal_brain import load_calibration, verify
from models.universal_brain.adapter import UniversalBrainAdapter, enforce_threads

TAG = 'tune_001_v1'
DATASET = 'BNCI2014001'
BASE = dict(lr=1e-4, probe_epochs=3, probe_lr=5e-4, batch_size=16,
            epochs=40, weight_decay=.05, label_smoothing=.1,
            reference=None, bandpass_hz=[.1, 75.])
CANDIDATES = {
    'A0_base': dict(BASE),
    'A1_lr2e4': dict(BASE, lr=2e-4),
    'A2_lr3e4': dict(BASE, lr=3e-4),
    'A3_lr5e4_ep20_ls0': dict(BASE, lr=5e-4, epochs=20, label_smoothing=0.),
    'A4_bs8_lr1e4': dict(BASE, batch_size=8),
    'A5_bs8_lr2e4_ls0': dict(BASE, lr=2e-4, batch_size=8, epochs=30,
                              weight_decay=.1, label_smoothing=0.),
    'A6_1stage_lr1e4_ls0': dict(BASE, probe_epochs=0, label_smoothing=0.),
    'A7_ep20_wd01_ls0': dict(BASE, epochs=20, weight_decay=.1, label_smoothing=0.),
    'B1_car_base': dict(BASE, reference='car'),
    'B2_car_lr2e4_ls0': dict(BASE, reference='car', lr=2e-4, epochs=30,
                              weight_decay=.1, label_smoothing=0.),
    'B3_car_bp4_40': dict(BASE, reference='car', bandpass_hz=[4., 40.]),
    'B4_car_bp8_30': dict(BASE, reference='car', bandpass_hz=[8., 30.]),
    'B5_car_1stage_lr25e6_ep50_ls0': dict(BASE, reference='car', probe_epochs=0,
                                        lr=2.5e-5, epochs=50, label_smoothing=0.),
}
SELECTION = ('Mean of 3 final-epoch inner-validation Balanced Accuracies per subject, '
             'then equal mean over 9 subjects. Best A is the maximum in A (ties: listed order); '
             'evaluate best A only if strictly above A0. Best B is the maximum in B '
             '(ties: listed order); evaluate B only if >=1.0 percentage point above '
             'max(A0,best_A), including when best_A is A0. No outer-test access for selection.')


def preregistration():
    return dict(schema=1, tag=TAG, dataset=DATASET, task='2-class 22-channel fewshot',
        seed=666, subjects_zero_based=list(range(9)), folds=3, expected_cells=351,
        inner_split='StratifiedKFold(3, shuffle=True, random_state=666)',
        scaler_fit='fresh RobustScaler on inner-train only; never all calibration',
        source='/data1/llx/BNCI2014001/wide_fre_band/',
        source_window='canonical 4s, 1000 samples at 250 Hz -> 800 samples at 200 Hz',
        outer_test_eeg_materialized=False, outer_test_scores_accessed=False,
        selection=SELECTION, candidates=CANDIDATES, a0_policy='rerun all 27 cells under this tag',
        architecture='unchanged universal-brain-base EEG + AttentivePool(768,8) + Linear',
        fixed_final_epoch=True, early_stopping=False, training_seed=666,
        dropout_seed=40667, shuffle_seed=100669, probe_weight_decay=0.,
        grad_clip=1., class_weights='inner-train labels only',
        cpu_threads=1, dataloader_workers=0, max_gpu_workers=4,
        gpu_policy='GPU 1..9; free>=6000 MiB and (util<100 or total processes<3); '
            'rank processes,util,-free; prefer distinct GPUs; share only if fewer than 4 eligible '
            'GPUs and total processes<2 and free>=12288 MiB; >=10s stagger; CUDA registration',
        formal_seeds=[666,667,668], formal_tags=['tune001_opt_v1','tune001_preproc_v1'])


def freeze_plan():
    path = run.ARTIFACT_ROOT / TAG / 'preregistration.json'
    value = preregistration()
    if path.exists() and json.loads(path.read_text()) != value:
        amendment = json.loads(path.with_name('resume_amendment.json').read_text())
        if (amendment['original_preregistration_sha256'] != run.sha256(path)
                or amendment['effective_plan'] != value
                or amendment['execution_code_sha256'] != cv_code_hashes()):
            raise ValueError('resume amendment differs from frozen evidence')
    if not path.exists():
        run.write_json(path, value)
    return value


def cv_code_hashes():
    return {**run.execution_code_hashes(),
        'experiments/finetune/tune_universal_brain.py': run.sha256(
            run.PROJECT_ROOT/'experiments/finetune/tune_universal_brain.py'),
        'experiments/finetune/tune_universal_brain_001.py': run.sha256(__file__)}


def verify_cell(record, identity=None):
    """Preserve exact original records; only the reviewed controller revision differs."""
    verify(record)
    original = record['identity']
    plan = freeze_plan()
    if original['preregistration'] != plan:
        amendment_path = run.ARTIFACT_ROOT/TAG/'resume_amendment.json'
        amendment = json.loads(amendment_path.read_text())
        retained = amendment['retained_cells'].get(record['identity_sha256'])
        if (retained is None or run.sha256(retained['path']) != retained['sha256']
                or original['preregistration'] != amendment['original_plan']):
            raise ValueError('unapproved historical CV identity')
    elif original['code_sha256'] != cv_code_hashes():
        raise ValueError('unapproved resumed CV source code')
    if identity is not None:
        expected = dict(identity)
        if original['preregistration'] != plan:
            # All numerical/model/source code is unchanged. Only this orchestration
            # file and additive plan differ, with the original digest preserved.
            old_code = dict(original['code_sha256'])
            new_code = dict(expected['code_sha256'])
            key = 'experiments/finetune/tune_universal_brain_001.py'
            old_code.pop(key); new_code.pop(key)
            if old_code != new_code:
                raise ValueError('numerical implementation changed across resume')
            expected['preregistration'] = original['preregistration']
            expected['code_sha256'] = original['code_sha256']
        if original != expected:
            raise ValueError('CV identity mismatch; refusing reuse')


def worker(args):
    enforce_threads()
    if args.gpu == 0:
        raise ValueError('GPU 0 is excluded')
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)
    torch.empty(1, device=device)
    torch.cuda.synchronize(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('bf16-mixed required')
    if args.stage == 'formal':
        decision_path = run.ARTIFACT_ROOT / TAG / 'decision.json'
        decision = json.loads(decision_path.read_text())
        if decision['preregistration'] != freeze_plan():
            raise ValueError('formal decision has a different plan')
        # Distribute complete subject/seed jobs. Selection is frozen
        # on disk before any outer-test EEG or outer-test score is read.
        for selected in decision['evaluate']:
            values = CANDIDATES[selected['candidate']]
            argv = ['--action','train','--protocol','fewshot','--datasets',DATASET,
                    '--tag',selected['tag'],'--resume']
            for key in ('lr','probe_epochs','probe_lr','batch_size','epochs','weight_decay','label_smoothing'):
                argv += ['--'+key.replace('_','-'), str(values[key])]
            argv += ['--reference',values['reference'] or 'none',
                     '--bandpass',*[str(x) for x in values['bandpass_hz']]]
            for subject in range(9):
                for seed_index,seed in enumerate((666,667,668)):
                    if (subject*3+seed_index)%args.worker_count != args.worker_index:
                        continue
                    formal_args = run.parse_args(argv+['--seeds',str(seed)])
                    run.run_cell(formal_args, DATASET, subject, seed, device)
        return
    plan = freeze_plan()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    code = cv_code_hashes()
    weight = Path(config.weight_path('universal_brain'))
    weight_hash = run.sha256(weight/'model.safetensors')
    runtime = run.runtime_evidence()
    for subject in range(9):
        block, source = load_calibration(DATASET, subject)
        if source['source_directory'] != '/data1/llx/BNCI2014001/wide_fre_band':
            raise ValueError('unverified source directory')
        folds = StratifiedKFold(3, shuffle=True, random_state=666).split(block['x'],block['y'])
        for fold,(train,val) in enumerate(folds):
            for candidate,values in CANDIDATES.items():
                job_index=(subject*3+fold)*len(CANDIDATES)+list(CANDIDATES).index(candidate)
                if job_index%args.worker_count != args.worker_index:
                    continue
                cfg = dict(config.load_model_config('universal_brain', DATASET, 'fewshot'), **values)
                adapter = UniversalBrainAdapter(device=str(device), **dict(cfg,
                    dataset_name=DATASET, seed=666, protocol='fewshot', checkpoint_dir=str(weight)))
                # Fresh fit inside each candidate/fold; no outer-test array is
                # even indexed by the calibration loader.
                train_x = adapter.fit_preprocess(block['x'][train])
                val_x = adapter.preprocess(block['x'][val])
                identity = dict(schema=1, dataset=DATASET, subject=subject, fold=fold,
                    candidate=candidate, seed=666, training=cfg, source=source,
                    pretrained_sha256=weight_hash, code_sha256=code, runtime=runtime,
                    gpu_name=torch.cuda.get_device_name(device), preregistration=plan,
                    preprocessing=adapter.preprocessor.provenance(),
                    inner_train={k:block[k][train].tolist() for k in ('y','uid','trial_uid')},
                    inner_val={k:block[k][val].tolist() for k in ('y','uid','trial_uid')})
                relative = Path(TAG)/'cv'/DATASET/f'subject{subject+1:02d}'/f'fold{fold}'/candidate
                root = run.ARTIFACT_ROOT/relative
                root.mkdir(parents=True,exist_ok=True)
                with (root/'cell.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    completion = root/'completed.json'
                    if completion.exists():
                        verify_cell(json.loads(completion.read_text()),identity)
                        continue
                    artifact_path = run.CACHE_ROOT/relative/'inner_val.npz'
                    if artifact_path.exists():
                        raise ValueError('orphan prediction artifact; refusing silent retraining')
                    random.seed(666); np.random.seed(666)
                    torch.default_generator.manual_seed(666); torch.cuda.manual_seed(666)
                    started = time.monotonic()
                    model = adapter.build(2)
                    torch.default_generator.manual_seed(40667); torch.cuda.manual_seed(40667)
                    adapter.finetune(model,train_x,block['y'][train],2,
                                     preprocessed=True,progress=False)
                    feats,logits = adapter.predict_preprocessed(model,val_x)
                    artifact = run.export_artifact(artifact_path,feats=feats,logits=logits,
                        block={k:block[k][val] for k in ('y','uid','trial_uid')},protocol='fewshot')
                    record = dict(identity=identity,identity_sha256=run.digest_json(identity),
                        validation_artifact=artifact,metrics=run.metrics(block['y'][val],logits.argmax(1)),
                        history=adapter.history,elapsed_seconds=time.monotonic()-started)
                    verify(record,identity)
                    run.write_json(completion,record)
                    print(json.dumps(dict(subject=subject+1,fold=fold,candidate=candidate,
                        **record['metrics'],elapsed_seconds=record['elapsed_seconds'])),flush=True)
                    del model
                    gc.collect(); torch.cuda.empty_cache()


def select():
    plan = freeze_plan()
    records = []
    seen = set()
    for path in sorted((run.ARTIFACT_ROOT/TAG/'cv'/DATASET).glob('subject*/fold*/*/completed.json')):
        record = json.loads(path.read_text())
        verify_cell(record)
        identity = record['identity']
        key = (identity['subject'],identity['fold'],identity['candidate'])
        if (key in seen or identity['dataset'] != DATASET or identity['seed'] != 666
                or identity['candidate'] not in CANDIDATES):
            raise ValueError('duplicate/wrong CV cell')
        seen.add(key)
        records.append(dict(path=str(path),**record))
    expected = {(s,f,c) for s in range(9) for f in range(3) for c in CANDIDATES}
    if seen != expected:
        raise ValueError(f'incomplete CV grid: {len(seen)}/{len(expected)}, missing={sorted(expected-seen)}')
    rows=[]
    for candidate,values in CANDIDATES.items():
        subject_means=[float(np.mean([r['metrics']['balanced_accuracy_pct'] for r in records
            if r['identity']['candidate']==candidate and r['identity']['subject']==s])) for s in range(9)]
        rows.append(dict(candidate=candidate,group=candidate[0],**values,
            cv_balanced_accuracy_pct=float(np.mean(subject_means)),subject_cv_ba_pct=subject_means))
    best_a=max((r for r in rows if r['group']=='A'),key=lambda r:r['cv_balanced_accuracy_pct'])
    best_b=max((r for r in rows if r['group']=='B'),key=lambda r:r['cv_balanced_accuracy_pct'])
    a0=rows[0]['cv_balanced_accuracy_pct']
    evaluate=[]
    if best_a['cv_balanced_accuracy_pct']>a0:
        evaluate.append(dict(candidate=best_a['candidate'],tag='tune001_opt_v1'))
    margin=best_b['cv_balanced_accuracy_pct']-max(a0,best_a['cv_balanced_accuracy_pct'])
    if margin>=1.:
        evaluate.append(dict(candidate=best_b['candidate'],tag='tune001_preproc_v1'))
    result=dict(preregistration=plan,complete_cells=len(records),candidates=rows,
        best_A=best_a['candidate'],best_B=best_b['candidate'],a0_cv_ba_pct=a0,
        b_margin_pp=margin,evaluate=evaluate,
        records=[dict(path=r['path'],identity_sha256=r['identity_sha256'],
                      prediction_sha256=r['validation_artifact']['sha256']) for r in records])
    path=run.ARTIFACT_ROOT/TAG/'decision.json'
    if path.exists() and json.loads(path.read_text())!=result:
        raise ValueError('frozen decision changed')
    if not path.exists():
        run.write_json(path,result)
    run.write_json(run.REPORT_ROOT/TAG/'cv_summary.json',result,report=True)
    print(json.dumps({k:result[k] for k in ('best_A','best_B','a0_cv_ba_pct','b_margin_pp','evaluate')}),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=('preregister','worker','select'),required=True)
    parser.add_argument('--stage',choices=('cv','formal'),default='cv')
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--worker-index',type=int,choices=range(4),default=0)
    parser.add_argument('--worker-count',type=int,choices=range(1,5),default=4)
    parser.add_argument('--folder')
    args=parser.parse_args()
    if args.action=='preregister':
        freeze_plan()
    elif args.action=='select':
        select()
    elif args.gpu is None:
        parser.error('worker needs GPU')
    else:
        worker(args)


if __name__=='__main__':
    main()
