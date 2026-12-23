"""Audit frozen 001 calibration selection and report the selected outer tests."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import config
from experiments.finetune import run_universal_brain as run
from experiments.finetune import tune_universal_brain_001 as tune
from experiments.finetune.tune_universal_brain import load_calibration, verify
from experiments.finetune.report_universal_brain_tuning import interval
from models.universal_brain.preprocessing import EegPreprocessor

SEEDS=(666,667,668)
METRICS=('accuracy_pct','balanced_accuracy_pct','kappa')
MODEL_NAMES={'cbramod':'CBraMod','neurogpt':'NeuroGPT','mirepnet':'MIRepNet',
             'ifnet':'IFNet','adfcnn':'ADFCNN','eegnet':'EEGNet'}


def finite_outputs(record):
    values=[record['elapsed_seconds'],*record['metrics'].values()]
    values += [v for h in record['history'] for v in h.values()
               if isinstance(v,(int,float))]
    if not np.isfinite(values).all():
        raise ValueError('non-finite saved metric/history/timing')


def csv_file(path,rows):
    path=run.require_report_output(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def audit_cv(decision):
    cells=[]; hashes=set(); old_a0=[]
    pretrained_sha256=run.sha256(Path(config.weight_path('universal_brain'))/'model.safetensors')
    for subject in range(9):
        block,source=load_calibration(tune.DATASET,subject)
        for fold,(train,val) in enumerate(StratifiedKFold(3,shuffle=True,random_state=666).split(block['x'],block['y'])):
            for candidate,values in tune.CANDIDATES.items():
                path=(run.ARTIFACT_ROOT/tune.TAG/'cv'/tune.DATASET/
                      f'subject{subject+1:02d}'/f'fold{fold}'/candidate/'completed.json')
                record=json.loads(path.read_text()); tune.verify_cell(record)
                finite_outputs(record)
                identity=record['identity']
                cfg=dict(config.load_model_config('universal_brain',tune.DATASET,'fewshot'),**values)
                if identity['training']!=cfg or identity['source']!=source:
                    raise ValueError('CV training/source mismatch')
                if identity['pretrained_sha256']!=pretrained_sha256:
                    raise ValueError('CV official pretrained-weight mismatch')
                # verify_cell admits only exact retained originals or the frozen
                # additive resume revision, without changing historical files.
                numerical=dict(identity['code_sha256'])
                numerical.pop('experiments/finetune/tune_universal_brain_001.py')
                hashes.add(run.digest_json(numerical))
                for role,index in [('inner_train',train),('inner_val',val)]:
                    if identity[role]!={k:block[k][index].tolist() for k in ('y','uid','trial_uid')}:
                        raise ValueError('CV split differs from canonical calibration-only 3-fold split')
                prep=EegPreprocessor(reference=values['reference'],bandpass_hz=values['bandpass_hz'])
                prep.fit_transform(block['x'][train])
                if prep.provenance()!=identity['preprocessing']:
                    raise ValueError('CV scaler/preprocessing differs from independent inner-train refit')
                if (len(record['history'])!=values['epochs'] or
                        any('val_loss' in h or 'val_bal_acc' in h for h in record['history']) or
                        any(h['updates']!=int(np.ceil(len(train)/values['batch_size'])) for h in record['history'])):
                    raise ValueError('CV budget or fixed-final-epoch violation')
                cells.append(dict(candidate=candidate,subject_one_based=subject+1,fold=fold,
                    n_train=len(train),n_val=len(val),**record['metrics'],
                    elapsed_seconds=record['elapsed_seconds'],
                    optimizer_updates=sum(h['updates'] for h in record['history']),
                    completion_path=str(path),identity_sha256=record['identity_sha256'],
                    completion_sha256=run.sha256(path),
                    npz_path=record['validation_artifact']['path'],
                    npz_sha256=record['validation_artifact']['sha256']))
                if candidate=='A0_base':
                    old_path=(run.ARTIFACT_ROOT/'cv_tune_v1'/tune.DATASET/
                        f'subject{subject+1:02d}'/f'fold{fold}'/'C0_default/completed.json')
                    old=json.loads(old_path.read_text()); verify(old)
                    with np.load(old['validation_artifact']['path'],allow_pickle=False) as a, \
                            np.load(record['validation_artifact']['path'],allow_pickle=False) as b:
                        equal={k:bool(np.array_equal(a[k],b[k])) for k in ('y','uid','trial_uid','logits','feats')}
                    old_a0.append(dict(subject_one_based=subject+1,fold=fold,
                        old_balanced_accuracy_pct=old['metrics']['balanced_accuracy_pct'],
                        new_balanced_accuracy_pct=record['metrics']['balanced_accuracy_pct'],
                        arrays_identical=equal,
                        initial_history_equal_epochs=next((i for i,(a,b) in enumerate(
                            zip(old['history'],record['history'])) if a!=b),len(record['history'])),
                        scaler_identical=all(old['identity']['preprocessing'][k]==identity['preprocessing'][k]
                            for k in ('scaler_center','scaler_scale'))))
    if len(cells)!=351 or len(hashes)!=1:
        raise ValueError('CV incomplete or mixed source-code identities')
    return cells,old_a0


def collect(tag,expected_cfg=None):
    records={}; sources=[]; fingerprint=None
    root=run.ARTIFACT_ROOT/tag/'fewshot'/tune.DATASET
    for path in sorted(root.glob('subject*/seed*/completed.json')):
        record=json.loads(path.read_text()); run.verify_completion(record)
        finite_outputs(record)
        identity=record['identity']; key=(identity['subject'],identity['seed'])
        if key in records or identity['dataset']!=tune.DATASET or identity['protocol']!='fewshot' or identity['smoke']:
            raise ValueError('duplicate/wrong formal record')
        if expected_cfg is not None and identity['training']!=expected_cfg:
            raise ValueError('formal recipe differs from selected candidate')
        cfg=identity['training']
        if (record['selected_epoch']!=cfg['epochs'] or len(record['history'])!=cfg['epochs'] or
                any(h['updates']!=int(np.ceil(len(identity['splits']['train']['y'])/cfg['batch_size']))
                    for h in record['history'])):
            raise ValueError('formal fixed-epoch/update budget mismatch')
        fp={k:identity[k] for k in ('training','code_sha256','pretrained_sha256','pretrained_config_sha256')}
        fp['source']=identity['source']['source']['manifest_sha256']
        if fingerprint is not None and fingerprint!=fp:
            raise ValueError('mixed formal recipes, weights or source-code identities')
        fingerprint=fp
        roles=identity['splits']
        if set(roles['train']['trial_uid']) & set(roles['test']['trial_uid']):
            raise ValueError('overlapping formal calibration/test trials')
        records[key]=record
        sources.append(dict(tag=tag,subject_one_based=key[0]+1,seed=key[1],path=str(path),
            completion_sha256=run.sha256(path),
            identity_sha256=record['identity_sha256'],
            artifacts=record['artifacts'],training=cfg))
    expected={(s,seed) for s in range(9) for seed in SEEDS}
    if set(records)!=expected:
        raise ValueError(f'incomplete {tag} grid; missing={sorted(expected-set(records))}')
    return records,sources


def baselines(pilot):
    frozen_path=run.RESULTS_ROOT/'bidir/all45_nocam_vs_kd_v1/frozen.json'
    frozen=json.loads(frozen_path.read_text())
    records={}; sources=[]
    for key,value in frozen['references'].items():
        if key.split(':')[1]!=tune.DATASET:
            continue
        for model,ref in value['ce'].items():
            if model not in MODEL_NAMES:
                continue
            cell=(model,ref['subject'],ref['seed'])
            path=Path(ref['path']); pred=path.with_name('predictions.npz')
            if run.sha256(path)!=ref['evaluation_sha256'] or run.sha256(pred)!=ref['predictions_sha256']:
                raise ValueError('frozen CE reference SHA256 mismatch')
            evaluation=json.loads(path.read_text())
            if evaluation['identity']!=ref['identity']:
                raise ValueError('frozen CE reference identity mismatch')
            if 'pair' in ref['identity']:
                big,small=ref['identity']['pair'].split('_')
                role='big' if model==big else 'small' if model==small else None
                metric_key=role+'_accuracy' if role is not None else None
            elif model=='mirepnet' and ref['identity'].get('kind')=='teacher':
                role='mirepnet'
                metric_key='accuracy_percent'
            else:
                raise ValueError('unrecognized CE reference schema')
            if role is None or ref['model']!=model:
                raise ValueError('CE model/pair mismatch')
            ub=pilot[(ref['subject'],ref['seed'])]['identity']
            if ref['identity']['source_manifest_sha256']!=ub['source']['source']['manifest_sha256']:
                raise ValueError('CE source mismatch')
            for part,field in [('train','train_uid_sha256'),('test','test_uid_sha256')]:
                import hashlib
                digest=hashlib.sha256(json.dumps(ub['splits'][part]['trial_uid'],ensure_ascii=False).encode()).hexdigest()
                if digest!=ref['identity'][field]:
                    raise ValueError('CE split mismatch')
            with np.load(pred,allow_pickle=False) as a:
                if (a['uids'].tolist()!=ub['splits']['test']['trial_uid'] or
                        a['y'].tolist()!=ub['splits']['test']['y']):
                    raise ValueError('CE retained prediction labels/UID mismatch')
                score=run.metrics(a['y'],a[role])
            saved_accuracy=(evaluation[metric_key][model] if role=='mirepnet'
                            else evaluation[metric_key])
            if score['accuracy_pct']!=saved_accuracy:
                raise ValueError('CE metric recomputation mismatch')
            if cell in records and records[cell]!=score:
                raise ValueError('conflicting CE sources for the same model/subject/seed')
            records[cell]=score
            sources.append(dict(model=MODEL_NAMES[model],subject_one_based=ref['subject']+1,
                seed=ref['seed'],evaluation_path=str(path),evaluation_sha256=ref['evaluation_sha256'],
                prediction_path=str(pred),prediction_sha256=ref['predictions_sha256']))
    if set(records)!={(m,s,seed) for m in MODEL_NAMES for s in range(9) for seed in SEEDS}:
        raise ValueError('incomplete CE reference grid')
    return records,sources,dict(path=str(frozen_path),sha256=run.sha256(frozen_path))


def aggregate(tag,records):
    seed_rows=[]; subject_rows=[]
    for seed in SEEDS:
        seed_rows.append(dict(tag=tag,seed=seed,**{m:float(np.mean([records[(s,seed)]['metrics'][m]
            for s in range(9)])) for m in METRICS}))
    for subject in range(9):
        row=dict(tag=tag,subject_one_based=subject+1)
        for metric in METRICS:
            values=[records[(subject,seed)]['metrics'][metric] for seed in SEEDS]
            row[metric]=float(np.mean(values)); row[metric+'_seed_sd']=float(np.std(values,ddof=1))
        subject_rows.append(row)
    summary=dict(tag=tag,subjects=9,seeds='666,667,668',cells=27)
    for metric in METRICS:
        values=[r[metric] for r in seed_rows]
        summary[metric]=float(np.mean(values))
        summary[metric+'_seed_sd']=float(np.std(values,ddof=1))
        lo,hi=interval([r[metric] for r in subject_rows])
        summary[metric+'_subject_bootstrap_ci95_low']=lo
        summary[metric+'_subject_bootstrap_ci95_high']=hi
    summary['training_prediction_seconds_sum']=sum(r['elapsed_seconds'] for r in records.values())
    summary['optimizer_updates_sum']=sum(h['updates'] for r in records.values() for h in r['history'])
    return summary,seed_rows,subject_rows


def audit_dispatch():
    from experiments.finetune.dispatch_universal_brain_001 import eligible_devices, POLICY
    amendment=json.loads((run.ARTIFACT_ROOT/tune.TAG/'resume_amendment.json').read_text())
    rows=[]
    for stage in ('verify','cv','formal'):
        root=run.ARTIFACT_ROOT/tune.TAG/'dispatch_logs'/stage
        dispatch=sorted(root.glob('dispatch_*.json'))
        if not dispatch:
            if stage=='formal':
                continue
            raise ValueError('missing dispatch evidence')
        for path in dispatch:
            entries=json.loads(path.read_text())
            for entry in entries:
                gpu=next(d for d in entry['snapshot'] if d['gpu']==entry['gpu'])
                if entry.get('policy')==POLICY:
                    ranked=eligible_devices(entry['snapshot'],set(entry['own_gpus_before']))
                    if not ranked or ranked[0]['gpu']!=entry['gpu']:
                        raise ValueError('GPU admission/ranking violation')
                    if entry['shared_workers']>=10:
                        raise ValueError('shared worker admission violation')
                elif gpu['gpu']==0 or gpu['utilization_pct']!=0 or gpu['free_mib']<20480:
                    raise ValueError('historical GPU admission violation')
            if any(b['time']-a['time']<10 for a,b in zip(entries,entries[1:])):
                raise ValueError('GPU stagger violation')
            outcome=path.with_name(path.name.replace('dispatch_','outcomes_'))
            if str(path) in amendment['interrupted_dispatches']:
                rows.append(dict(stage=stage,path=str(path),sha256=run.sha256(path),
                    status='user-stopped before resume; completed cells independently verified'))
                continue
            exits=json.loads(outcome.read_text())
            if len(exits)!=len(entries) or any(o['exit_code']!=0 for o in exits):
                raise ValueError('worker exit audit failed')
            rows.append(dict(stage=stage,path=str(path),sha256=run.sha256(path),outcomes=exits))
            if stage=='verify':
                log=Path(entries[0]['log'])
                if '59 passed' not in log.read_text():
                    raise ValueError('full CUDA-enabled unit tests did not pass')
                rows[-1]['test_log']=dict(path=str(log),sha256=run.sha256(log),result='59 passed')
    return rows


def cleanup(tags):
    # The dispatcher invokes this report only after all workers have exited.
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv=path.read_bytes().decode().split('\0')
        except (OSError,UnicodeDecodeError):
            continue
        if 'experiments.finetune.tune_universal_brain_001' in argv and 'worker' in argv:
            raise ValueError('a tuning worker is still live; refusing cleanup')
    removed=[]
    allowed={'training_state.pt','training_state.pt.tmp','best.pt','best.pt.tmp'}
    for tag in tags:
        for root in (run.ARTIFACT_ROOT/tag,run.CACHE_ROOT/tag):
            for path in root.rglob('*'):
                if path.is_file() and path.suffix in ('.pt','.tmp'):
                    if path.name not in allowed:
                        raise ValueError(f'unexpected model artifact: {path}')
                    removed.append(str(path)); path.unlink()
    return removed


def main():
    decision=tune.select()  # every selection input is reverified before reporting
    destination=run.REPORT_ROOT/tune.TAG
    cv_rows,a0_parity=audit_cv(decision)
    pilot,sources=collect('pilot_v1')
    groups={'pilot_v1':pilot}
    for chosen in decision['evaluate']:
        cfg=dict(config.load_model_config('universal_brain',tune.DATASET,'fewshot'),
                 **tune.CANDIDATES[chosen['candidate']])
        records,new_sources=collect(chosen['tag'],cfg)
        for key,record in records.items():
            old=pilot[key]['identity']; new=record['identity']
            if old['splits']!=new['splits'] or old['source']!=new['source']:
                raise ValueError('selected result/pilot source or ordered split differs')
            if old['pretrained_sha256']!=new['pretrained_sha256']:
                raise ValueError('selected result/pilot pretrained weights differ')
        groups[chosen['tag']]=records; sources+=new_sources
    ce,ce_sources,frozen_source=baselines(pilot)
    dispatch=audit_dispatch()
    preserve_path=run.ARTIFACT_ROOT/tune.TAG/'preservation_manifest.json'
    preserve=json.loads(preserve_path.read_text())
    changed=[p for p,h in preserve.items() if not Path(p).is_file() or run.sha256(p)!=h]
    if changed:
        raise ValueError(f'historical files changed: {changed}')
    removed=cleanup([tune.TAG,*[x['tag'] for x in decision['evaluate']]])
    summaries=[]; seeds=[]; subjects=[]; pairs=[]
    for tag,records in groups.items():
        summary,seed_rows,subject_rows=aggregate(tag,records)
        summaries.append(summary); seeds+=seed_rows; subjects+=subject_rows
        if tag!='pilot_v1':
            for metric in METRICS:
                diffs=[float(np.mean([records[(s,seed)]['metrics'][metric]-
                    pilot[(s,seed)]['metrics'][metric] for seed in SEEDS])) for s in range(9)]
                lo,hi=interval(diffs)
                pairs.append(dict(tag=tag,metric=metric,mean_delta=float(np.mean(diffs)),
                    paired_subject_bootstrap_ci95_low=lo,paired_subject_bootstrap_ci95_high=hi,
                    positive_subjects=sum(v>0 for v in diffs),zero_subjects=sum(v==0 for v in diffs),
                    negative_subjects=sum(v<0 for v in diffs),subject_deltas=diffs))
    ce_summary=[]
    for model,name in MODEL_NAMES.items():
        ce_summary.append(dict(model=name,**{m:float(np.mean([np.mean([
            ce[(model,s,seed)][m] for s in range(9)]) for seed in SEEDS])) for m in METRICS}))
    side=[]
    for subject in range(9):
        row=dict(subject_one_based=subject+1)
        for tag in groups:
            match=next(r for r in subjects if r['tag']==tag and r['subject_one_based']==subject+1)
            for metric in ('accuracy_pct','balanced_accuracy_pct'):
                row[tag+'_'+metric]=match[metric]
        for model,name in MODEL_NAMES.items():
            row[name+'_accuracy_pct']=float(np.mean([ce[(model,subject,seed)]['accuracy_pct'] for seed in SEEDS]))
        side.append(row)
    cv_table=[]
    for row in decision['candidates']:
        cells=[c for c in cv_rows if c['candidate']==row['candidate']]
        flat={k:v for k,v in row.items() if k!='subject_cv_ba_pct'}
        lo,hi=interval(row['subject_cv_ba_pct'])
        flat.update(subject_bootstrap_ci95_low=lo,subject_bootstrap_ci95_high=hi,
            elapsed_seconds_sum=sum(c['elapsed_seconds'] for c in cells),
            optimizer_updates_sum=sum(c['optimizer_updates'] for c in cells))
        cv_table.append(flat)
    audit=dict(cv_cells=351,formal_cells={tag:len(r) for tag,r in groups.items()},
        framework_baseline_cells=len(ce),
        verified_npz_sha256=True,recomputed_metrics=True,finite_outputs=True,
        calibration_inner_train_scaler_refit=True,
        canonical_ordered_splits_verified=True,selection_uses_outer_test=False,
        architecture_unchanged=True,unit_tests='59 passed',dispatch=dispatch,
        historical_files_preserved=len(preserve),preservation_manifest_sha256=run.sha256(preserve_path),
        removed_temporary_checkpoints=removed,remaining_temporary_checkpoints=[],
        decision_sha256=run.sha256(run.ARTIFACT_ROOT/tune.TAG/'decision.json'),
        report_code_sha256=run.sha256(__file__),
        resume_amendment_path=str(run.ARTIFACT_ROOT/tune.TAG/'resume_amendment.json'),
        resume_amendment_sha256=run.sha256(run.ARTIFACT_ROOT/tune.TAG/'resume_amendment.json'))
    test_path=run.ARTIFACT_ROOT/tune.TAG/'dispatcher_tests.json'
    tests=json.loads(test_path.read_text())
    if tests['exit_code']!=0 or not tests['result'].startswith('4 passed'):
        raise ValueError('dispatcher boundary/reservation tests failed')
    audit['dispatcher_tests']=dict(path=str(test_path),sha256=run.sha256(test_path),**tests)
    report=dict(dataset=tune.DATASET,protocol='fewshot',seeds=list(SEEDS),
        aggregation='equal subjects within each seed, then equal seeds; CV equal folds then subjects',
        selection=decision,cv_table=cv_table,a0_historical_parity=a0_parity,
        outer_test_summary=summaries,per_seed=seeds,per_subject=subjects,
        paired_differences_vs_pilot=pairs,subject_comparison=side,
        existing_ce_references=ce_summary,baseline_frozen_source=frozen_source,
        formal_sources=sources,ce_sources=ce_sources,audit=audit,
        caveats=['13-candidate calibration selection has winner uncertainty; no outer-test retuning.',
            'Preprocessing comparisons keep a separate tag and do not overwrite pilot_v1.',
            'Subject patterns and outer-test differences are post-hoc evaluation, not selection evidence.',
            'Existing CE models differ in preprocessing, RNG and budget; these are performance references.',
            'Pretraining overlap with BNCI2014001 cannot be excluded.',
            'The common-mode/drift hypothesis is not established causally by score changes alone.'])
    old_a0_mean=float(np.mean([r['old_balanced_accuracy_pct'] for r in a0_parity]))
    identical_a0=sum(all(r['arrays_identical'].values()) for r in a0_parity)
    report['a0_rerun_audit']=dict(historical_cv_ba_pct=old_a0_mean,
        current_cv_ba_pct=decision['a0_cv_ba_pct'],bitwise_identical_cells=identical_a0,total_cells=27,
        all_scalers_identical=all(r['scaler_identical'] for r in a0_parity))
    if identical_a0<27:
        report['caveats'].append('A0 rerun is not bitwise identical to historical C0. '
            'All selection comparisons use this round\'s A0. Matching scaler statistics and initial '
            'training steps with later divergence are consistent with CUDA/bf16 numerical variation, '
            'but the precise source of the divergence has not been isolated.')
    run.write_json(destination/'report.json',report,report=True)
    csv_file(destination/'report.csv',[
        *[dict(record_type='cv_candidate',**r) for r in cv_table],
        *[dict(record_type='outer_test_summary',**r) for r in summaries],
        *[dict(record_type='per_seed',**r) for r in seeds],
        *[dict(record_type='subject_comparison',**r) for r in side],
        *[dict(record_type='framework_reference',**r) for r in ce_summary],
        dict(record_type='selection',best_A=decision['best_A'],best_B=decision['best_B'],
             b_margin_pp=decision['b_margin_pp'],selected=decision['evaluate'])])
    csv_file(destination/'cv_summary.csv',cv_table)
    csv_file(destination/'cv_folds.csv',cv_rows)
    csv_file(destination/'per_seed.csv',seeds)
    csv_file(destination/'per_subject.csv',subjects)
    csv_file(destination/'subject_comparison.csv',side)
    csv_file(destination/'existing_ce_references.csv',ce_summary)
    if pairs:
        csv_file(destination/'paired_differences.csv',pairs)
    lines=['# Universal Brain: BNCI2014001 tuning', '',
        '2-class, 22 channels, fewshot; unchanged universal-brain-base EEG + AttentivePool(768,8) + Linear.', '',
        '## Calibration-only selection', '',tune.SELECTION,'',
        '351/351 cells verified. Seed 666 calibration only; 9 subjects × 3 stratified folds × 13 candidates. '
        'Every scaler independently refitted on inner-train only; outer-test EEG was never materialized by CV.', '',
        '| Candidate | Reference | Band (Hz) | LR | Probe epochs | Batch | Epochs | WD | LS | CV BA (%) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in cv_table:
        lines.append(f"| {r['candidate']} | {r['reference']} | {r['bandpass_hz']} | {r['lr']:g} | "
            f"{r['probe_epochs']} | {r['batch_size']} | {r['epochs']} | {r['weight_decay']:g} | "
            f"{r['label_smoothing']:g} | {r['cv_balanced_accuracy_pct']:.8f} |")
    lines+=['',f"Best A: **{decision['best_A']}**. Best B: **{decision['best_B']}**. "
        f"B margin above max(A0,best A): **{decision['b_margin_pp']:.8f} pp**.",
        'Evaluated: '+(', '.join(f"{x['candidate']} → `{x['tag']}`" for x in decision['evaluate']) or 'none; neither rule triggered')+'.', '',
        '## Outer-test results', '',
        'Fixed final epoch on each complete calibration split. Seeds 666, 667, 668; 27 subject/seed cells per recipe. '
        'Scores equally average the nine subjects within seed, then the three seed means. SD is sample SD of the three seed means. '
        'Confidence intervals resample subjects after seed averaging (20,000 bootstrap draws); descriptive, not selection criteria.', '',
        '| Recipe | Accuracy (%) | Seed SD | BA (%) | Seed SD | Kappa | Sum training/prediction seconds | Updates |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['tag']} | {r['accuracy_pct']:.8f} | {r['accuracy_pct_seed_sd']:.8f} | "
            f"{r['balanced_accuracy_pct']:.8f} | {r['balanced_accuracy_pct_seed_sd']:.8f} | {r['kappa']:.8f} | "
            f"{r['training_prediction_seconds_sum']:.2f} | {r['optimizer_updates_sum']} |")
    lines+=['','| Recipe | Seed | Accuracy (%) | BA (%) | Kappa |','|---|---:|---:|---:|---:|']
    for r in seeds:
        lines.append(f"| {r['tag']} | {r['seed']} | {r['accuracy_pct']:.8f} | {r['balanced_accuracy_pct']:.8f} | {r['kappa']:.8f} |")
    if pairs:
        lines+=['','| Recipe vs pilot | Metric | Mean delta | Paired-subject 95% CI | Subjects + / = / − |',
                '|---|---|---:|---|---|']
        for r in pairs:
            lines.append(f"| {r['tag']} | {r['metric']} | {r['mean_delta']:.8f} | "
                f"[{r['paired_subject_bootstrap_ci95_low']:.8f}, {r['paired_subject_bootstrap_ci95_high']:.8f}] | "
                f"{r['positive_subjects']} / {r['zero_subjects']} / {r['negative_subjects']} |")
    columns=[(tag,tag+'_accuracy_pct') for tag in groups]+[(name,name+'_accuracy_pct') for name in MODEL_NAMES.values()]
    lines+=['','## Subject comparison (post-hoc)', '',
        'Accuracy (%), equal mean of seeds 666/667/668. CE references have different training budgets, preprocessing and numerical RNG. '
        'Their broadband sources and ordered calibration/test trials were checked against pilot. Full-precision values and retained prediction sources are in JSON/CSV.', '',
        '| Subject | '+' | '.join(name for name,_ in columns)+' |',
        '|---|'+'---:|'*len(columns)]
    for r in side:
        lines.append(f"| S{r['subject_one_based']} | "+' | '.join(f'{r[key]:.8f}' for _,key in columns)+' |')
    means={r['tag']:r['accuracy_pct'] for r in summaries}
    means.update({r['model']:r['accuracy_pct'] for r in ce_summary})
    lines+=['| Mean | '+' | '.join(f'{means[name]:.8f}' for name,_ in columns)+' |','',
        'Historical headline references (rounded Accuracy %): pilot 64.10, CBraMod 75.14, NeuroGPT 75.91, '
        'MIRepNet 80.12, IFNet 72.09, ADFCNN 72.68, EEGNet 68.46. The table above is independently recomputed from retained predictions.', '',
        '## Audit and interpretation', '',
        f"Unit tests: **59 passed**. Verified all CV/formal NPZ SHA256 hashes and recomputed metrics; "
        f"independently refitted all 351 inner-train scalers. Preserved **{len(preserve)}** historical files byte-for-byte. "
        'Dispatcher boundary/reservation tests: **4 passed**. '
        'No temporary `.pt`/`.tmp` files remain in the new experiment trees. '
        'GPU admission/ranking and resumed worker exit codes (all 0) were audited. '
        'The user-stopped historical attempt is recorded separately, without inventing a successful exit.', '',
        f"Historical C0 CV BA: {old_a0_mean:.8f}%; current A0: {decision['a0_cv_ba_pct']:.8f}%. "
        f"Bitwise-identical retained logits/features: {identical_a0}/27 cells; "
        f"all scaler medians/IQRs identical: {all(r['scaler_identical'] for r in a0_parity)}. "
        'Per-cell parity and initial history agreement are recorded in `report.json`; '
        'selection consistently uses this round\'s newly computed A0 score.', '',
        *[f'- {c}' for c in report['caveats']], '',
        'All candidate parameters, exact scores, identities, sources, hashes, timings, uncertainty, '
        'per-seed and per-subject results are retained in the adjacent CSV/JSON files. No commit or push was performed.']
    run.require_report_output(destination/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(destination/'report.md'),outer_test_summary=summaries),indent=2),flush=True)


if __name__=='__main__':
    main()
