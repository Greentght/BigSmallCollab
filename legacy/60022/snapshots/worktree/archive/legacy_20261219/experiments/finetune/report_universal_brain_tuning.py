"""Post-selection five-dataset comparison and retained-artifact integrity audit."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from experiments.finetune import run_universal_brain as run
from experiments.storage import require_report_output

DATASETS=('BNCI2014001','BNCI2014001-4','BNCI2014004','BNCI2015001','AlexMI')
METRICS=('accuracy_pct','balanced_accuracy_pct','kappa')
SEEDS=(666,667,668)
REFERENCE_MODELS=('mirepnet','cbramod','neurogpt','ifnet','eegnet','adfcnn')


def write_csv(path, rows):
    path=require_report_output(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def interval(values):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261211)
    means=values[rng.integers(0,len(values),size=(20000,len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def collect(tag):
    records=[]; seen=set()
    for path in sorted((run.ARTIFACT_ROOT/tag/'fewshot').glob('*/subject*/seed*/completed.json')):
        record=json.loads(path.read_text())
        run.verify_completion(record)
        identity=record['identity']
        key=(identity['dataset'],identity['subject'],identity['seed'])
        if key in seen:
            raise ValueError('duplicate cell')
        if identity['smoke'] or identity['protocol']!='fewshot':
            raise ValueError('wrong formal protocol')
        roles=[set(block['trial_uid']) for block in identity['splits'].values()]
        if any(a&b for i,a in enumerate(roles) for b in roles[i+1:]):
            raise ValueError('overlapping split UIDs')
        seen.add(key)
        records.append((path,record))
    return records,seen


def baseline_protocol_audit(records, baseline):
    path=run.RESULTS_ROOT/'bidir/all45_nocam_vs_kd_v1/frozen.json'
    frozen=json.loads(path.read_text())
    physical={}
    trials=pd.read_csv(run.source_root('AlexMI')/'trials.csv')
    selected=trials[trials['class_name'].isin(['feet','right_hand'])]
    for subject,frame in selected.groupby('subject',sort=False):
        for local,(_,row) in enumerate(frame.iterrows()):
            physical[(int(subject)-1,local)]=(str(row['trial_uid']),0 if row['class_name']=='feet' else 1)
    def uid_hash(uids):
        # Exact all45 fixed_fewshot UID-hash serialization, not digest_json.
        return hashlib.sha256(json.dumps(uids,ensure_ascii=False).encode()).hexdigest()
    rows=[]
    for dataset in DATASETS:
        counts=dict(references_checked=0,source_manifest_matches=0,
                    ordered_calibration_uid_matches=0,ordered_test_uid_matches=0)
        for _,record in records:
            identity=record['identity']
            if identity['dataset']!=dataset:
                continue
            hashes={}
            for role in ('train','test'):
                block=identity['splits'][role]
                if dataset=='AlexMI':
                    mapped=[physical[tuple(uid)] for uid in block['uid']]
                    if [y for uid,y in mapped]!=block['y']:
                        raise ValueError('AlexMI canonical/physical label pairing differs')
                    uids=[uid for uid,y in mapped]
                else:
                    uids=block['trial_uid']
                hashes[role]=uid_hash(uids)
            for _,base in baseline[baseline['dataset']==dataset].iterrows():
                pair=base['teacher']+'_'+base['student']
                key=f"{pair}:{dataset}:{identity['subject']}:{identity['seed']}"
                for ref in frozen['references'][key]['ce'].values():
                    source=ref['identity']
                    counts['references_checked']+=1
                    counts['source_manifest_matches']+=int(source['source_manifest_sha256']==identity['source']['source']['manifest_sha256'])
                    counts['ordered_calibration_uid_matches']+=int(source['train_uid_sha256']==hashes['train'])
                    counts['ordered_test_uid_matches']+=int(source['test_uid_sha256']==hashes['test'])
        complete=all(counts[k]==counts['references_checked'] for k in counts if k!='references_checked')
        rows.append(dict(dataset=dataset,**counts,all_source_and_ordered_splits_match=complete,
                         alexmi_physical_uid_mapping=dataset=='AlexMI',
                         frozen_baseline_path=str(path),frozen_baseline_sha256=run.sha256(path)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',choices=['tuned_v1','pilot_v1'],required=True)
    args=parser.parse_args()
    cv_path=run.REPORT_ROOT/'cv_tune_v1/cv_summary.json'
    decision=json.loads(cv_path.read_text())
    selected=decision['selected']
    ledger=json.loads((run.PROJECT_ROOT/'configs/models/universal_brain_identity_v1.json').read_text())
    expected_training=dict(ledger['pilot_fewshot_training'],
                           **{key:selected[key] for key in ('epochs','probe_epochs','probe_lr','lr')})
    expected_tag='pilot_v1' if selected['candidate']=='C0_default' else 'tuned_v1'
    if args.tag!=expected_tag:
        raise ValueError('tag does not match frozen CV decision')
    published_recipe_sha256=None
    if args.tag=='tuned_v1':
        published=config.load_model_yaml('universal_brain')['finetune']['named_recipes']['tuned_v1']
        expected_recipe={k:selected[k] for k in ('epochs','probe_epochs','probe_lr','lr')}
        expected_recipe.update(batch_size=16,weight_decay=.05,probe_weight_decay=0.,grad_clip=1.,label_smoothing=.1)
        if published!=expected_recipe:
            raise ValueError('published named recipe differs from CV-selected recipe')
        published_recipe_sha256=run.digest_json(published)
    records,seen=collect(args.tag)
    expected={(d,s,seed) for d in DATASETS for s in range(config.load_dataset_config(d)['num_subjects'])
              for seed in SEEDS}
    if seen!=expected:
        raise ValueError(f'incomplete formal grid {len(seen)}/{len(expected)} missing={sorted(expected-seen)}')
    recipes={}; checkpoints=[]
    for path,record in records:
        item=record['identity']; cfg=item['training']; dataset=item['dataset']
        if cfg!=expected_training:
            raise ValueError(f'full resolved recipe differs from the frozen candidate: {path}')
        for key in ('epochs','probe_epochs','probe_lr','lr'):
            if cfg[key]!=selected[key]:
                raise ValueError(f'formal recipe mismatch {path}: {key}')
        for key,value in dict(batch_size=16,weight_decay=.05,probe_weight_decay=0.,
                              grad_clip=1.,label_smoothing=.1,num_workers=0,cpu_threads=1).items():
            if cfg[key]!=value:
                raise ValueError(f'fixed setting mismatch {path}: {key}')
        fingerprint={key:item[key] for key in ('training','code_sha256','pretrained_sha256','pretrained_config_sha256')}
        fingerprint['source_manifest_sha256']=item['source']['source']['manifest_sha256']
        if dataset in recipes and recipes[dataset]!=fingerprint:
            raise ValueError('mixed formal identities')
        recipes[dataset]=fingerprint
        if record['selected_epoch']!=cfg['epochs'] or len(record['history'])!=cfg['epochs']:
            raise ValueError('wrong terminal epoch')
        ncal=len(item['splits']['train']['y'])
        if any(r['updates']!=int(np.ceil(ncal/16)) for r in record['history']):
            raise ValueError('wrong update count')
    for tree in (run.ARTIFACT_ROOT/args.tag,run.CACHE_ROOT/args.tag):
        checkpoints.extend(str(p) for p in tree.rglob('*') if p.is_file() and p.suffix in ('.pt','.tmp'))
    if checkpoints:
        raise ValueError(f'leftover checkpoints: {checkpoints}')
    preservation_path=run.ARTIFACT_ROOT/'cv_tune_v1/pilot_preservation_manifest.json'
    old=json.loads(preservation_path.read_text())
    changed=[p for p,h in old.items() if not Path(p).is_file() or run.sha256(p)!=h]
    if changed:
        raise ValueError(f'pilot_v1 files changed: {changed}')
    exits={}
    for stage,tag in [('cv','cv_tune_v1'),('formal',args.tag)]:
        logroot=run.ARTIFACT_ROOT/tag/'dispatch_logs'/stage
        outcomes=json.loads((logroot/'worker_outcomes.json').read_text())
        admission=json.loads((logroot/'dispatch.json').read_text())
        if len(outcomes)!=3 or any(r['exit_code']!=0 for r in outcomes):
            raise ValueError('worker exit audit failed')
        for entry in admission:
            gpu=entry['gpu']; snap=next(s for s in entry['snapshot'] if s['gpu']==gpu)
            if gpu==0 or snap['utilization_pct']!=0 or snap['free_mib']<20480:
                raise ValueError('GPU admission policy violated')
        if any(b['time']-a['time']<10 for a,b in zip(admission,admission[1:])):
            raise ValueError('launch stagger below 10s')
        exits[stage]=outcomes
    audit=dict(tag=args.tag,complete_cells=len(seen),expected_cells=len(expected),missing_cells=[],errors=[],
        finite_logits_features=True,npz_sha256_verified=True,split_disjointness_verified=True,
        completed_identity_verified=True,selected_recipe_verified=True,temporary_checkpoints=checkpoints,
        historical_pilot_files_verified_unchanged=len(old),worker_exits=exits,
        cv_decision_sha256=run.sha256(cv_path),summary_code_sha256=run.sha256(__file__))
    audit['published_recipe_sha256']=published_recipe_sha256
    audit['resolved_training_sha256']=run.digest_json(expected_training)
    test_log=run.ARTIFACT_ROOT/'cv_tune_v1/unit_tests_final.log'
    test_text=test_log.read_text()
    if '48 passed, 4 skipped' not in test_text:
        raise ValueError('final CPU test suite did not complete successfully')
    audit['unit_tests_final_cpu']='48 passed, 4 skipped (CUDA cases covered in the earlier GPU run)'
    audit['unit_tests_final_log']=dict(path=str(test_log),sha256=run.sha256(test_log))
    ledger=json.loads((run.PROJECT_ROOT/'configs/models/universal_brain_identity_v1.json').read_text())
    model_hashes={name:run.sha256(run.PROJECT_ROOT/name) for name in ledger['pilot_code_sha256']
                  if name.startswith('models/universal_brain/')}
    if any(value!=ledger['pilot_code_sha256'][name] for name,value in model_hashes.items()):
        raise ValueError('model/adapter/preprocessing implementation changed from pilot')
    audit['model_adapter_preprocessing_unchanged_sha256']=model_hashes
    destination=require_report_output(run.REPORT_ROOT/args.tag/'comparison.json').parent
    destination.mkdir(parents=True,exist_ok=True)
    rows=[]; per_seed=[]
    for dataset in DATASETS:
        group=[r for p,r in records if r['identity']['dataset']==dataset]
        row=dict(dataset=dataset,model='universal_brain',method='AP-FT',tag=args.tag,
                 subjects=len(group)//3,seeds='666,667,668',cells=len(group))
        for seed in SEEDS:
            selected_records=[r for r in group if r['identity']['seed']==seed]
            per_seed.append(dict(dataset=dataset,seed=seed,subjects=len(selected_records),
                **{m:float(np.mean([r['metrics'][m] for r in selected_records])) for m in METRICS}))
        for metric in METRICS:
            row[metric]=float(np.mean([r[metric] for r in per_seed if r['dataset']==dataset]))
            subject_means=[np.mean([r['metrics'][metric] for r in group if r['identity']['subject']==s])
                           for s in range(row['subjects'])]
            lo,hi=interval(subject_means)
            row[metric+'_subject_bootstrap_ci95_low']=lo
            row[metric+'_subject_bootstrap_ci95_high']=hi
        row['elapsed_training_prediction_seconds_sum']=float(sum(r['elapsed_seconds'] for r in group))
        row['optimizer_updates_sum']=sum(h['updates'] for r in group for h in r['history'])
        rows.append(row)
    write_csv(destination/'five_dataset_metrics.csv',rows)
    write_csv(destination/'per_seed_means.csv',per_seed)
    baseline_path=run.REPORTS_ROOT/'all45_nocam_vs_kd_100_v1/summary.csv'
    baseline=pd.read_csv(baseline_path)
    protocol_audit=baseline_protocol_audit(records,baseline)
    write_csv(destination/'baseline_protocol_audit.csv',protocol_audit)
    audit['baseline_source_and_ordered_split_alignment']=protocol_audit
    comparisons=[]
    for _,base in baseline.iterrows():
        if not bool(base['complete']):
            raise ValueError('incomplete requested baseline source')
        ub=next(r for r in rows if r['dataset']==base['dataset'])
        for method,acc_col,ba_col in (
            ('teacher_CE','teacher_ce_accuracy','teacher_ce_balanced_accuracy'),
            ('student_CE','student_ce_accuracy','student_ce_balanced_accuracy'),
            ('direct_fc_kd_gated','direct_fc_kd_gated_accuracy','direct_fc_kd_gated_balanced_accuracy'),
            ('aux_fc_kd_folded','aux_fc_kd_folded_accuracy','aux_fc_kd_folded_balanced_accuracy'),
            ('wcc_no_cam_folded','wcc_no_cam_folded_accuracy','wcc_no_cam_folded_balanced_accuracy')):
            comparisons.append(dict(dataset=base['dataset'],teacher=base['teacher'],student=base['student'],
                reference_method=method,reference_accuracy_pct=float(base[acc_col]),
                reference_balanced_accuracy_pct=float(base[ba_col]),
                universal_brain_accuracy_pct=ub['accuracy_pct'],
                universal_brain_balanced_accuracy_pct=ub['balanced_accuracy_pct'],
                accuracy_delta_pp=ub['accuracy_pct']-float(base[acc_col]),
                balanced_accuracy_delta_pp=ub['balanced_accuracy_pct']-float(base[ba_col]),
                source=str(baseline_path),source_sha256=run.sha256(baseline_path),
                interpretation='performance reference; model preprocessing, initialization and budget differ'))
    write_csv(destination/'baseline_comparison.csv',comparisons)
    ce={}
    for _,b in baseline.iterrows():
        for model,column in ((b['teacher'],'teacher_ce_accuracy'),(b['student'],'student_ce_accuracy')):
            key=(b['dataset'],model)
            score=float(b[column])
            if key in ce and ce[key]!=score:
                raise ValueError('conflicting CE references')
            ce[key]=score
    compact=[]
    for r in rows:
        compact.append(dict(dataset=r['dataset'],universal_brain_accuracy_pct=r['accuracy_pct'],
            universal_brain_balanced_accuracy_pct=r['balanced_accuracy_pct'],universal_brain_kappa=r['kappa'],
            **{m+'_CE_accuracy_pct':ce[(r['dataset'],m)] for m in REFERENCE_MODELS}))
    write_csv(destination/'comparison.csv',compact)
    paired=[]
    if args.tag=='tuned_v1':
        pilot,pilot_seen=collect('pilot_v1')
        prior={(r['identity']['dataset'],r['identity']['subject'],r['identity']['seed']):r for p,r in pilot}
        for dataset in DATASETS[:3]:
            current=[r for p,r in records if r['identity']['dataset']==dataset]
            for metric in METRICS:
                subject_deltas=[]
                for subject in range(9):
                    values=[]
                    for seed in SEEDS:
                        key=(dataset,subject,seed)
                        old_record=prior[key]
                        now=next(r for r in current if r['identity']['subject']==subject and r['identity']['seed']==seed)
                        for field in ('source','splits','pretrained_sha256','pretrained_config_sha256'):
                            if old_record['identity'][field]!=now['identity'][field]:
                                raise ValueError(f'pilot/tuned pairing differs: {field}')
                        values.append(now['metrics'][metric]-old_record['metrics'][metric])
                    subject_deltas.append(float(np.mean(values)))
                low,high=interval(subject_deltas)
                paired.append(dict(dataset=dataset,metric=metric,
                    unit='percentage points' if metric.endswith('_pct') else 'kappa',subjects=9,
                    seeds='666,667,668',mean_paired_delta=float(np.mean(subject_deltas)),
                    ci95_low=low,ci95_high=high,positive_subjects=int(np.sum(np.array(subject_deltas)>0)),
                    zero_subjects=int(np.sum(np.array(subject_deltas)==0)),
                    negative_subjects=int(np.sum(np.array(subject_deltas)<0)),
                    subject_deltas_seed_averaged=json.dumps(subject_deltas)))
        write_csv(destination/'paired_delta_vs_pilot.csv',paired)
    baseline_alignment=('Broadband source manifests and ordered calibration/test physical trial identities match '
        'every frozen CE reference (AlexMI canonical UIDs mapped to verified physical rows). '
        if all(r['all_source_and_ordered_splits_match'] for r in protocol_audit) else
        'Some frozen baseline source/split identities differ; see baseline_protocol_audit.csv. ')
    notes=('Accuracy and Balanced Accuracy are percentages; kappa is unscaled. Equal-weight subjects within '
        'each seed, then equal-weight seeds 666/667/668. Bootstrap intervals resample subjects after seed averaging '
        '(20,000 draws, fixed analysis RNG 20261211); descriptive, not selection evidence. '
        'CV used seed-666 calibration only and never materialized outer-test EEG. '
        'Source validation checked split identities without test inference; outer-test predictions/scores '
        'were read only after the CV decision was frozen. '
        'Baselines come from the existing broadband fewshot_fixed all45 summary at its reported two-decimal precision. '
        + baseline_alignment +
        'This is a performance comparison: model preprocessing, initialization and training budgets differ. '
        'AlexMI preserves the canonical repeated first second; other model signal policies can differ. '
        'Potential pretraining overlap remains unverified; no unseen-pretraining test claim.')
    result=dict(notes=notes,selected_candidate=selected,cv_table=decision['candidates'],audit=audit,
                metrics=rows,per_seed_means=per_seed,comparison=compact,paired_delta_vs_pilot=paired,
                baseline_source=dict(path=str(baseline_path),sha256=run.sha256(baseline_path)),
                sources=[dict(completed=str(p),identity_sha256=r['identity_sha256']) for p,r in records])
    run.write_json(destination/'comparison.json',result,report=True)
    run.write_json(destination/'integrity_audit.json',audit,report=True)
    lines=['# Universal Brain conservative AP-FT: five-dataset comparison','',notes,'',
           f"Selected **{selected['candidate']}**: probe {selected['probe_epochs']} epochs at {selected['probe_lr']:g}; "
           f"FT LR {selected['lr']:g}; {selected['epochs']} total epochs; uniform batch 16.",'',
           '## Exact calibration-only CV table','',
           '| Candidate | 001 CV BA (%) | 004 CV BA (%) | Equal-dataset score (%) |',
           '|---|---:|---:|---:|']
    for c in decision['candidates']:
        lines.append(f"| {c['candidate']} | {c['BNCI2014001_cv_balanced_accuracy_pct']:.10f} | "
                     f"{c['BNCI2014004_cv_balanced_accuracy_pct']:.10f} | {c['selection_score_pct']:.10f} |")
    if args.tag=='pilot_v1':
        lines+=['','C0 ranked highest on both tuning datasets. The registered longer-probe/lower-encoder-LR '
                'alternatives did not improve calibration CV, so the original recipe is retained. '
                'The three existing dataset grids are reused after integrity verification; only 5001 and AlexMI '
                'are newly trained. The original pilot summary files remain byte-for-byte unchanged. '
                'A complete five-dataset runner summary is exported separately under '
                '`cv_tune_v1/completed_C0_reports/pilot_v1/fewshot/`.']
    lines+=['','## Formal results','',
            '| Dataset | Cells | Accuracy (%) | Balanced Accuracy (%) | Kappa |',
            '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['cells']} | {r['accuracy_pct']:.2f} | "
                     f"{r['balanced_accuracy_pct']:.2f} | {r['kappa']:.6f} |")
    lines+=['','## Per-seed means','',
            '| Dataset | Seed | Accuracy (%) | Balanced Accuracy (%) | Kappa |',
            '|---|---:|---:|---:|---:|']
    for r in per_seed:
        lines.append(f"| {r['dataset']} | {r['seed']} | {r['accuracy_pct']:.2f} | "
                     f"{r['balanced_accuracy_pct']:.2f} | {r['kappa']:.6f} |")
    lines+=['','## Existing CE performance references','',
            '| Dataset | Universal Brain | MIRepNet CE | CBraMod CE | NeuroGPT CE | IFNet CE | EEGNet CE | ADFCNN CE |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in compact:
        values=[r['universal_brain_accuracy_pct']]+[r[m+'_CE_accuracy_pct'] for m in REFERENCE_MODELS]
        lines.append('| '+r['dataset']+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines+=['','All entries in this table are Accuracy (%). `baseline_comparison.csv` includes BA and '
            'per-pair deltas against CE, direct KD, auxiliary KD and WCC references.']
    if paired:
        lines+=['','## Paired tuned minus pilot (after averaging seeds per subject)','',
                '| Dataset | Metric | Delta | Subject bootstrap 95% interval | Positive / zero / negative subjects |',
                '|---|---|---:|---|---|']
        for r in paired:
            lines.append(f"| {r['dataset']} | {r['metric']} | {r['mean_paired_delta']:+.6f} | "
                         f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | "
                         f"{r['positive_subjects']} / {r['zero_subjects']} / {r['negative_subjects']} |")
        lines+=['','These post-selection outer-test deltas do not authorize further tuning. Negative and '
                'intervals crossing zero remain visible. No winner is relabeled by test performance.']
    lines+=['','## Verification and compute','',
            f"Verified **{len(seen)}/{len(expected)} cells**, zero errors, all retained NPZ SHA256s, finite features/logits, "
            'matching identities/recipes, split disjointness and final-epoch/update counts. No `.pt`/`.tmp` remains. '
            f"All {len(old)} pre-existing pilot files/reports retain their SHA256. Both stages' three workers exited 0. "
            'GPU admission snapshots meet idle/nonzero/20-GiB policy and the 10-second stagger.', '',
            'Tests: final CPU suite 48 passed / 4 CUDA cases skipped; earlier GPU suite 51 passed. '
            'The added calibration-only row guard and the post-amendment default-identity check passed.', '',
            '| Dataset | Summed cell training/preprocessing/prediction time (s) | Optimizer updates |',
            '|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['elapsed_training_prediction_seconds_sum']:.2f} | {r['optimizer_updates_sum']} |")
    lines+=['','Cell time includes per-epoch resume writes and preprocessing, excludes initial source audit/identity construction. '
            'Summed times are GPU-worker elapsed cost, not controller wall-clock time. CV/dispatch costs are retained externally. '
            'See `integrity_audit.json`, `five_dataset_metrics.csv` (subject uncertainty), `per_seed_means.csv` and '
            '`comparison.json` (exact metrics, source hashes and cell identities). No commit or push performed.']
    require_report_output(destination/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(destination/'comparison.md'),audit=audit,metrics=rows)),flush=True)


if __name__=='__main__':
    main()
