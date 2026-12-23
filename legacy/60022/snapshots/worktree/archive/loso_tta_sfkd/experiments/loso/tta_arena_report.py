"""Prediction-verified, seed/polarity-averaged subject inference for the arena."""
from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats


def paired_contrast(values, reference):
    subjects = sorted(set(values)&set(reference))
    d = np.array([values[u]-reference[u] for u in subjects], dtype=float)
    n = len(d)
    if n < 2:
        return dict(n_subjects=n,mean_difference_pp=None,ci95_low=None,ci95_high=None,
                    paired_t_p=None,wins=None,ties=None,losses=None)
    sd = float(d.std(ddof=1))
    mean = float(d.mean())
    half = float(stats.t.ppf(.975,n-1)*sd/np.sqrt(n))
    p = float(stats.ttest_1samp(d,0).pvalue) if sd > 1e-12 else (1. if abs(mean)<1e-12 else 0.)
    return dict(n_subjects=n,mean_difference_pp=mean,ci95_low=mean-half,ci95_high=mean+half,
        paired_t_p=p,wins=int(np.sum(d>1e-10)),ties=int(np.sum(np.abs(d)<=1e-10)),losses=int(np.sum(d< -1e-10)))


def holm(pvalues):
    ordered = sorted((p,k) for k,p in pvalues.items() if p is not None)
    result,maxp = {},0.
    for rank,(p,k) in enumerate(ordered):
        maxp = max(maxp,min(1.,p*(len(ordered)-rank)))
        result[k] = maxp
    return result


def aggregate_subjects(rows, regime):
    """Require all three seeds and both stress polarities before aggregation."""
    expected_polarities = {'none'} if regime=='balanced' else {'class0_heavy','class1_heavy'}
    grouped = defaultdict(dict)
    for r in rows:
        key = (r['seed'],r['polarity'])
        if key in grouped[r['subject']]:
            raise ValueError('duplicate fold result')
        grouped[r['subject']][key] = r
    expected = {(s,p) for s in (666,667,668) for p in expected_polarities}
    by_metric = defaultdict(dict)
    for u,folds in grouped.items():
        if set(folds) != expected:
            continue
        for metric in ('accuracy','balanced_accuracy','class0_recall','class1_recall',
                       'predicted_class0_rate','predicted_class1_rate'):
            # equal polarity within seed -> equal seed mean, then subject inference
            by_metric[metric][u] = float(np.mean([np.mean([folds[s,p][metric] for p in expected_polarities])
                                                  for s in (666,667,668)]))
    return dict(by_metric)


def export_reports(root,report):
    from experiments.loso.run_tta_vs_sfkd_arena import (DATASETS,STUDENTS,TEACHERS,A_METHODS,B_METHODS,
        C_METHODS,score,sha_file,load_npz,write_json,output)
    root,report = Path(root),Path(report)
    records,verification,unavailable = [],[],[]
    bn_counts = defaultdict(set)
    folder_count = defaultdict(int)
    for group in ('teachers','students'):
        for path in sorted((root/group).glob('*/*/subject_*/seed_*/result.json')):
            result = json.loads(path.read_text())
            arrays_path = path.with_name('predictions.npz')
            if sha_file(arrays_path) != result['prediction_sha256']:
                raise ValueError(f'prediction checksum mismatch: {path}')
            arrays = load_npz(arrays_path)
            for row in result['records']:
                key = row['regime']+'__'+row['polarity']
                prefix = key+('__eval__' if row['group']=='B' else '__A__' if row['group']=='A'
                              else '__C__'+row['teacher']+'__')
                actual = score(arrays[key+'__y_eval'],arrays[prefix+row['method']])
                if any(abs(actual[k]-row[k])>1e-9 for k in actual):
                    raise ValueError(f'metric/prediction mismatch: {path}: {row}')
            records.extend(result['records'])
            folder_count[group] += 1
            unavailable.extend([dict(job=result['identity']['job'],**r) for r in result.get('unavailable',[])])
            if 'verification' in result:
                verification.append(dict(job=result['identity']['job'],**result['verification']))
                bn_counts[result['identity']['job'][1]].add(result['bn_count'])
    grouped = defaultdict(list)
    for r in records:
        key = tuple(r[k] for k in ('group','dataset','student','teacher','regime','method'))
        grouped[key].append(r)
    metric_maps = {key:aggregate_subjects(rows,key[4]) for key,rows in grouped.items()}
    accuracy = {k:m.get('accuracy',{}) for k,m in metric_maps.items()}
    # Expected keys ensure missing methods stay explicitly blank in all exports.
    expected = []
    for ds in DATASETS:
        for regime in ('balanced','imbalanced_75_25'):
            for teacher in TEACHERS:
                expected.extend(('B',ds,'',teacher,regime,m) for m in B_METHODS)
            for student in STUDENTS:
                expected.extend(('A',ds,student,'',regime,m) for m in A_METHODS)
                for teacher in TEACHERS:
                    expected.extend(('C',ds,student,teacher,regime,m) for m in C_METHODS)
    best = {}
    for ds in DATASETS:
        for sm in STUDENTS:
            for rg in ('balanced','imbalanced_75_25'):
                eligible = [(float(np.mean(list(accuracy.get(('A',ds,sm,'',rg,m),{}).values()))),m)
                            for m in A_METHODS if len(accuracy.get(('A',ds,sm,'',rg,m),{}))==9]
                if eligible:
                    best[ds,sm,rg] = sorted(eligible,key=lambda item:(-item[0],item[1]))[0][1]
    summaries = defaultdict(list)
    per_subject = []
    for key in expected:
        group,ds,student,teacher,regime,method = key
        values = accuracy.get(key,{})
        complete = set(values)==set(range(9))
        row = dict(dataset=ds,student=student,teacher=teacher,regime=regime,method=method,
            metric='Accuracy (%)',complete=complete,n_subjects=len(values),n_seeds=3,
            n_polarities=1 if regime=='balanced' else 2,
            accuracy_mean=None,accuracy_subject_sd=None,accuracy_ci95_low=None,accuracy_ci95_high=None,
            balanced_accuracy_mean=None)
        if complete:
            arr = np.array([values[u] for u in range(9)])
            half = float(stats.t.ppf(.975,8)*arr.std(ddof=1)/3)
            row.update(accuracy_mean=float(arr.mean()),accuracy_subject_sd=float(arr.std(ddof=1)),
                accuracy_ci95_low=float(arr.mean()-half),accuracy_ci95_high=float(arr.mean()+half),
                balanced_accuracy_mean=float(np.mean(list(metric_maps[key]['balanced_accuracy'].values()))))
        for subject in range(9):
            sr = dict(group=group,dataset=ds,student=student,teacher=teacher,regime=regime,method=method,
                      subject=subject,complete=subject in values)
            sr.update({metric:maps.get(subject) for metric,maps in metric_maps.get(key,{}).items()})
            per_subject.append(sr)
        if group=='B':
            contrasts = [('fm_raw',('B',ds,'',teacher,regime,'fm_raw')),
                         ('fm_logit_center',('B',ds,'',teacher,regime,'fm_logit_center'))]
        else:
            contrasts = [(m,('A',ds,student,'',regime,m)) for m in ('sm_raw','sm_logit_center')]
            if group=='C':
                chosen = best.get((ds,student,regime))
                row['best_pure_tta_method_posthoc'] = chosen
                row['best_pure_tta_contrast_scope'] = 'exploratory_outer_test_selected_oracle; not confirmatory'
                contrasts.extend([('best_pure_tta',('A',ds,student,'',regime,chosen)),
                    ('sfkd_scratch_revkl',('C',ds,student,teacher,regime,'sfkd_scratch_revkl'))])
        for name,ref in contrasts:
            ref_values = accuracy.get(ref,{})
            # Partial results never become final 9-subject p-values.
            contrast = paired_contrast(values,ref_values) if complete and len(ref_values)==9 else paired_contrast({}, {})
            row.update({f'vs_{name}_{k}':v for k,v in contrast.items()})
        summaries[group].append(row)
    # Holm across methods within dataset/student/teacher/regime and reference.
    for group,rows in summaries.items():
        families = defaultdict(dict)
        for i,row in enumerate(rows):
            for field,pvalue in row.items():
                if field.endswith('_paired_t_p'):
                    families[(row['dataset'],row['student'],row['teacher'],row['regime'],field)][i] = pvalue
        for family,pvalues in families.items():
            for i,pvalue in holm(pvalues).items():
                rows[i][family[-1]+'_holm'] = pvalue
    leaderboard = []
    for ds in DATASETS:
        for sm in STUDENTS:
            for rg in ('balanced','imbalanced_75_25'):
                eligible = [dict(group=g,**r) for g in ('A','C') for r in summaries[g]
                            if r['dataset']==ds and r['student']==sm and r['regime']==rg and r['complete']]
                eligible.sort(key=lambda r:(-r['accuracy_mean'],r['method'],r['teacher']))
                for rank,row in enumerate(eligible,1):
                    leaderboard.append(dict(dataset=ds,student=sm,regime=rg,rank=rank,group=row['group'],
                        teacher=row['teacher'],method=row['method'],accuracy_mean=row['accuracy_mean'],
                        balanced_accuracy_mean=row['balanced_accuracy_mean'],
                        ranking_scope='descriptive_outer_test; no tuning or causal winner claim'))
    def write_csv(name,rows):
        path = output(report/name,True)
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ['status']
        with path.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    for group,name in (('B','teacher_calibration_summary.csv'),('A','small_model_tta_summary.csv'),('C','big_small_collab_summary.csv')):
        write_csv(name,summaries[group])
    write_csv('head_to_head_leaderboard.csv',leaderboard)
    write_csv('per_subject.csv',per_subject)
    write_csv('fold_metrics.csv',records)
    full_reference = []
    for ds in DATASETS:
        for sm in STUDENTS:
            found = [r for r in verification if r['job'][0]==ds and r['job'][1]==sm and r.get('status')=='checked']
            full_reference.append(dict(dataset=ds,student=sm,n_folds=len(found),
                all_config_match=all(not r['config_diff'] for r in found) if found else None,
                all_initial_match=all(r['initial_weights_identical'] for r in found) if found else None,
                all_predictions_identical=all(r['predictions_identical'] for r in found) if found else None,
                all_dropout_rng_identical=all(r['dropout_rng_identical'] for r in found) if found else None,
                all_shuffle_identical=all(r['shuffle_identical'] for r in found) if found else None,
                full_target_accuracy=float(np.mean([r['full_target_accuracy'] for r in found])) if len(found)==27 else None,
                reference_full_target_accuracy=float(np.mean([r['reference_full_target_accuracy'] for r in found])) if len(found)==27 else None,
                max_abs_logit_diff=max((r['full_target_logit_max_abs_diff'] for r in found),default=None)))
    summary = dict(experiment='tta_vs_sfkd_arena_v1',complete=all(r['complete'] for rows in summaries.values() for r in rows),
        completed_fits=dict(folder_count),expected_teacher_fits=162,expected_student_folds=162,
        completed_method_summaries={g:sum(r['complete'] for r in rows) for g,rows in summaries.items()},
        expected_method_summaries={g:len(rows) for g,rows in summaries.items()},
        metric='Accuracy (%)',aggregation='equal polarity mean within seed, equal seeds 666/667/668 within subject; equal 9 subjects',
        inference='two-sided subject-paired t; 95% t CI on 9 seed-averaged subject differences; Holm within comparison family',
        selection='best pure TTA and leaderboard selected on outer test are exploratory descriptive only; sm_raw/sm_logit_center are fixed primary controls',
        bn_counts={k:sorted(v) for k,v in bn_counts.items()},ce_reference_summary=full_reference,
        ce_verification=verification,unavailable=unavailable,
        limits=['subsampling changes adapt sample count as well as class prior',
                'TENT is inductive frozen-BN variant; SHOT is IM-only, not full pseudo-label SHOT',
                'ADFCNN native LogSoftmax vs feature-centering affine gauge recorded',
                'source-stat reference for feature centering can be embedded in cloud-shipped readout bias; no source EEG at edge'])
    write_json(report/'summary.json',summary,report=True)
    print(json.dumps({k:v for k,v in summary.items() if k in ('complete','completed_fits','completed_method_summaries','expected_method_summaries','bn_counts','ce_reference_summary')},indent=2),flush=True)
    for ds in DATASETS:
        for sm in STUDENTS:
            for rg in ('balanced','imbalanced_75_25'):
                top = [r for r in leaderboard if r['dataset']==ds and r['student']==sm and r['regime']==rg][:3]
                if top:
                    entries = ["{}({})={:.2f}".format(r['method'],r['teacher'] or 'pure',r['accuracy_mean']) for r in top]
                    print(f'{ds}/{sm}/{rg}: '+', '.join(entries),flush=True)
    return summary
