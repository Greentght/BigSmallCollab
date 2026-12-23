#!/usr/bin/env python3
"""Independent fold-level audit and paired LOSO report for WCC-P versus CE."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

sys.path.insert(0, '/home/lixinli/BigSmallCollab')
from experiments.storage import require_report_output

TEACHERS = ('mirepnet','cbramod','neurogpt')
STUDENTS = ('ifnet','eegnet','adfcnn')
SUBJECTS = tuple(range(9))
SEEDS = (666,667,668)
IDENTITY_KEYS = ('student_init_sha256','student_rng_initial_sha256','orders_sha256',
                 'source_manifest_sha256','train_uid_sha256','test_uid_sha256')


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'Empty output: {path}')
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(logits,y):
    if logits.shape != (144,2) or not np.isfinite(logits).all():
        raise ValueError(f'Invalid logits {logits.shape}')
    pred=logits.argmax(axis=1)
    return dict(acc=100*float(np.mean(pred==y)),
                ba=100*float(np.mean([np.mean(pred[y==k]==k) for k in (0,1)])))


def uid_hash(uids):
    return hashlib.sha256(json.dumps(list(map(str,uids)),ensure_ascii=False).encode()).hexdigest()


def source_uid_partitions():
    """Rebuild exact selected-session UID order from small source metadata."""
    root=Path('/data1/llx/BNCI2014001/wide_fre_band')
    with (root/'trials.csv').open(encoding='utf-8',newline='') as f:
        trials=list(csv.DictReader(f))
    with (root/'legacy_row_mapping.csv').open(encoding='utf-8',newline='') as f:
        mappings=list(csv.DictReader(f))
    fields=set(mappings[0])
    index='source_row' if 'source_row' in fields else 'rebuilt_row'
    legacy={int(r[index]):int(r['legacy_raw_row']) for r in mappings}
    selected=[]
    for i,row in enumerate(trials):
        if row['session']=='0train' and row['class_name'] in ('left_hand','right_hand'):
            selected.append((legacy[i],row))
    selected.sort(key=lambda x:x[0])
    groups={s:[] for s in SUBJECTS}
    for _,row in selected:
        raw=int(row['subject'])
        subject=raw if raw==0 else raw-1
        groups[subject].append(str(row['trial_uid']))
    if any(len(v)!=144 for v in groups.values()):
        raise ValueError('Source metadata does not contain 144 left/right trials per subject')
    return groups


def read_fold(path, kind):
    meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if meta.get('status')!='PASS' or meta.get('kind')!=kind:
        raise ValueError(f'Incomplete or wrong kind: {path}')
    with np.load(path,allow_pickle=False) as z:
        uid,y=z['uids'].copy(),z['y'].copy()
        if uid.shape!=(144,) or y.shape!=(144,) or len(set(map(str,uid)))!=144:
            raise ValueError(f'Invalid trial IDs: {path}')
        if set(map(int,y))!={0,1}:
            raise ValueError(f'Invalid labels: {path}')
        names=('logits',) if kind=='ce' else ('logits','aux_logits','folded_logits','teacher_logits')
        logits={name:np.asarray(z[name],dtype=np.float64) for name in names}
    scores={name:metrics(value,y) for name,value in logits.items()}
    score_meta={'logits':meta['metrics']}
    if kind=='p':
        score_meta.update(aux_logits=meta['aux_metrics'],folded_logits=meta['folded_metrics'],
                          teacher_logits=meta['teacher_metrics'])
    for name,m in scores.items():
        recorded=score_meta[name]
        if not (abs(m['acc']-recorded['accuracy'])<1e-7 and
                abs(m['ba']-recorded['balanced_accuracy'])<1e-7):
            raise ValueError(f'Metric mismatch {path}: {name}')
    identity=meta['identity']
    for key in IDENTITY_KEYS:
        if not identity.get(key):
            raise ValueError(f'Missing {key}: {path}')
    if uid_hash(uid)!=identity['test_uid_sha256']:
        raise ValueError(f'Test UID hash mismatch: {path}')
    return uid,y,logits,scores,meta


def interval(values):
    x=np.asarray(values,dtype=float)
    if len(x)!=9 or not np.isfinite(x).all():
        raise ValueError('Intervals require nine complete subjects')
    avg=float(x.mean())
    half=float(t.ppf(.975,8)*x.std(ddof=1)/3)
    return avg,avg-half,avg+half


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    args=parser.parse_args()
    seeds=tuple(sorted(set(args.seeds)))
    if not seeds or not set(seeds)<=set(SEEDS):
        raise ValueError(f'Invalid seed set {seeds}')
    out=require_report_output(args.output/'summary.csv').parent
    out.mkdir(parents=True,exist_ok=True)
    source_uids=source_uid_partitions()
    source_test_hash={sub:uid_hash(source_uids[sub]) for sub in SUBJECTS}
    source_train_hash={sub:uid_hash([u for other in SUBJECTS if other!=sub for u in source_uids[other]])
                       for sub in SUBJECTS}
    ce,reference_uids,teacher_cache={},{},{}
    audits,folds=[],[]
    for student,sub,seed in itertools.product(STUDENTS,SUBJECTS,seeds):
        path=args.input/'ce'/student/f's{sub}_seed{seed}.npz'
        ce[student,sub,seed]=read_fold(path,'ce')
        cm=ce[student,sub,seed][-1]
        if (cm['student'],cm['subject'],cm['seed'])!=(student,sub,seed):
            raise ValueError(f'CE identity differs: {path}')
        uid,y,*_=ce[student,sub,seed]
        if sub in reference_uids:
            u0,y0=reference_uids[sub]
            if not np.array_equal(uid,u0) or not np.array_equal(y,y0):
                raise ValueError(f'CE test order mismatch {path}')
        else:
            reference_uids[sub]=(uid.copy(),y.copy())
    for sub in SUBJECTS:
        if not np.array_equal(reference_uids[sub][0],np.asarray(source_uids[sub],dtype=str)):
            raise ValueError(f'Saved test UIDs differ from source metadata for subject {sub}')
        if uid_hash(reference_uids[sub][0])!=source_test_hash[sub]:
            raise ValueError(f'Test UID source hash mismatch for subject {sub}')
    for a,b in itertools.combinations(SUBJECTS,2):
        if set(map(str,reference_uids[a][0])) & set(map(str,reference_uids[b][0])):
            raise ValueError(f'Test UIDs overlap across subjects {a},{b}')
    train_hashes=source_train_hash
    for (student,sub,seed),fold in ce.items():
        if fold[-1]['identity']['train_uid_sha256']!=train_hashes[sub]:
            raise ValueError(f'Cannot reconstruct source-only training UID order: {student}/{sub}/{seed}')
    for teacher,sub,seed in itertools.product(TEACHERS,SUBJECTS,seeds):
        path=args.input/'teachers'/teacher/f's{sub}_seed{seed}.npz'
        meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if (meta.get('status'),meta.get('teacher'),meta.get('subject'),meta.get('seed'))!=('PASS',teacher,sub,seed):
            raise ValueError(f'Teacher identity differs: {path}')
        with np.load(path,allow_pickle=False) as z:
            u,y=z['uids'].copy(),z['y'].copy()
            logits=np.asarray(z['logits'],dtype=np.float64)
        if not np.array_equal(u,reference_uids[sub][0]) or not np.array_equal(y,reference_uids[sub][1]):
            raise ValueError(f'Teacher test IDs differ: {path}')
        if meta['train_uid_sha256']!=train_hashes[sub] or meta['test_uid_sha256']!=uid_hash(u):
            raise ValueError(f'Teacher source split differs: {path}')
        m=metrics(logits,y)
        if abs(m['acc']-meta['metrics']['accuracy'])>=1e-7 or abs(m['ba']-meta['metrics']['balanced_accuracy'])>=1e-7:
            raise ValueError(f'Teacher metric differs: {path}')
        teacher_cache[teacher,sub,seed]=(logits,meta)
    csp_cache={}
    for teacher,student,sub,seed in itertools.product(TEACHERS,STUDENTS,SUBJECTS,seeds):
        path=args.input/'p'/f'{teacher}_{student}'/f's{sub}_seed{seed}.npz'
        uid,y,logits,scores,meta=read_fold(path,'p')
        cu,cy,cl,cs,cm=ce[student,sub,seed]
        if not np.array_equal(uid,cu) or not np.array_equal(y,cy):
            raise ValueError(f'P/CE test order mismatch {path}')
        ci,pi=cm['identity'],meta['identity']
        if (meta['teacher'],meta['student'],meta['subject'],meta['seed'])!=(teacher,student,sub,seed):
            raise ValueError(f'P identity differs: {path}')
        match={k:ci[k]==pi[k] for k in IDENTITY_KEYS}
        match['preprocessing']=ci['preprocessing']==pi['preprocessing']
        match['recipe']=ci['recipe']==pi['recipe']
        if not all(match.values()):
            raise ValueError(f'Unmatched CE/P identity {path}: {match}')
        main=logits['logits']
        if student=='adfcnn':
            main=main-np.logaddexp.reduce(main,axis=1,keepdims=True)
        expected=.5*main+.5*logits['aux_logits']
        if student=='adfcnn':
            expected=expected-np.logaddexp.reduce(expected,axis=1,keepdims=True)
        fusion_error=float(np.abs(expected-logits['folded_logits']).max())
        if fusion_error>2e-5:
            raise ValueError(f'Unexpected fusion formula {path}: {fusion_error}')
        tlog,tm=teacher_cache[teacher,sub,seed]
        diff=float(np.abs(logits['teacher_logits']-tlog).max())
        if diff!=0 or pi['teacher_target_sha256']!=tm['target_sha256'] or \
           pi['teacher_init_sha256']!=tm['teacher_init_sha256'] or \
           pi['teacher_rng_initial_sha256']!=tm['teacher_rng_initial_sha256']:
            raise ValueError(f'Teacher provenance differs: {path}')
        ck=sub,seed
        if ck in csp_cache and csp_cache[ck]!=pi['csp_sha256']:
            raise ValueError(f'CSP differs across pairs: {path}')
        csp_cache[ck]=pi['csp_sha256']
        audits.append(dict(teacher=teacher,student=student,subject=sub,seed=seed,
                           test_uid_match=1,labels_match=1,teacher_cross_max_abs=diff,
                           train_uid_reconstructed=1,teacher_target_match=1,csp_cross_match=1,
                           fusion_max_abs_error=fusion_error,
                           **{k+'_match':int(v) for k,v in match.items()}))
        r=dict(teacher=teacher,student=student,subject=sub,seed=seed)
        for name,m in [('ce',cs['logits']),('main',scores['logits']),
                       ('aux',scores['aux_logits']),('folded',scores['folded_logits']),
                       ('teacher',scores['teacher_logits'])]:
            for metric,val in m.items():
                r[name+'_'+metric]=val
        for metric in ('acc','ba'):
            for a,b in [('folded','ce'),('main','ce'),('folded','main')]:
                r[f'{a}_minus_{b}_{metric}']=r[f'{a}_{metric}']-r[f'{b}_{metric}']
        folds.append(r)
    write_csv(out/'audit.csv',audits)
    write_csv(out/'fold_metrics.csv',folds)
    per_subject=[]
    for teacher,student,sub in itertools.product(TEACHERS,STUDENTS,SUBJECTS):
        selected=[r for r in folds if (r['teacher'],r['student'],r['subject'])==(teacher,student,sub)]
        per_subject.append(dict(teacher=teacher,student=student,subject=sub,
                                **{k:float(np.mean([r[k] for r in selected]))
                                   for k in folds[0] if k not in ('teacher','student','subject','seed')}))
    write_csv(out/'paired_subjects.csv',per_subject)
    per_seed=[]
    for teacher,student,seed in itertools.product(TEACHERS,STUDENTS,seeds):
        selected=[r for r in folds if (r['teacher'],r['student'],r['seed'])==(teacher,student,seed)]
        per_seed.append(dict(teacher=teacher,student=student,seed=seed,
                             **{k:float(np.mean([r[k] for r in selected]))
                                for k in folds[0] if k not in ('teacher','student','subject','seed')}))
    write_csv(out/'paired_seeds.csv',per_seed)
    summary=[]
    numeric=[k for k in folds[0] if k not in ('teacher','student','subject','seed')]
    for teacher,student in list(itertools.product(TEACHERS,STUDENTS))+[('ALL','ALL')]:
        chosen=[r for r in per_subject if teacher=='ALL' or (r['teacher'],r['student'])==(teacher,student)]
        for metric in numeric:
            values=[np.mean([r[metric] for r in chosen if r['subject']==sub]) for sub in SUBJECTS]
            avg,low,high=interval(values)
            summary.append(dict(teacher=teacher,student=student,metric=metric,mean=avg,
                                ci_low=low,ci_high=high,positive_subjects=sum(v>0 for v in values),
                                subjects=9,seeds=','.join(map(str,seeds))))
    write_csv(out/'summary.csv',summary)
    report(out,summary,seeds)


def report(out,summary,seeds):
    lookup={(r['teacher'],r['student'],r['metric']):r for r in summary}
    with (out/'report.md').open('w',encoding='utf-8') as f:
        f.write('# BNCI2014001 左右手 LOSO WCC-P 与纯 CE\n\n')
        f.write(f'种子 {",".join(map(str,seeds))}，9 名被试，每折 144 测试试次。')
        f.write('主指标 Accuracy，Balanced Accuracy 为辅助核验，单位均为百分比。')
        f.write('主比较为 P 融合减 CE，另外报告 P 主头减 CE、P 融合减主头。')
        f.write('先在人内平均种子，整体再等权平均九对。95% 配对 t 区间以九名被试为单位。')
        f.write('LOSO 训练集相互重叠，区间仅作描述性参考。\n\n')
        f.write('|教师|学生|CE|P主头|P融合|P−CE（95%区间）|主头−CE|融合−主头|\n')
        f.write('|---|---|---:|---:|---:|---|---:|---:|\n')
        for teacher,student in list(itertools.product(TEACHERS,STUDENTS))+[('ALL','ALL')]:
            get=lambda k:lookup[teacher,student,k]
            d=get('folded_minus_ce_acc')
            f.write(f"|{teacher}|{student}|{get('ce_acc')['mean']:.2f}|{get('main_acc')['mean']:.2f}|"
                    f"{get('folded_acc')['mean']:.2f}|{d['mean']:+.2f} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]|"
                    f"{get('main_minus_ce_acc')['mean']:+.2f}|{get('folded_minus_main_acc')['mean']:+.2f}|\n")
        f.write('\n逐折身份、预测和 BA 见 CSV。教师和辅助头成绩一并保留。')
        f.write('身份匹配检查覆盖初始化、初始随机状态、批次顺序、数据源及训练测试 UID 哈希。')
        f.write('测试 UID 与标签跨模型一致，各被试测试 UID 无交集。\n')


if __name__=='__main__':
    main()
