#!/usr/bin/env python3
"""Compare frozen CE native/shared readouts with the existing P readout."""
import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, '/data1/llx/BigSmallcollab/migrations/wcc_temporal_sensitivity_v1')
sys.path.insert(0, '/home/lixinli/BigSmallCollab')
from experiments.storage import require_report_output
import temporal_sensitivity_stats as old

PBASE = Path('/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1')
ARMS = ('P', 'native', 'shared')


def safe_mean(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs[np.isfinite(xs)].mean()) if np.isfinite(xs).any() else np.nan


def ci_fields(values, name):
    a, l, h, n = old.ci(values)
    return {name:a, name+'_low':l, name+'_high':h, name+'_n':n}


def permutation_summary(m):
    score = lambda p: float(m[np.arange(4), p].mean())
    diag = score(old.PERMS[0])
    alt = max(old.PERMS[1:], key=score)
    swaps = []
    for a,b in [(0,1),(1,2),(2,3)]:
        p = list(range(4))
        p[a],p[b] = p[b],p[a]
        swaps.append(diag-score(p))
    return dict(diag=diag, offdiag=float((m.sum()-np.trace(m))/12),
                swap12=swaps[0], swap23=swaps[1], swap34=swaps[2],
                best_mismatch=''.join(str(i+1) for i in alt), best_gap=diag-score(alt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = require_report_output(args.output / 'summary.csv').parent
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.input/'folds').glob('*/*.npz'))
    if len(paths) != 243:
        raise ValueError(f'Expected 243 folds, got {len(paths)}')
    foldrows, audit = [], []
    matrices, profiles = defaultdict(list), defaultdict(list)
    student_cache, teacher_cache, trial_cache = {}, {}, {}
    keys = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            sub, seed = (int(z[k].item()) for k in ('subject','seed'))
            teacher, student = (str(z[k].item()) for k in ('teacher_name','student_name'))
            key = sub,seed,teacher,student
            if key in keys:
                raise ValueError(f'Duplicate {key}')
            keys.add(key)
            uid, y = z['uids'].copy(), z['y'].copy()
            if uid.shape != (43,) or y.shape != (43,) or len(set(map(str,uid))) != 43:
                raise ValueError(f'Invalid trial IDs {key}')
            if list(map(str,z['variant_names'].tolist())) != old.VARIANTS:
                raise ValueError(f'Invalid variants {key}')
            teacher_arr = np.asarray(z['teacher'], dtype=np.float64)
            native = np.asarray(z['student_native'], dtype=np.float64)
            shared = np.asarray(z['student_shared'], dtype=np.float64)
        relative = path.relative_to(args.input)
        with np.load(PBASE/relative, allow_pickle=False) as p:
            if not np.array_equal(uid,p['uids']) or not np.array_equal(y,p['y']):
                raise ValueError(f'P trial IDs differ {key}')
            if list(map(str,p['variant_names'].tolist())) != old.VARIANTS:
                raise ValueError(f'P variants differ {key}')
            pteacher = np.asarray(p['teacher'], dtype=np.float64)
            pstudent = np.asarray(p['student'], dtype=np.float64)
        if any(v.shape != (9,43,4) or not np.isfinite(v).all()
               for v in (teacher_arr,native,shared,pteacher,pstudent)):
            raise ValueError(f'Invalid margins {key}')
        tk = (sub,seed,teacher)
        sk = (sub,seed,student)
        uk = (sub,seed)
        tdiff = float(np.abs(teacher_arr-pteacher).max())
        if tk in teacher_cache:
            tcopy = float(np.abs(teacher_arr-teacher_cache[tk]).max())
        else:
            teacher_cache[tk] = teacher_arr.copy()
            tcopy = 0.
        if sk in student_cache:
            ncopy = float(np.abs(native-student_cache[sk][0]).max())
            scopy = float(np.abs(shared-student_cache[sk][1]).max())
        else:
            student_cache[sk] = (native.copy(),shared.copy())
            ncopy = scopy = 0.
        if uk in trial_cache:
            uok = np.array_equal(uid,trial_cache[uk][0]) and np.array_equal(y,trial_cache[uk][1])
        else:
            trial_cache[uk] = (uid.copy(),y.copy())
            uok = True
        audit.append(dict(subject=sub,seed=seed,teacher=teacher,student=student,
                          teacher_P_max_abs=tdiff,teacher_cross_max_abs=tcopy,
                          native_cross_max_abs=ncopy,shared_cross_max_abs=scopy,
                          uid_labels_consistent=int(uok)))
        if not uok:
            raise ValueError(f'Cross-model trial IDs differ {key}')
        for strength,start in ((20,1),(10,5)):
            mt = old.matrix(teacher_arr,start)
            pmt = old.matrix(pteacher,start)
            for arm,arr in (('P',pstudent),('native',native),('shared',shared)):
                ms = old.matrix(arr,start)
                n = old.normalized(ms)
                peak = np.isclose(ms, ms.max(axis=1,keepdims=True),rtol=1e-10,atol=1e-14)
                for j,k in itertools.product(range(4), repeat=2):
                    profiles[(arm,strength,student,j,k)].append(
                        (float(n[j,k]), float(n[j,j]),
                         float(np.diag(peak)[j]/peak.sum(axis=1)[j]) if ms[j].sum()>0 else np.nan,
                         float(ms[j,k])))
                for centered in (0,1):
                    sim = old.similarity(pmt if arm=='P' else mt,ms,bool(centered))
                    c = old.compare(sim)
                    foldrows.append(dict(subject=sub,seed=seed,teacher=teacher,student=student,
                                         arm=arm,strength=strength,centered=centered,**c))
                    matrices[(arm,strength,centered,teacher,student)].append(sim)
    subjects = sorted({k[0] for k in keys})
    seeds = sorted({k[1] for k in keys})
    teachers = sorted({k[2] for k in keys})
    students = sorted({k[3] for k in keys})
    if (len(subjects),len(seeds),len(teachers),len(students)) != (9,3,3,3):
        raise ValueError('Unexpected scope')
    if keys != set(itertools.product(subjects,seeds,teachers,students)):
        raise ValueError('Incomplete factorial scope')
    old.write_csv(out/'audit.csv',audit)
    old.write_csv(out/'fold_metrics.csv',foldrows)
    summary, pairs, perms, delta = [], [], [], []
    lookup = {(r['arm'],r['strength'],r['centered'],r['teacher'],r['student'],
               r['subject'],r['seed']):r for r in foldrows}
    for arm,strength,centered in itertools.product(ARMS,(20,10),(0,1)):
        for t,s in list(itertools.product(teachers,students))+[('ALL','ALL')]:
            selected = [r for r in foldrows if r['arm']==arm and r['strength']==strength
                        and r['centered']==centered and (t=='ALL' or (r['teacher']==t and r['student']==s))]
            subvals = {metric:[safe_mean([r[metric] for r in selected if r['subject']==sub])
                               for sub in subjects] for metric in ('diagonal','off_diagonal','gap')}
            rec = dict(arm=arm,strength=strength,centered=centered,teacher=t,student=s,
                       folds=len(selected),valid_folds=sum(np.isfinite(r['gap']) for r in selected),
                       unique_best=sum(r['best_unique']==1 for r in selected),
                       positive_subjects=sum(x>0 for x in subvals['gap'] if np.isfinite(x)))
            for metric,vals in subvals.items():
                rec.update(ci_fields(vals,metric))
            summary.append(rec)
            if arm != 'P':
                for metric in ('diagonal','off_diagonal','gap'):
                    vals=[]
                    for sub in subjects:
                        x=[r[metric]-lookup[('P',strength,centered,r['teacher'],r['student'],sub,r['seed'])][metric]
                           for r in selected if r['subject']==sub]
                        vals.append(safe_mean(x))
                    delta.append(dict(arm=arm,strength=strength,centered=centered,teacher=t,student=s,
                                      metric=metric,**ci_fields(vals,'difference')))
            mats = [m for (a,b,c,tt,ss),group in matrices.items()
                    if (a,b,c)==(arm,strength,centered) and (t=='ALL' or (tt==t and ss==s))
                    for m in group if np.isfinite(m).all()]
            m = np.mean(mats,axis=0) if mats else np.full((4,4),np.nan)
            for j,k in itertools.product(range(4), repeat=2):
                pairs.append(dict(arm=arm,strength=strength,centered=centered,teacher=t,student=s,
                                  teacher_group=j+1,student_group=k+1,cosine=float(m[j,k])))
            if strength==20 and centered==0 and np.isfinite(m).all():
                perms.append(dict(arm=arm,teacher=t,student=s,**permutation_summary(m)))
    modelrows=[]
    for (arm,strength,student,j,k), vals in sorted(profiles.items()):
        v=np.asarray(vals)
        modelrows.append(dict(arm=arm,strength=strength,student=student,output=j+1,input=k+1,
                              normalized=safe_mean(v[:,0]),row_diagonal=safe_mean(v[:,1]),
                              row_peak_share=safe_mean(v[:,2]),response=safe_mean(v[:,3])))
    for filename, records in [('summary.csv',summary),('paired_delta.csv',delta),
                              ('mean_matrices.csv',pairs),('permutations_20.csv',perms),
                              ('student_profiles.csv',modelrows)]:
        old.write_csv(out/filename,records)
    write_report(out,summary,perms,modelrows,audit)
    figures(out,summary,modelrows,teachers,students)


def write_report(out, summary, perms, models, audit):
    with (out/'report.md').open('w',encoding='utf-8') as f:
        f.write('# 未蒸馏学生时间敏感性\n\n')
        f.write('比较 P 蒸馏、CE 学生原生读出贡献和冻结 CE 学生共享线性探针。')
        f.write('每折用 43 校准试次计算输入各秒衰减对四组 margin 的绝对变化，形成响应矩阵。')
        f.write('行余弦比较教师与学生输出组，gap 为同位均值减错位均值。')
        f.write('被试内平均种子，整体再平均九对，95% 区间为九名被试的 t 区间。\n\n')
        f.write('主分析为 20% 未中心化，10% 和列中心化为敏感性分析。')
        f.write('shared 探针使用整段 CE；两类 CE 读出表达方式不同。\n\n')
        f.write('|读出|教师|学生|减幅|中心化|同位|错位|gap [95%区间]|唯一最优折数|\n')
        f.write('|---|---|---|---:|---:|---:|---:|---|---:|\n')
        for r in summary:
            f.write(f"|{r['arm']}|{r['teacher']}|{r['student']}|{r['strength']}%|{r['centered']}|"
                    f"{r['diagonal']:.4f}|{r['off_diagonal']:.4f}|{r['gap']:.4f} "
                    f"[{r['gap_low']:.4f}, {r['gap_high']:.4f}]|{r['unique_best']}/{r['valid_folds']}|\n")
        f.write('\n## 20% 未中心化最强错配\n\n')
        f.write('|读出|教师|学生|同位|错位|交换12差|交换23差|交换34差|最强错配|同序优势|\n')
        f.write('|---|---|---|---:|---:|---:|---:|---:|---|---:|\n')
        for r in perms:
            f.write(f"|{r['arm']}|{r['teacher']}|{r['student']}|{r['diag']:.4f}|{r['offdiag']:.4f}|"
                    f"{r['swap12']:.4f}|{r['swap23']:.4f}|{r['swap34']:.4f}|{r['best_mismatch']}|{r['best_gap']:.4f}|\n")
        f.write('\n## 学生输出组敏感性\n\n')
        f.write('|读出|学生|减幅|平均对角占比|同位峰值占比|\n|---|---|---:|---:|---:|\n')
        for arm,strength,student in itertools.product(ARMS,(20,10),sorted({r['student'] for r in models})):
            rows=[r for r in models if r['arm']==arm and r['strength']==strength
                  and r['student']==student and r['output']==r['input']]
            f.write(f"|{arm}|{student}|{strength}%|{safe_mean([r['row_diagonal'] for r in rows]):.4f}|"
                    f"{safe_mean([r['row_peak_share'] for r in rows]):.4f}|\n")
        f.write('\n## 一致性核查\n\n')
        for k in ('teacher_P_max_abs','teacher_cross_max_abs','native_cross_max_abs','shared_cross_max_abs'):
            v=np.array([r[k] for r in audit])
            f.write(f'- {k} 最大绝对差 {v.max():.8g}，精确为零 {np.sum(v==0)}/{len(v)} 折。\n')
        f.write('- 全部试次 UID、标签及顺序已核查。余弦无定义的折单独计数。')
        f.write('响应受感受野、预处理、读出形式影响。P 已接受同序蒸馏。\n')


def figures(out, summary, models, teachers, students):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for strength in (20,10):
        fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
        names=list(itertools.product(teachers,students))
        for i,arm in enumerate(ARMS):
            rows=[next(r for r in summary if r['arm']==arm and r['strength']==strength
                       and r['centered']==0 and (r['teacher'],r['student'])==name) for name in names]
            x=np.arange(9)+(i-1)*.22
            y=np.array([r['gap'] for r in rows])
            ax.errorbar(x,y,yerr=[y-[r['gap_low'] for r in rows],[r['gap_high'] for r in rows]-y],
                        fmt='o',capsize=3,label=arm)
        ax.axhline(0,color='gray',lw=1)
        ax.set_xticks(range(9),[f'{t}\n{s}' for t,s in names],fontsize=8)
        ax.set_ylabel('Same minus different cosine')
        ax.set_title(f'Temporal response correspondence, {strength}% attenuation')
        ax.legend()
        fig.savefig(out/f'gap_{strength}.png',dpi=160)
        plt.close(fig)
        fig,axes=plt.subplots(3,3,figsize=(10,8),constrained_layout=True)
        for ax,(arm,student) in zip(axes.flat,itertools.product(ARMS,students)):
            rows=[r for r in models if r['arm']==arm and r['strength']==strength and r['student']==student]
            arr=np.array([r['normalized'] for r in rows]).reshape(4,4)
            im=ax.imshow(arr,vmin=0,vmax=1,cmap='viridis')
            ax.set_title(f'{arm}: {student}')
            ax.set_xticks(range(4),range(1,5))
            ax.set_yticks(range(4),range(1,5))
            ax.set_xlabel('Input second')
            ax.set_ylabel('Output group')
        fig.colorbar(im,ax=list(axes.flat),label='Mean row-normalized response')
        fig.savefig(out/f'student_profiles_{strength}.png',dpi=160)
        plt.close(fig)


if __name__=='__main__':
    main()
