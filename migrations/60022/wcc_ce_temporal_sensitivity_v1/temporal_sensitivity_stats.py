#!/usr/bin/env python3
"""Analyze frozen P-model responses to four local input attenuations."""
import argparse
import csv
import itertools
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student_t

# The script lives in the isolated migration tree. Reports belong in the real
# checkout, whose storage module is the authority for report destinations.
sys.path.insert(0, '/home/lixinli/BigSmallCollab')
from experiments.storage import require_report_output

PERMS = list(itertools.permutations(range(4)))
VARIANTS = ['clean'] + [f'atten{a}_{k}' for a in (20, 10) for k in range(1, 5)]


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix(margins, start):
    # [variant, trial, output] -> [output, perturbed input]
    return np.abs(margins[start:start+4] - margins[0][None]).mean(axis=1).T


def normalized(m):
    s = m.sum(axis=1, keepdims=True)
    return np.divide(m, s, out=np.full_like(m, np.nan), where=s > 0)


def similarity(a, b, center=False):
    if center:
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    den = na[:, None] * nb[None, :]
    return np.divide(a @ b.T, den, out=np.full((4, 4), np.nan), where=den > 0)


def compare(s):
    if not np.isfinite(s).all():
        return dict(gap=np.nan, diagonal=np.nan, off_diagonal=np.nan,
                    rank=np.nan, best_unique=np.nan, best_tied=np.nan, best_gap=np.nan)
    diag = np.trace(s) / 4
    off = (s.sum() - np.trace(s)) / 12
    scores = np.array([s[np.arange(4), p].mean() for p in PERMS])
    tol = 1e-10
    identity = scores[0]
    best = scores.max()
    ties = np.isclose(scores, best, atol=tol, rtol=0).sum()
    return dict(gap=float(diag-off), diagonal=float(diag), off_diagonal=float(off),
                rank=int(1+(scores > identity+tol).sum()),
                best_unique=int(abs(identity-best) <= tol and ties == 1),
                best_tied=int(abs(identity-best) <= tol and ties > 1),
                best_gap=float(identity - np.max(scores[1:])))


def ci(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan, 0
    avg = float(x.mean())
    if len(x) < 2:
        return avg, np.nan, np.nan, len(x)
    half = float(student_t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)))
    return avg, avg-half, avg+half, len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True, help='directory containing folds/')
    p.add_argument('--output', type=Path, required=True, help='authorized report directory')
    args = p.parse_args()
    paths = sorted((args.input / 'folds').glob('*/*.npz'))
    if not paths:
        raise SystemExit('No folds found')
    args.output = require_report_output(args.output / 'summary.csv').parent
    args.output.mkdir(parents=True, exist_ok=True)
    rows, profiles, sims, audit = [], [], {}, []
    unique = set()
    teacher_cache = {}
    trial_cache = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            subject, seed = int(z['subject'].item()), int(z['seed'].item())
            teacher, student = str(z['teacher_name'].item()), str(z['student_name'].item())
            variants = list(map(str, z['variant_names'].tolist()))
            if variants != VARIANTS:
                raise ValueError(f'{path}: variant order {variants}')
            uid, y = z['uids'], z['y']
            if uid.shape != (43,) or y.shape != (43,) or len(set(map(str, uid))) != 43:
                raise ValueError(f'{path}: invalid trial identities')
            values = [np.asarray(z[k], dtype=np.float64) for k in ('teacher', 'student')]
            if any(v.shape != (9, 43, 4) or not np.isfinite(v).all() for v in values):
                raise ValueError(f'{path}: invalid margins')
        key = (subject, seed, teacher, student)
        if key in unique:
            raise ValueError(f'duplicate fold {key}')
        unique.add(key)
        t, s = values
        trial_key = (subject, seed)
        if trial_key in trial_cache:
            old_uid, old_y = trial_cache[trial_key]
            if not np.array_equal(uid, old_uid) or not np.array_equal(y, old_y):
                raise ValueError(f'cross-model trial order differs: {key}')
        else:
            trial_cache[trial_key] = (uid.copy(), y.copy())
        tk = (subject, seed, teacher)
        if tk in teacher_cache:
            old_t, old_uid, old_y = teacher_cache[tk]
            if not np.array_equal(uid, old_uid) or not np.array_equal(y, old_y):
                raise ValueError(f'teacher trial order differs: {key}')
            if not np.allclose(old_t, t, atol=1e-5, rtol=1e-5):
                audit.append(dict(subject=subject, seed=seed, teacher=teacher, student=student,
                                  warning='teacher not identical across student folds'))
        else:
            teacher_cache[tk] = (t.copy(), uid.copy(), y.copy())
        for strength, start in [(20, 1), (10, 5)]:
            mt, ms = matrix(t, start), matrix(s, start)
            base = dict(subject=subject, seed=seed, teacher=teacher, student=student, strength=strength)
            for role, name, m in [('teacher', teacher, mt), ('student', student, ms)]:
                n = normalized(m)
                peak = np.isclose(m, m.max(axis=1, keepdims=True), rtol=1e-10, atol=1e-14)
                peak_share = np.diag(peak) / peak.sum(axis=1)
                # Mark rows with zero response undefined for peak localization.
                peak_share = np.where(m.sum(axis=1) > 0, peak_share, np.nan)
                for j in range(4):
                    for k in range(4):
                        profiles.append(dict(**base, role=role, model=name, output=j+1, input=k+1,
                                             response=float(m[j,k]), normalized=float(n[j,k]),
                                             row_diagonal=float(n[j,j]), row_peak_share=float(peak_share[j]),
                                             clean_margin_abs=float(np.abs((t if role == 'teacher' else s)[0,:,j]).mean())))
            for centered in (False, True):
                sim = similarity(mt, ms, centered)
                result = compare(sim)
                rows.append(dict(**base, centered=int(centered), **result))
                sims.setdefault((teacher, student, strength, centered), []).append(sim)

    subjects = sorted({x[0] for x in unique})
    seeds = sorted({x[1] for x in unique})
    teachers = sorted({x[2] for x in unique})
    students = sorted({x[3] for x in unique})
    expected = set(itertools.product(subjects, seeds, teachers, students))
    missing = expected - unique
    if missing or len(subjects) != 9 or len(seeds) != 3 or len(teachers) != 3 or len(students) != 3:
        raise ValueError(f'Incomplete scope: {len(unique)} folds, {len(missing)} missing, '
                         f'{len(subjects)} subjects, {len(seeds)} seeds, {len(teachers)} teachers, {len(students)} students')
    write_csv(args.output / 'fold_metrics.csv', rows)
    write_csv(args.output / 'profiles.csv', profiles)
    write_csv(args.output / 'warnings.csv', audit)
    summarize(args.output, rows, profiles, sims, audit, subjects, teachers, students)


def summarize(out, rows, profiles, sims, audit, subjects, teachers, students):
    aggregates = []
    pair_matrices = []
    for strength, centered in itertools.product((20, 10), (0, 1)):
        for teacher, student in list(itertools.product(teachers, students)) + [('ALL', 'ALL')]:
            subset = [r for r in rows if r['strength'] == strength and r['centered'] == centered
                      and (teacher == 'ALL' or (r['teacher'] == teacher and r['student'] == student))]
            subject_gaps = []
            for sub in subjects:
                vals = [r['gap'] for r in subset if r['subject'] == sub and np.isfinite(r['gap'])]
                subject_gaps.append(float(np.mean(vals)) if vals else np.nan)
            avg, lo, hi, n = ci(subject_gaps)
            valid = [r for r in subset if np.isfinite(r['gap'])]
            if teacher != 'ALL':
                mats = np.asarray(sims[(teacher, student, strength, bool(centered))])
                good = np.isfinite(mats).all(axis=(1,2))
                mean_sim = np.mean(mats[good], axis=0) if good.any() else np.full((4,4), np.nan)
                cmp = compare(mean_sim)
                for j, k in itertools.product(range(4), repeat=2):
                    pair_matrices.append(dict(teacher=teacher, student=student, strength=strength,
                                              centered=centered, teacher_output=j+1, student_output=k+1,
                                              cosine=float(mean_sim[j,k])))
            else:
                cmp = {k: np.nan for k in ('rank','best_unique','best_tied','best_gap')}
            aggregates.append(dict(teacher=teacher, student=student, strength=strength, centered=centered,
                                   gap=avg, ci_low=lo, ci_high=hi, subjects=n,
                                   positive_subjects=sum(x > 0 for x in subject_gaps if np.isfinite(x)),
                                   valid_folds=len(valid), folds=len(subset),
                                   unique_best_folds=sum(r['best_unique'] for r in valid),
                                   tied_best_folds=sum(r['best_tied'] for r in valid),
                                   mean_matrix_rank=cmp['rank'], mean_matrix_best_unique=cmp['best_unique'],
                                   mean_matrix_best_tied=cmp['best_tied'], mean_matrix_best_gap=cmp['best_gap']))
    write_csv(out / 'summary.csv', aggregates)
    write_csv(out / 'similarity_matrices.csv', pair_matrices)
    # Teacher copies across students are collapsed only when identical. For student,
    # retain teacher conditions before computing the model-level averages.
    model_rows = []
    for strength, role in itertools.product((20, 10), ('teacher', 'student')):
        names = teachers if role == 'teacher' else students
        for name in names:
            data = [r for r in profiles if r['strength'] == strength and r['role'] == role and r['model'] == name]
            for j, k in itertools.product(range(1,5), repeat=2):
                part = [r for r in data if r['output'] == j and r['input'] == k]
                # Equal repetition of teacher across students gives the same mean if identical.
                avg = lambda field: float(np.nanmean([r[field] for r in part]))
                model_rows.append(dict(strength=strength, role=role, model=name, output=j, input=k,
                                       response=avg('response'), normalized=avg('normalized'),
                                       row_diagonal=avg('row_diagonal'), row_peak_share=avg('row_peak_share'),
                                       clean_margin_abs=avg('clean_margin_abs')))
    write_csv(out / 'model_profiles.csv', model_rows)
    with (out / 'report.md').open('w', encoding='utf-8') as f:
        f.write('# 六模型时间敏感性\n\n')
        f.write('每个 M[j,k] 为校准试次中，第 k 秒平滑衰减后第 j 组二分类 logit 差值的绝对变化均值。')
        f.write('师生相似度为 M 各行的余弦，指标为对角均值减非对角均值。')
        f.write('区间先在被试内平均种子，整体再平均配对，按 9 名被试计算 t 区间。\n\n')
        f.write('|教师|学生|减幅|列中心化|差值|95%区间|正向人数|同序独立最优折数|均值矩阵同序排名|\n')
        f.write('|---|---|---:|---:|---:|---|---:|---:|---:|\n')
        for r in aggregates:
            f.write(f"|{r['teacher']}|{r['student']}|{r['strength']}%|{r['centered']}|{r['gap']:.4f}|[{r['ci_low']:.4f}, {r['ci_high']:.4f}]|{r['positive_subjects']}/{r['subjects']}|{r['unique_best_folds']}/{r['valid_folds']}|{r['mean_matrix_rank']}|\n")
        f.write('\n中心化=1 时先对输出行方向减去每个输入列的均值，检验共同敏感度之外的差异。')
        f.write('排名以 24 种排列的平均相似度计算，容差为 1e−10。无响应行的余弦未定义，相关折不计入有效折数。')
        f.write('相同教师在各学生折若不一致，见 warnings.csv。学生表对教师条件取平均。\n\n')
        f.write('|模型|角色|减幅|平均对角占比|同位峰值占比|\n|---|---|---:|---:|---:|\n')
        for strength, role in itertools.product((20,10), ('teacher','student')):
            for name in (teachers if role == 'teacher' else students):
                part = [r for r in model_rows if r['strength']==strength and r['role']==role and r['model']==name and r['output']==r['input']]
                d = np.nanmean([r['row_diagonal'] for r in part])
                peak = np.nanmean([r['row_peak_share'] for r in part])
                f.write(f'|{name}|{role}|{strength}%|{d:.3f}|{peak:.3f}|\n')
        f.write('\n均匀响应的对角占比为 0.25。扰动敏感性受预处理、感受野和模型读出影响。')
        f.write('已有同序蒸馏的 P 模型不能用于证明蒸馏前天然对齐。\n')
    make_figures(out, model_rows, pair_matrices, teachers, students)


def make_figures(out, models, pairs, teachers, students):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for strength in (20, 10):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
        for ax, (role, name) in zip(axes.flat, itertools.chain(
                (('teacher', n) for n in teachers), (('student', n) for n in students))):
            part = [r for r in models if r['strength']==strength and r['role']==role and r['model']==name]
            arr = np.array([r['normalized'] for r in part]).reshape(4,4)
            im = ax.imshow(arr, vmin=0, vmax=1, cmap='viridis')
            ax.set_title(f'{role}: {name}')
            ax.set_xlabel('Input second')
            ax.set_ylabel('Output group')
            ax.set_xticks(range(4), range(1,5))
            ax.set_yticks(range(4), range(1,5))
            for j,k in itertools.product(range(4), repeat=2):
                ax.text(k,j,f'{arr[j,k]:.2f}',ha='center',va='center',
                        color='white' if arr[j,k]<.45 else 'black',fontsize=8)
        fig.colorbar(im, ax=list(axes.flat), label='Mean row-normalized sensitivity')
        fig.savefig(out / f'model_sensitivity_{strength}.png', dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)
        for ax, (teacher, student) in zip(axes.flat, itertools.product(teachers, students)):
            part = [r for r in pairs if r['strength']==strength and r['centered']==0
                    and r['teacher']==teacher and r['student']==student]
            arr = np.array([r['cosine'] for r in part]).reshape(4,4)
            im = ax.imshow(arr, vmin=0, vmax=1, cmap='viridis')
            ax.set_title(f'{teacher} / {student}', fontsize=9)
            ax.set_xlabel('Student output group')
            ax.set_ylabel('Teacher output group')
            ax.set_xticks(range(4), range(1,5))
            ax.set_yticks(range(4), range(1,5))
        fig.colorbar(im, ax=list(axes.flat), label='Mean cosine similarity')
        fig.savefig(out / f'pair_similarity_{strength}.png', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    main()
