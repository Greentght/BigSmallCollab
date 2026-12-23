"""Report builder for the 3-route x 7-arm Large-Model Augmentation Arena."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy import stats

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import fm_aug_arena_protocol as p
from experiments.storage import require_report_output


def _paired_ci(a_by_subj, b_by_subj):
    diffs = np.asarray([a_by_subj[s] - b_by_subj[s] for s in sorted(a_by_subj)], dtype=np.float64)
    n = len(diffs)
    mean = float(diffs.mean())
    pos = int(np.sum(diffs > 0))
    zero = int(np.sum(diffs == 0))
    neg = int(np.sum(diffs < 0))
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    half = float(stats.t.ppf(0.975, df=n - 1) * se) if se > 0 else 0.0
    return dict(delta=mean, ci_low=mean - half, ci_high=mean + half, pos=pos, zero=zero, neg=neg)


def _fmt_delta(d):
    return f'{d["delta"]:+.2f} [{d["ci_low"]:+.2f}, {d["ci_high"]:+.2f}] ({d["pos"]}/{d["zero"]}/{d["neg"]})'


def _baseline_acc(eval_path, student, arm):
    npz_path = Path(eval_path).with_name('predictions.npz')
    with np.load(npz_path, allow_pickle=False) as z:
        y = z['y']
        if arm == 'direct_fc_kd_gated':
            pred = z[student] if student in z.files else z['small']
        elif arm == 'wcc_no_cam_folded':
            pred = z[student + '_reparam'] if (student + '_reparam') in z.files else z[student + '_folded']
        else:
            pred = z[student + '_folded']
        return p.metrics(y, pred)['accuracy']


def build_report():
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)

    rows = []
    for pair, ds in p.CASES:
        t_name, s_name = pair.split('_')
        subjects = list(range(p.DATASETS[ds]))
        z = 666
        ce_t, ce_s, direct_s, wcc_s = {}, {}, {}, {}
        for s in subjects:
            k = p.ref_key(pair, ds, s, z)
            _, yt, pt = p.prediction(frozen['references'][k]['ce'][t_name]['path'], t_name)
            _, ys, ps = p.prediction(frozen['references'][k]['ce'][s_name]['path'], s_name)
            ce_t[s] = p.metrics(yt, pt)['accuracy']
            ce_s[s] = p.metrics(ys, ps)['accuracy']
            bl = frozen['baselines'][k]
            direct_s[s] = _baseline_acc(bl['direct_fc_kd_gated']['path'], s_name, 'direct_fc_kd_gated')
            wcc_s[s] = _baseline_acc(bl['wcc_no_cam_folded']['path'], s_name, 'wcc_no_cam_folded')

        docs = {}
        for s in subjects:
            spec = p.job(pair, ds, s, z)
            if p.validate_job(frozen, spec):
                docs[s] = p.read(p.folder(spec) / 'evaluation.json')

        complete = len(docs) == len(subjects)
        arm_accs = {a: {s: docs[s]['arms'][a]['metrics']['accuracy'] for s in docs} for a in p.ARMS}
        diag = {}
        if complete:
            diag = dict(
                r1_pool_kl=float(np.mean([docs[s]['bank_diagnostics']['route1']['teacher_kl_mean'] for s in subjects])),
                r1_rand_kl=float(np.mean([docs[s]['arms']['c1_rand_aug']['diagnostics']['mean_selected_teacher_kl'] for s in subjects])),
                r1_blind_kl=float(np.mean([docs[s]['arms']['c1_blind_hard_aug']['diagnostics']['mean_selected_teacher_kl'] for s in subjects])),
                r1_fm_kl=float(np.mean([docs[s]['arms']['r1_fm_hard_aug']['diagnostics']['mean_selected_teacher_kl'] for s in subjects])),
                r2_masked_r=float(np.mean([docs[s]['bank_diagnostics']['route2']['masked_patch_pearson_r'] for s in subjects])),
                r3_gate=float(np.mean([docs[s]['arms']['r3_fm_mixup']['diagnostics']['mean_mixup_gate'] for s in subjects])),
            )
        rows.append(dict(
            pair=pair, dataset=ds, complete=complete, done=len(docs), total=len(subjects),
            ce_t=ce_t, ce_s=ce_s, direct=direct_s, wcc=wcc_s, arm_accs=arm_accs, diag=diag,
        ))

    lines = [
        '# 3-Route Large-Model EEG Data Augmentation Arena (Seed 666)',
        '',
        p.DECISION,
        '',
        '## Accuracy (%) — Matched Seed 666 (0 Student Hooks, 0 Extra Inference Params/FLOPs)',
        '',
        '| Cell | Teacher CE | Student CE | Direct | WCC | **C1 Rand** | **C1 BlindHard** | **R1 FM-Hard** | **C2 MaskZero** | **R2 MAE-Recon** | **C3 LinMixup** | **R3 FM-Mixup** |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]

    done_rows = [r for r in rows if r['complete']]
    for r in rows:
        label = f'{r["pair"]} / {r["dataset"]}'
        mt = float(np.mean(list(r['ce_t'].values())))
        ms = float(np.mean(list(r['ce_s'].values())))
        md = float(np.mean(list(r['direct'].values())))
        mw = float(np.mean(list(r['wcc'].values())))
        if not r['complete']:
            lines.append(f'| {label} | {mt:.2f} | {ms:.2f} | {md:.2f} | {mw:.2f} | pending ({r["done"]}/{r["total"]}) | - | - | - | - | - | - |')
        else:
            vals = [float(np.mean(list(r['arm_accs'][a].values()))) for a in p.ARMS]
            lines.append(
                f'| {label} | {mt:.2f} | {ms:.2f} | {md:.2f} | {mw:.2f} | '
                + ' | '.join(f'**{v:.2f}**' if a.startswith('r') else f'{v:.2f}' for a, v in zip(p.ARMS, vals))
                + ' |'
            )

    if done_rows:
        def _avg(fn):
            return float(np.mean([fn(r) for r in done_rows]))
        arm_means = [
            _avg(lambda r, a=a: float(np.mean(list(r['arm_accs'][a].values()))))
            for a in p.ARMS
        ]
        lines.append(
            f'| **Matched Mean ({len(done_rows)}/{len(rows)})** | '
            f'{_avg(lambda r: np.mean(list(r["ce_t"].values()))):.2f} | '
            f'{_avg(lambda r: np.mean(list(r["ce_s"].values()))):.2f} | '
            f'{_avg(lambda r: np.mean(list(r["direct"].values()))):.2f} | '
            f'{_avg(lambda r: np.mean(list(r["wcc"].values()))):.2f} | '
            + ' | '.join(f'**{v:.2f}**' for v in arm_means)
            + ' |'
        )

        lines += [
            '',
            '## Truth-Serum Head-to-Head: Each Large-Model Route vs Its Exact No-Teacher Control (pp, 95% t-CI)',
            '',
            '| Cell | R1 vs C1-Rand | R1 vs C1-BlindHard | R2-MAE vs C2-MaskZero | R2-MAE vs CE | R3-FMMixup vs C3-LinMixup | R3-FMMixup vs CE |',
            '|---|---|---|---|---|---|---|',
        ]
        for r in done_rows:
            label = f'{r["pair"]} / {r["dataset"]}'
            aa = r['arm_accs']
            lines.append(
                f'| {label} | '
                f'{_fmt_delta(_paired_ci(aa["r1_fm_hard_aug"], aa["c1_rand_aug"]))} | '
                f'{_fmt_delta(_paired_ci(aa["r1_fm_hard_aug"], aa["c1_blind_hard_aug"]))} | '
                f'{_fmt_delta(_paired_ci(aa["r2_mae_recon"], aa["c2_mask_zero"]))} | '
                f'{_fmt_delta(_paired_ci(aa["r2_mae_recon"], r["ce_s"]))} | '
                f'{_fmt_delta(_paired_ci(aa["r3_fm_mixup"], aa["c3_lin_mixup"]))} | '
                f'{_fmt_delta(_paired_ci(aa["r3_fm_mixup"], r["ce_s"]))} |'
            )

        lines += [
            '',
            '## Mechanistic Diagnostics',
            '',
            '| Cell | R1 Teacher KL (Pool / Rand / BlindHard / **FM-Hard**) | R2 CBraMod Masked Patch r | R3 Mixup Entropy Gate |',
            '|---|---|---:|---:|',
        ]
        for r in done_rows:
            d = r['diag']
            lines.append(
                f'| {r["pair"]} / {r["dataset"]} | '
                f'{d["r1_pool_kl"]:.4f} / {d["r1_rand_kl"]:.4f} / {d["r1_blind_kl"]:.4f} / **{d["r1_fm_kl"]:.4f}** | '
                f'{d["r2_masked_r"]:+.3f} | {d["r3_gate"]:.3f} |'
            )

    summary_path = require_report_output(p.REPORT / 'summary.json')
    report_path = require_report_output(p.REPORT / 'report.md')
    f.write_json(summary_path, dict(schema='fm_aug_arena_v1', rows=rows))
    report_path.write_text('\n'.join(lines) + '\n')
    return report_path


if __name__ == '__main__':
    print(build_report())
