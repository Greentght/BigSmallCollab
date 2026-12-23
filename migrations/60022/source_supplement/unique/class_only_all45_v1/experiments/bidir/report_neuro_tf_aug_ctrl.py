"""Report builder comparing No-Teacher Aug-CE controls vs NeuroTF-KD and baselines."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy import stats

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import neuro_tf_aug_ctrl_protocol as p
from experiments.bidir import neuro_tf_probe_protocol as ntf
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
    ntf_frozen = p.read(ntf.ROOT / 'frozen.json')

    rows = []
    for pair, ds in p.CASES:
        t_name, s_name = pair.split('_')
        subjects = list(range(p.DATASETS[ds]))
        z = 666
        ce_s, direct_s, wcc_s, ntf_s = {}, {}, {}, {}
        for s in subjects:
            k = p.ref_key(pair, ds, s, z)
            _, y, pred_ce = p.prediction(frozen['references'][k]['ce'][s_name]['path'], s_name)
            ce_s[s] = p.metrics(y, pred_ce)['accuracy']
            bl = frozen['baselines'][k]
            direct_s[s] = _baseline_acc(bl['direct_fc_kd_gated']['path'], s_name, 'direct_fc_kd_gated')
            wcc_s[s] = _baseline_acc(bl['wcc_no_cam_folded']['path'], s_name, 'wcc_no_cam_folded')
            ntf_doc = p.read(ntf.folder(ntf.job(pair, ds, 'neuro_tf_kd', s, z)) / 'evaluation.json')
            ntf_s[s] = ntf_doc['models'][s_name]['broadband']['accuracy']

        arms_data = {}
        for arm in p.ARMS:
            vals = {}
            for s in subjects:
                spec = p.job(pair, ds, arm, s, z)
                if p.validate_job(frozen, spec):
                    d = p.read(p.folder(spec) / 'evaluation.json')
                    vals[s] = d['models'][s_name]['broadband']['accuracy']
            arms_data[arm] = dict(complete=len(vals) == len(subjects), vals=vals)

        rows.append(dict(pair=pair, dataset=ds, ce=ce_s, direct=direct_s, wcc=wcc_s, ntf=ntf_s, arms=arms_data))

    lines = [
        '# No-Teacher Pure Data-Augmentation Falsification Test (Seed 666)',
        '',
        p.DECISION,
        '',
        '## Accuracy (%) — Matched Seed 666 (0 Extra Params / 0 Hooks)',
        '',
        '| Cell | Student CE | Direct KD | WCC Folded | **Aug-CE (Matched, No Teacher)** | **Aug-CE (Full 7-View, No Teacher)** | **NeuroTF-KD (With Teacher)** | Pure-KD Gain (`NeuroTF - Best Aug-CE`) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]

    both_done = [r for r in rows if all(r['arms'][a]['complete'] for a in p.ARMS)]
    for r in rows:
        label = f'{r["pair"]} / {r["dataset"]}'
        m_ce = float(np.mean(list(r['ce'].values())))
        m_d = float(np.mean(list(r['direct'].values())))
        m_w = float(np.mean(list(r['wcc'].values())))
        m_ntf = float(np.mean(list(r['ntf'].values())))
        a1 = r['arms']['aug_ce_matched']
        a2 = r['arms']['aug_ce_full']
        s1 = f'{np.mean(list(a1["vals"].values())):.2f}' if a1['complete'] else f'pending ({len(a1["vals"])}/9)'
        s2 = f'{np.mean(list(a2["vals"].values())):.2f}' if a2['complete'] else f'pending ({len(a2["vals"])}/9)'
        if a1['complete'] and a2['complete']:
            best_aug = max(float(np.mean(list(a1['vals'].values()))), float(np.mean(list(a2['vals'].values()))))
            kd_gain = f'{m_ntf - best_aug:+.2f}'
        else:
            kd_gain = '-'
        lines.append(
            f'| {label} | {m_ce:.2f} | {m_d:.2f} | {m_w:.2f} | **{s1}** | **{s2}** | **{m_ntf:.2f}** | **{kd_gain}** |'
        )

    if both_done:
        def _avg_map(key):
            return float(np.mean([float(np.mean(list(r[key].values()))) for r in both_done]))
        m_a1 = float(np.mean([float(np.mean(list(r['arms']['aug_ce_matched']['vals'].values()))) for r in both_done]))
        m_a2 = float(np.mean([float(np.mean(list(r['arms']['aug_ce_full']['vals'].values()))) for r in both_done]))
        m_ntf = _avg_map('ntf')
        lines.append(
            f'| **Matched Mean ({len(both_done)}/{len(rows)})** | '
            f'{_avg_map("ce"):.2f} | {_avg_map("direct"):.2f} | {_avg_map("wcc"):.2f} | '
            f'**{m_a1:.2f}** | **{m_a2:.2f}** | **{m_ntf:.2f}** | **{m_ntf - max(m_a1, m_a2):+.2f}** |'
        )

        lines += [
            '',
            '## Paired Subject Deltas — `NeuroTF-KD` (With Teacher) vs Pure `Aug-CE` (No Teacher) (pp, 95% t-CI)',
            '',
            '| Cell | `Aug-CE Matched` vs CE | `Aug-CE Full` vs CE | **`NeuroTF-KD` vs `Aug-CE Matched`** | **`NeuroTF-KD` vs `Aug-CE Full`** |',
            '|---|---|---|---|---|',
        ]
        for r in both_done:
            label = f'{r["pair"]} / {r["dataset"]}'
            v1 = r['arms']['aug_ce_matched']['vals']
            v2 = r['arms']['aug_ce_full']['vals']
            lines.append(
                f'| {label} | {_fmt_delta(_paired_ci(v1, r["ce"]))} | {_fmt_delta(_paired_ci(v2, r["ce"]))} | '
                f'{_fmt_delta(_paired_ci(r["ntf"], v1))} | {_fmt_delta(_paired_ci(r["ntf"], v2))} |'
            )

    summary_path = require_report_output(p.REPORT / 'summary.json')
    report_path = require_report_output(p.REPORT / 'report.md')
    f.write_json(summary_path, dict(schema='neuro_tf_aug_ctrl_v1', rows=rows))
    report_path.write_text('\n'.join(lines) + '\n')
    return report_path


if __name__ == '__main__':
    print(build_report())
