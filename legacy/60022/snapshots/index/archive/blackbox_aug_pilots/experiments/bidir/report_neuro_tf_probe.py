"""Report builder for 27-job seed-666 unified black-box NeuroTF-KD probe."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy import stats

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import neuro_tf_probe_protocol as p
from experiments.storage import require_report_output


def _paired_ci(a_by_subj, b_by_subj):
    diffs = np.asarray([a_by_subj[s] - b_by_subj[s] for s in sorted(a_by_subj)], dtype=np.float64)
    n = len(diffs)
    mean = float(diffs.mean())
    pos = int(np.sum(diffs > 0))
    zero = int(np.sum(diffs == 0))
    neg = int(np.sum(diffs < 0))
    if n < 2:
        return dict(delta=mean, ci_low=None, ci_high=None, pos=pos, zero=zero, neg=neg)
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    half = float(stats.t.ppf(0.975, df=n - 1) * se) if se > 0 else 0.0
    return dict(delta=mean, ci_low=mean - half, ci_high=mean + half, pos=pos, zero=zero, neg=neg)


def _mean_nonnull(vals):
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return None if not clean else float(np.mean(clean))


def _baseline_heads_from_npz(eval_path, student, arm):
    npz_path = Path(eval_path).with_name('predictions.npz')
    with np.load(npz_path, allow_pickle=False) as z:
        y = z['y']
        main_pred = z[student] if student in z.files else z['small']
        main_acc = p.metrics(y, main_pred)['accuracy']
        if arm == 'direct_fc_kd_gated':
            return main_acc
        if arm == 'wcc_no_cam_folded':
            fold_pred = z[student + '_reparam'] if (student + '_reparam') in z.files else z[student + '_folded']
        else:
            fold_pred = z[student + '_folded']
        return p.metrics(y, fold_pred)['accuracy']


def _load_baseline_cell(frozen, pair, ds):
    t_name, s_name = pair.split('_')
    subjects = list(range(p.DATASETS[ds]))
    z = p.SEEDS[0]
    out = {k: {} for k in ('teacher_ce', 'student_ce', 'direct', 'aux_folded', 'wcc_folded')}
    for s in subjects:
        k = p.ref_key(pair, ds, s, z)
        refs = frozen['references'][k]['ce']
        for role, name in (('teacher_ce', t_name), ('student_ce', s_name)):
            _, y, pred = p.prediction(refs[name]['path'], name)
            out[role][s] = p.metrics(y, pred)['accuracy']
        bl = frozen['baselines'][k]
        out['direct'][s] = _baseline_heads_from_npz(bl['direct_fc_kd_gated']['path'], s_name, 'direct_fc_kd_gated')
        out['aux_folded'][s] = _baseline_heads_from_npz(bl['aux_fc_kd_folded']['path'], s_name, 'aux_fc_kd_folded')
        out['wcc_folded'][s] = _baseline_heads_from_npz(bl['wcc_no_cam_folded']['path'], s_name, 'wcc_no_cam_folded')
    return out


def _load_probe_cell(frozen, pair, ds):
    t_name, s_name = pair.split('_')
    subjects = list(range(p.DATASETS[ds]))
    z = p.SEEDS[0]
    docs = {}
    for s in subjects:
        spec = p.job(pair, ds, 'neuro_tf_kd', s, z)
        if p.validate_job(frozen, spec):
            docs[s] = p.read(p.folder(spec) / 'evaluation.json')
    if len(docs) < len(subjects):
        return dict(complete=False, completed=len(docs), total=len(subjects))

    view_keys = ('broadband', 'surr_ind', 'surr_evk', 'bp_ind', 'bp_evk', 'win_mean', 'tta_spec', 'tta_bp', 'tta_win', 'tta_all')
    s_by_view = {vk: {s: docs[s]['models'][s_name][vk]['accuracy'] for s in subjects} for vk in view_keys}
    t_by_view = {vk: {s: docs[s]['models'][t_name][vk]['accuracy'] for s in subjects} for vk in ('broadband', 'surr_ind', 'surr_evk', 'bp_ind', 'bp_evk', 'win_mean')}
    t_ent = {vk: _mean_nonnull([docs[s]['models'][t_name][f'{vk}_entropy'] for s in subjects]) for vk in ('broadband', 'surr_ind', 'surr_evk', 'win_mean')}

    ep20 = [next(x for x in d['diagnostics'] if x['epoch'] == 20) for d in docs.values()]
    ep100 = [d['diagnostics'][-1] for d in docs.values()]

    return dict(
        complete=True,
        completed=len(docs),
        total=len(subjects),
        student_means={vk: float(np.mean(list(vals.values()))) for vk, vals in s_by_view.items()},
        student_by_subject=s_by_view,
        teacher_means={vk: float(np.mean(list(vals.values()))) for vk, vals in t_by_view.items()},
        teacher_entropy=t_ent,
        ece_broad=_mean_nonnull([docs[s]['models'][s_name]['broadband_ece'] for s in subjects]),
        ece_tta_all=_mean_nonnull([docs[s]['models'][s_name]['tta_all_ece'] for s in subjects]),
        grad_cos_20=_mean_nonnull([x.get('grad_cosine') for x in ep20]),
        grad_cos_100=_mean_nonnull([x.get('grad_cosine') for x in ep100]),
        gate_broad=_mean_nonnull([x.get('gate_broad') for x in ep100]),
        gate_ind=_mean_nonnull([x.get('gate_ind') for x in ep100]),
        gate_evk=_mean_nonnull([x.get('gate_evk') for x in ep100]),
        shuf_gap=_mean_nonnull([
            (x['shuffled_loss'] - x['real_loss'])
            if (x.get('shuffled_loss') is not None and x.get('real_loss') is not None) else None
            for x in ep100
        ]),
    )


def _fmt_num(v, digits=2):
    return '-' if v is None else f'{v:.{digits}f}'


def _fmt_delta(d):
    if d['ci_low'] is None:
        return f'{d["delta"]:+.2f}'
    return f'{d["delta"]:+.2f} [{d["ci_low"]:+.2f}, {d["ci_high"]:+.2f}] ({d["pos"]}/{d["zero"]}/{d["neg"]})'


def build_report():
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)

    parity = {}
    for spec in p.parity_jobs():
        key = f'{spec["pair"]}/{spec["dataset"]}'
        parity[key] = 'PASS' if p.validate_job(frozen, spec) else 'PENDING'

    cells = []
    for pair, ds in p.CASES:
        bl = _load_baseline_cell(frozen, pair, ds)
        pr = _load_probe_cell(frozen, pair, ds)
        bl_means = {k: float(np.mean(list(v.values()))) for k, v in bl.items()}
        entry = dict(pair=pair, dataset=ds, baselines=bl_means, probe=pr)
        if pr['complete']:
            entry['paired'] = {}
            for mode in ('broadband', 'tta_spec', 'tta_win', 'tta_all'):
                entry['paired'][mode] = {
                    b_key: _paired_ci(pr['student_by_subject'][mode], bl[b_key])
                    for b_key in ('student_ce', 'direct', 'aux_folded', 'wcc_folded')
                }
        cells.append(entry)

    lines = [
        '# Unified 100% Black-Box NeuroTF-KD Fast Probe (Seed 666, 3 Decisive Cells)',
        '',
        p.DECISION,
        '',
        'Zero-KD CE Parity Gate: ' + ', '.join(f'{k}={v}' for k, v in parity.items()),
        '',
        '## Accuracy (%) — Matched Seed 666 (Equal Subject Mean, 0 Extra Params / 0 Hooks)',
        '',
        '| Cell | Teacher CE | Student CE | Direct | Aux-FC Folded | WCC Folded | **NeuroTF 1-Pass (0 FLOPs)** | TTA-Spec | TTA-Win | **TTA-All (0 params)** |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]

    done_cells = [c for c in cells if c['probe']['complete']]
    for c in cells:
        b = c['baselines']
        pr = c['probe']
        label = f'{c["pair"]} / {c["dataset"]}'
        if not pr['complete']:
            lines.append(
                f'| {label} | {b["teacher_ce"]:.2f} | {b["student_ce"]:.2f} | {b["direct"]:.2f} | '
                f'{b["aux_folded"]:.2f} | {b["wcc_folded"]:.2f} | pending ({pr["completed"]}/{pr["total"]}) | - | - | - |'
            )
        else:
            sm = pr['student_means']
            lines.append(
                f'| {label} | {b["teacher_ce"]:.2f} | {b["student_ce"]:.2f} | {b["direct"]:.2f} | '
                f'{b["aux_folded"]:.2f} | {b["wcc_folded"]:.2f} | **{sm["broadband"]:.2f}** | '
                f'{sm["tta_spec"]:.2f} | {sm["tta_win"]:.2f} | **{sm["tta_all"]:.2f}** |'
            )

    if done_cells:
        def _avg(fn):
            return float(np.mean([fn(c) for c in done_cells]))
        lines.append(
            f'| **Matched Mean ({len(done_cells)}/{len(cells)})** | '
            f'{_avg(lambda c: c["baselines"]["teacher_ce"]):.2f} | '
            f'{_avg(lambda c: c["baselines"]["student_ce"]):.2f} | '
            f'{_avg(lambda c: c["baselines"]["direct"]):.2f} | '
            f'{_avg(lambda c: c["baselines"]["aux_folded"]):.2f} | '
            f'{_avg(lambda c: c["baselines"]["wcc_folded"]):.2f} | '
            f'**{_avg(lambda c: c["probe"]["student_means"]["broadband"]):.2f}** | '
            f'{_avg(lambda c: c["probe"]["student_means"]["tta_spec"]):.2f} | '
            f'{_avg(lambda c: c["probe"]["student_means"]["tta_win"]):.2f} | '
            f'**{_avg(lambda c: c["probe"]["student_means"]["tta_all"]):.2f}** |'
        )

    lines += [
        '',
        '## Paired Subject Deltas — Matched Seed 666 (pp, 95% t-CI, pos/zero/neg)',
        '',
        '| Cell | Mode | vs Student CE | vs Direct | vs Aux-FC Folded | vs WCC Folded |',
        '|---|---|---|---|---|---|',
    ]
    for c in done_cells:
        label = f'{c["pair"]} / {c["dataset"]}'
        for mode in ('broadband', 'tta_all'):
            pd = c['paired'][mode]
            lines.append(
                f'| {label} | {mode} | {_fmt_delta(pd["student_ce"])} | {_fmt_delta(pd["direct"])} | '
                f'{_fmt_delta(pd["aux_folded"])} | {_fmt_delta(pd["wcc_folded"])} |'
            )

    lines += [
        '',
        '## Neurophysiological View Diagnostics (Teacher & Student Accuracy %, Entropy, Gates)',
        '',
        '| Cell | T(Broad/Ind/Evk/Win) | T_ent(B/I/E/W) | S(Broad/Ind/Evk/BP_Ind/BP_Evk/Win) | Gate(B/I/E) | grad_cos(20/100) | shuf_gap | ECE(1pass/TTA) |',
        '|---|---|---|---|---|---|---:|---|',
    ]
    for c in done_cells:
        pr = c['probe']
        tm, sm, te = pr['teacher_means'], pr['student_means'], pr['teacher_entropy']
        label = f'{c["pair"]} / {c["dataset"]}'
        lines.append(
            f'| {label} | '
            f'{tm["broadband"]:.1f}/{tm["surr_ind"]:.1f}/{tm["surr_evk"]:.1f}/{tm["win_mean"]:.1f} | '
            f'{te["broadband"]:.2f}/{te["surr_ind"]:.2f}/{te["surr_evk"]:.2f}/{te["win_mean"]:.2f} | '
            f'{sm["broadband"]:.1f}/{sm["surr_ind"]:.1f}/{sm["surr_evk"]:.1f}/{sm["bp_ind"]:.1f}/{sm["bp_evk"]:.1f}/{sm["win_mean"]:.1f} | '
            f'{_fmt_num(pr["gate_broad"])}/{_fmt_num(pr["gate_ind"])}/{_fmt_num(pr["gate_evk"])} | '
            f'{_fmt_num(pr["grad_cos_20"], 3)}/{_fmt_num(pr["grad_cos_100"], 3)} | '
            f'{_fmt_num(pr["shuf_gap"])} | '
            f'{_fmt_num(pr["ece_broad"], 3)}/{_fmt_num(pr["ece_tta_all"], 3)} |'
        )

    summary_path = require_report_output(p.REPORT / 'summary.json')
    report_path = require_report_output(p.REPORT / 'report.md')
    f.write_json(summary_path, dict(schema='neuro_tf_probe_v1', parity=parity, cells=cells))
    report_path.write_text('\n'.join(lines) + '\n')
    return report_path


if __name__ == '__main__':
    print(build_report())
