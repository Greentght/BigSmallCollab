"""Report builder for 6-cell V2 Coherence-Gated WCC (CG-WCC) pilot."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy import stats

from experiments.bidir import cg_wcc_pilot_protocol as p
from experiments.bidir import fixed_fewshot as f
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


def _cell_seed_mean(values_by_seed_subj, subjects, seeds):
    return float(np.mean([
        float(np.mean([values_by_seed_subj[(z, s)] for s in subjects]))
        for z in seeds
    ]))


def _subject_means(values_by_seed_subj, subjects, seeds):
    return {
        s: float(np.mean([values_by_seed_subj[(z, s)] for z in seeds]))
        for s in subjects
    }


def _baseline_heads_from_npz(eval_path, student, arm):
    npz_path = Path(eval_path).with_name('predictions.npz')
    with np.load(npz_path, allow_pickle=False) as z:
        y = z['y']
        main_pred = z[student] if student in z.files else z['small']
        main_acc = p.metrics(y, main_pred)['accuracy']
        if arm == 'direct_fc_kd_gated':
            return dict(main=main_acc, aux=None, folded=main_acc, agree=None)
        if arm == 'wcc_no_cam_folded':
            aux_pred = z[student + '_cam_aux'] if (student + '_cam_aux') in z.files else z[student + '_aux']
            fold_pred = z[student + '_reparam'] if (student + '_reparam') in z.files else z[student + '_folded']
        else:
            aux_pred = z[student + '_aux_fc'] if (student + '_aux_fc') in z.files else z[student + '_aux']
            fold_pred = z[student + '_folded']
        return dict(
            main=main_acc,
            aux=p.metrics(y, aux_pred)['accuracy'],
            folded=p.metrics(y, fold_pred)['accuracy'],
            agree=float((main_pred == aux_pred).mean() * 100.0),
        )


def _load_baseline_cell(frozen, pair, ds):
    t_name, s_name = pair.split('_')
    subjects = list(range(p.DATASETS[ds]))
    seeds = list(p.SEEDS)
    out = {k: {} for k in ('teacher_ce', 'student_ce', 'direct', 'aux_folded', 'wcc_folded', 'wcc_main', 'wcc_aux', 'wcc_agree')}
    for s in subjects:
        for z in seeds:
            k = p.ref_key(pair, ds, s, z)
            refs = frozen['references'][k]['ce']
            for role, name in (('teacher_ce', t_name), ('student_ce', s_name)):
                _, y, pred = p.prediction(refs[name]['path'], name)
                out[role][(z, s)] = p.metrics(y, pred)['accuracy']
            bl = frozen['baselines'][k]
            d_m = _baseline_heads_from_npz(bl['direct_fc_kd_gated']['path'], s_name, 'direct_fc_kd_gated')
            a_m = _baseline_heads_from_npz(bl['aux_fc_kd_folded']['path'], s_name, 'aux_fc_kd_folded')
            w_m = _baseline_heads_from_npz(bl['wcc_no_cam_folded']['path'], s_name, 'wcc_no_cam_folded')
            out['direct'][(z, s)] = d_m['folded']
            out['aux_folded'][(z, s)] = a_m['folded']
            out['wcc_folded'][(z, s)] = w_m['folded']
            out['wcc_main'][(z, s)] = w_m['main']
            out['wcc_aux'][(z, s)] = w_m['aux']
            out['wcc_agree'][(z, s)] = w_m['agree']
    return out


def _load_pilot_cell(frozen, pair, ds, arm='cg_wcc_folded'):
    s_name = pair.split('_')[1]
    subjects = list(range(p.DATASETS[ds]))
    seeds = list(p.SEEDS)
    docs = {}
    for s in subjects:
        for z in seeds:
            spec = p.job(pair, ds, arm, s, z)
            if not p.validate_job(frozen, spec):
                continue
            docs[(z, s)] = p.read(p.folder(spec) / 'evaluation.json')
    complete = len(docs) == len(subjects) * len(seeds)
    if not complete:
        return dict(complete=False, completed=len(docs), total=len(subjects) * len(seeds))

    acc_main = {k: d['models'][s_name]['accuracy'] for k, d in docs.items()}
    acc_aux = {k: d['models'][s_name]['aux']['accuracy'] for k, d in docs.items()}
    acc_wcc_b = {k: d['models'][s_name]['wcc_branch']['accuracy'] for k, d in docs.items()}
    acc_tri_b = {k: d['models'][s_name]['trial_branch']['accuracy'] for k, d in docs.items()}
    acc_folded = {k: d['models'][s_name]['folded']['accuracy'] for k, d in docs.items()}
    bacc_folded = {k: d['models'][s_name]['folded']['balanced_accuracy'] for k, d in docs.items()}
    agree = {k: d['models'][s_name]['agree'] for k, d in docs.items()}

    mech_test = [d['mechanistic']['test'] for d in docs.values()]
    mech_cal = [d['mechanistic']['calibration'] for d in docs.values()]
    ep100 = [d['diagnostics'][-1] for d in docs.values()]
    ep20 = [next(x for x in d['diagnostics'] if x['epoch'] == 20) for d in docs.values()]
    rhos = [d['gate']['rho_dc'] for d in docs.values()]
    gammas = [d['gate']['gamma'] for d in docs.values()]

    return dict(
        complete=True,
        completed=len(docs),
        total=len(subjects) * len(seeds),
        main=_cell_seed_mean(acc_main, subjects, seeds),
        aux=_cell_seed_mean(acc_aux, subjects, seeds),
        wcc_branch=_cell_seed_mean(acc_wcc_b, subjects, seeds),
        trial_branch=_cell_seed_mean(acc_tri_b, subjects, seeds),
        folded=_cell_seed_mean(acc_folded, subjects, seeds),
        folded_bacc=_cell_seed_mean(bacc_folded, subjects, seeds),
        agree=_cell_seed_mean(agree, subjects, seeds),
        folded_by_subject=_subject_means(acc_folded, subjects, seeds),
        rho_dc_mean=float(np.mean(rhos)),
        rho_dc_range=[float(np.min(rhos)), float(np.max(rhos))],
        gamma_mean=float(np.mean(gammas)),
        gamma_range=[float(np.min(gammas)), float(np.max(gammas))],
        max_folding_logit_diff=max(d['reparameterization']['max_abs_logit_diff'] for d in docs.values()),
        total_folding_pred_diff=sum(d['reparameterization']['differing_predictions'] for d in docs.values()),
        mechanistic=dict(
            grad_cosine_ep20=_mean_nonnull([x.get('grad_cosine') for x in ep20]),
            grad_cosine_ep100=_mean_nonnull([x.get('grad_cosine') for x in ep100]),
            weight_cosine=_mean_nonnull([m.get('weight_cosine') for m in mech_test]),
            rms_ratio_cal=_mean_nonnull([m.get('rms_ratio') for m in mech_cal]),
            rms_ratio_test=_mean_nonnull([m.get('rms_ratio') for m in mech_test]),
            ece_main=_mean_nonnull([m.get('ece_main') for m in mech_test]),
            ece_aux=_mean_nonnull([m.get('ece_aux') for m in mech_test]),
            ece_folded=_mean_nonnull([m.get('ece_folded') for m in mech_test]),
            main_only_margin_main=_mean_nonnull([m.get('main_only_margin_main') for m in mech_test]),
            main_only_margin_aux=_mean_nonnull([m.get('main_only_margin_aux') for m in mech_test]),
            aux_only_margin_main=_mean_nonnull([m.get('aux_only_margin_main') for m in mech_test]),
            aux_only_margin_aux=_mean_nonnull([m.get('aux_only_margin_aux') for m in mech_test]),
            total_rescued=int(sum(m['rescued_count'] for m in mech_test)),
            total_harmed=int(sum(m['harmed_count'] for m in mech_test)),
            total_net_rescue=int(sum(m['net_rescue_count'] for m in mech_test)),
        ),
    )


def _fmt(v, digits=2):
    return '' if v is None else f'{v:.{digits}f}'


def build_report():
    frozen = p.read(p.ROOT / 'frozen.json')
    parity_status = {
        f'{spec["pair"]}/{spec["dataset"]}': p.validate_job(frozen, spec)
        for spec in p.parity_jobs()
    }

    cells = []
    for pair, ds in p.CASES:
        subjects = list(range(p.DATASETS[ds]))
        seeds = list(p.SEEDS)
        bl = _load_baseline_cell(frozen, pair, ds)
        bl_means = {k: _cell_seed_mean(v, subjects, seeds) for k, v in bl.items()}
        bl_subj = {k: _subject_means(v, subjects, seeds) for k, v in bl.items()}
        ad = _load_pilot_cell(frozen, pair, ds, 'cg_wcc_folded')
        deltas = {}
        if ad['complete']:
            deltas = {
                f'vs_{ref}': _paired_ci(ad['folded_by_subject'], bl_subj[ref])
                for ref in ('student_ce', 'direct', 'aux_folded', 'wcc_folded')
            }
        cells.append(dict(pair=pair, dataset=ds, baselines=bl_means, cg_wcc=ad, deltas=deltas))

    done_cells = [c for c in cells if c['cg_wcc']['complete']]
    matched_means = None
    if done_cells:
        matched_means = dict(
            complete_cells=len(done_cells),
            total_cells=len(cells),
            teacher_ce=float(np.mean([c['baselines']['teacher_ce'] for c in done_cells])),
            student_ce=float(np.mean([c['baselines']['student_ce'] for c in done_cells])),
            direct=float(np.mean([c['baselines']['direct'] for c in done_cells])),
            aux_folded=float(np.mean([c['baselines']['aux_folded'] for c in done_cells])),
            wcc_folded=float(np.mean([c['baselines']['wcc_folded'] for c in done_cells])),
            cg_wcc_folded=float(np.mean([c['cg_wcc']['folded'] for c in done_cells])),
        )

    summary = dict(
        experiment='cg_wcc_pilot_v1',
        decision=p.DECISION,
        parity=parity_status,
        matched_means=matched_means,
        cells=cells,
    )
    summary_path = require_report_output(p.REPORT / 'summary.json')
    md_path = require_report_output(p.REPORT / 'report.md')
    f.write_json(summary_path, summary)

    lines = [
        '# V2 Coherence-Gated WCC (`CG-WCC`) 6-Cell Universal Pilot',
        '',
        p.DECISION,
        '',
        'Zero-KD CE Parity Gate: ' + ', '.join(f'{k}={"PASS" if v else "PENDING"}' for k, v in parity_status.items()),
        '',
        '## Accuracy (%) — Equal Subject Mean within Seed, Mean over Seeds 666/667/668',
        '',
        '| Cell | Teacher CE | Student CE | Direct | Aux-FC Folded | WCC Folded | CG-WCC (Main / Aux / **Folded**) | rho_DC (gamma) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in cells:
        b = c['baselines']
        ad = c['cg_wcc']
        label = f'{c["pair"]} / {c["dataset"]}'
        if not ad['complete']:
            cg_str = f'({ad["completed"]}/{ad["total"]})'
            gate_str = ''
        else:
            cg_str = f'{ad["main"]:.2f} / {ad["aux"]:.2f} / **{ad["folded"]:.2f}**'
            gate_str = f'{ad["rho_dc_mean"]:.3f} ({ad["gamma_mean"]:.2f})'
        lines.append(
            f'| {label} | {b["teacher_ce"]:.2f} | {b["student_ce"]:.2f} | {b["direct"]:.2f} | '
            f'{b["aux_folded"]:.2f} | {b["wcc_folded"]:.2f} | {cg_str} | {gate_str} |'
        )
    if matched_means:
        m = matched_means
        lines.append(
            f'| **Matched Mean ({m["complete_cells"]}/{m["total_cells"]})** | '
            f'{m["teacher_ce"]:.2f} | {m["student_ce"]:.2f} | {m["direct"]:.2f} | '
            f'{m["aux_folded"]:.2f} | {m["wcc_folded"]:.2f} | **{m["cg_wcc_folded"]:.2f}** | — |'
        )

    lines += [
        '',
        '## Paired Subject Deltas (pp, 95% two-sided t-CI, pos/zero/neg)',
        '',
        '| Cell | vs Student CE | vs Direct | vs Aux-FC Folded | vs WCC no_cam Folded |',
        '|---|---|---|---|---|',
    ]
    for c in cells:
        if not c['deltas']:
            continue
        def _ci_str(d):
            return f'{d["delta"]:+.2f} [{d["ci_low"]:+.2f}, {d["ci_high"]:+.2f}] ({d["pos"]}/{d["zero"]}/{d["neg"]})'
        ds_map = c['deltas']
        lines.append(
            f'| {c["pair"]} / {c["dataset"]} | {_ci_str(ds_map["vs_student_ce"])} | '
            f'{_ci_str(ds_map["vs_direct"])} | {_ci_str(ds_map["vs_aux_folded"])} | '
            f'{_ci_str(ds_map["vs_wcc_folded"])} |'
        )

    lines += [
        '',
        '## Mechanistic Verification (Cell Means)',
        '',
        '| Cell | rho_DC | gamma | agree% | grad_cos(20/100) | w_cos | rms(cal/test) | ECE(M/A/F) | X M_only(M/A) | X A_only(M/A) | NetRescue | MaxFoldDiff |',
        '|---|---:|---:|---:|---|---:|---|---|---|---|---|---|',
    ]
    for c in cells:
        ad = c['cg_wcc']
        if not ad['complete']:
            continue
        m = ad['mechanistic']
        lines.append(
            f'| {c["pair"]} / {c["dataset"]} | {ad["rho_dc_mean"]:.3f} | {ad["gamma_mean"]:.2f} | '
            f'{ad["agree"]:.1f} | {_fmt(m["grad_cosine_ep20"], 3)}/{_fmt(m["grad_cosine_ep100"], 3)} | '
            f'{_fmt(m["weight_cosine"], 3)} | {_fmt(m["rms_ratio_cal"], 2)}/{_fmt(m["rms_ratio_test"], 2)} | '
            f'{_fmt(m["ece_main"], 3)}/{_fmt(m["ece_aux"], 3)}/{_fmt(m["ece_folded"], 3)} | '
            f'{_fmt(m["main_only_margin_main"], 2)}/{_fmt(m["main_only_margin_aux"], 2)} | '
            f'{_fmt(m["aux_only_margin_main"], 2)}/{_fmt(m["aux_only_margin_aux"], 2)} | '
            f'{m["total_net_rescue"]:+d} ({m["total_rescued"]}-{m["total_harmed"]}) | '
            f'{ad["max_folding_logit_diff"]:.2e} (diff={ad["total_folding_pred_diff"]}) |'
        )

    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    build_report()
