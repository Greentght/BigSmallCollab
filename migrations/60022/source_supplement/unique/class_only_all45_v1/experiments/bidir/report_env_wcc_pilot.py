"""Report builder for 6-cell Route B Envelope-WCC pilot."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy import stats

from experiments.bidir import env_wcc_pilot_protocol as p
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
            return dict(main=main_acc, aux=None, folded=main_acc)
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
        )


def _load_baseline_cell(frozen, pair, ds):
    t_name, s_name = pair.split('_')
    subjects = list(range(p.DATASETS[ds]))
    seeds = list(p.SEEDS)
    out = {k: {} for k in ('teacher_ce', 'student_ce', 'direct', 'aux_folded', 'wcc_folded', 'wcc_main', 'wcc_aux')}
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
    return out


def _load_pilot_cell(frozen, pair, ds):
    s_name = pair.split('_')[1]
    subjects = list(range(p.DATASETS[ds]))
    seeds = list(p.SEEDS)
    docs = {}
    for s in subjects:
        for z in seeds:
            spec = p.job(pair, ds, 'env_wcc', s, z)
            if not p.validate_job(frozen, spec):
                continue
            docs[(z, s)] = p.read(p.folder(spec) / 'evaluation.json')
    complete = len(docs) == len(subjects) * len(seeds)
    if not complete:
        return dict(complete=False, completed=len(docs), total=len(subjects) * len(seeds))

    acc_main = {k: d['models'][s_name]['accuracy'] for k, d in docs.items()}
    acc_env = {k: d['models'][s_name]['env']['accuracy'] for k, d in docs.items()}
    acc_dual = {k: d['models'][s_name]['dual']['accuracy'] for k, d in docs.items()}
    acc_cal_dual = {k: d['models'][s_name]['cal_dual']['accuracy'] for k, d in docs.items()}
    agree = {k: d['models'][s_name]['agree'] for k, d in docs.items()}

    mech_test = [d['mechanistic']['test'] for d in docs.values()]
    mech_cal = [d['mechanistic']['calibration'] for d in docs.values()]
    ep100 = [d['diagnostics'][-1] for d in docs.values()]
    ep20 = [next(x for x in d['diagnostics'] if x['epoch'] == 20) for d in docs.values()]
    sample_arch = next(iter(docs.values()))['architecture']

    return dict(
        complete=True,
        completed=len(docs),
        total=len(subjects) * len(seeds),
        main=_cell_seed_mean(acc_main, subjects, seeds),
        env=_cell_seed_mean(acc_env, subjects, seeds),
        dual=_cell_seed_mean(acc_dual, subjects, seeds),
        cal_dual=_cell_seed_mean(acc_cal_dual, subjects, seeds),
        agree=_cell_seed_mean(agree, subjects, seeds),
        main_by_subject=_subject_means(acc_main, subjects, seeds),
        dual_by_subject=_subject_means(acc_dual, subjects, seeds),
        cal_dual_by_subject=_subject_means(acc_cal_dual, subjects, seeds),
        bypass_params=int(sample_arch['auxiliary_parameters']),
        bypass_overhead_pct=float(sample_arch['bypass_param_overhead_percent']),
        mechanistic=dict(
            grad_cosine_ep20=_mean_nonnull([x.get('grad_cosine') for x in ep20]),
            grad_cosine_ep100=_mean_nonnull([x.get('grad_cosine') for x in ep100]),
            shuffle_gap_ep100=_mean_nonnull([
                (x['shuffled_loss'] - x['real_loss'])
                if (x.get('shuffled_loss') is not None and x.get('real_loss') is not None) else None
                for x in ep100
            ]),
            rms_ratio_cal=_mean_nonnull([m.get('rms_ratio') for m in mech_cal]),
            rms_ratio_test=_mean_nonnull([m.get('rms_ratio') for m in mech_test]),
            beta_scale=_mean_nonnull([m.get('beta_scale') for m in mech_test]),
            ece_main=_mean_nonnull([m.get('ece_main') for m in mech_test]),
            ece_env=_mean_nonnull([m.get('ece_env') for m in mech_test]),
            ece_dual=_mean_nonnull([m.get('ece_dual') for m in mech_test]),
            ece_cal_dual=_mean_nonnull([m.get('ece_cal_dual') for m in mech_test]),
            main_only_m=_mean_nonnull([m.get('main_only_margin_main') for m in mech_test]),
            main_only_e=_mean_nonnull([m.get('main_only_margin_env') for m in mech_test]),
            env_only_m=_mean_nonnull([m.get('env_only_margin_main') for m in mech_test]),
            env_only_e=_mean_nonnull([m.get('env_only_margin_env') for m in mech_test]),
            dual_net_rescue=int(sum(m['dual_net_rescue'] for m in mech_test)),
            cal_dual_net_rescue=int(sum(m['cal_dual_net_rescue'] for m in mech_test)),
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
        ad = _load_pilot_cell(frozen, pair, ds)
        deltas = {}
        if ad['complete']:
            for mode_name, subj_map in (
                ('main_only', ad['main_by_subject']),
                ('dual', ad['dual_by_subject']),
                ('cal_dual', ad['cal_dual_by_subject']),
            ):
                deltas[mode_name] = {
                    f'vs_{ref}': _paired_ci(subj_map, bl_subj[ref])
                    for ref in ('student_ce', 'direct', 'aux_folded', 'wcc_folded')
                }
        cells.append(dict(pair=pair, dataset=ds, baselines=bl_means, env_wcc=ad, deltas=deltas))

    done_cells = [c for c in cells if c['env_wcc']['complete']]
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
            env_main=float(np.mean([c['env_wcc']['main'] for c in done_cells])),
            env_head=float(np.mean([c['env_wcc']['env'] for c in done_cells])),
            env_dual=float(np.mean([c['env_wcc']['dual'] for c in done_cells])),
            env_cal_dual=float(np.mean([c['env_wcc']['cal_dual'] for c in done_cells])),
        )

    summary = dict(
        experiment='env_wcc_pilot_v1',
        decision=p.DECISION,
        parity=parity_status,
        matched_means=matched_means,
        cells=cells,
    )
    summary_path = require_report_output(p.REPORT / 'summary.json')
    md_path = require_report_output(p.REPORT / 'report.md')
    f.write_json(summary_path, summary)

    lines = [
        '# Route B: Envelope-WCC 6-Cell Universal Pilot',
        '',
        p.DECISION,
        '',
        'Zero-KD CE Parity Gate: ' + ', '.join(f'{k}={"PASS" if v else "PENDING"}' for k, v in parity_status.items()),
        '',
        '## Accuracy (%) — Equal Subject Mean within Seed, Mean over Seeds 666/667/668',
        '',
        '| Cell | Teacher CE | Student CE | Direct | Aux-FC Folded | WCC Folded (s_cam) | Env-WCC Main (0-overhead) | s_env | **Dual (0.5/0.5)** | **Cal-Dual (beta)** | Bypass Params |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in cells:
        b = c['baselines']
        ad = c['env_wcc']
        label = f'{c["pair"]} / {c["dataset"]}'
        if not ad['complete']:
            lines.append(
                f'| {label} | {b["teacher_ce"]:.2f} | {b["student_ce"]:.2f} | {b["direct"]:.2f} | '
                f'{b["aux_folded"]:.2f} | {b["wcc_folded"]:.2f} ({b["wcc_aux"]:.2f}) | ({ad["completed"]}/{ad["total"]}) | | | | |'
            )
        else:
            lines.append(
                f'| {label} | {b["teacher_ce"]:.2f} | {b["student_ce"]:.2f} | {b["direct"]:.2f} | '
                f'{b["aux_folded"]:.2f} | {b["wcc_folded"]:.2f} ({b["wcc_aux"]:.2f}) | '
                f'{ad["main"]:.2f} | {ad["env"]:.2f} | **{ad["dual"]:.2f}** | **{ad["cal_dual"]:.2f}** | '
                f'+{ad["bypass_params"]} ({ad["bypass_overhead_pct"]:.2f}%) |'
            )
    if matched_means:
        m = matched_means
        lines.append(
            f'| **Matched Mean ({m["complete_cells"]}/{m["total_cells"]})** | '
            f'{m["teacher_ce"]:.2f} | {m["student_ce"]:.2f} | {m["direct"]:.2f} | '
            f'{m["aux_folded"]:.2f} | {m["wcc_folded"]:.2f} | '
            f'{m["env_main"]:.2f} | {m["env_head"]:.2f} | **{m["env_dual"]:.2f}** | **{m["env_cal_dual"]:.2f}** | — |'
        )

    lines += [
        '',
        '## Paired Subject Deltas — Dual & Cal-Dual (pp, 95% two-sided t-CI, pos/zero/neg)',
        '',
        '| Cell | Mode | vs Student CE | vs Direct | vs Aux-FC Folded | vs WCC no_cam Folded |',
        '|---|---|---|---|---|---|',
    ]
    for c in cells:
        if not c['deltas']:
            continue
        def _ci_str(d):
            return f'{d["delta"]:+.2f} [{d["ci_low"]:+.2f}, {d["ci_high"]:+.2f}] ({d["pos"]}/{d["zero"]}/{d["neg"]})'
        for mode_name in ('main_only', 'dual', 'cal_dual'):
            ds_map = c['deltas'][mode_name]
            lines.append(
                f'| {c["pair"]} / {c["dataset"]} | {mode_name} | {_ci_str(ds_map["vs_student_ce"])} | '
                f'{_ci_str(ds_map["vs_direct"])} | {_ci_str(ds_map["vs_aux_folded"])} | '
                f'{_ci_str(ds_map["vs_wcc_folded"])} |'
            )

    lines += [
        '',
        '## Mechanistic Verification (Cell Means)',
        '',
        '| Cell | agree% | grad_cos(20/100) | shuf_gap | rms(cal/test) | beta | ECE(M/E/D/CD) | X M_only(M/E) | X E_only(M/E) | NetRescue(D/CD) |',
        '|---|---:|---|---:|---|---:|---|---|---|---|',
    ]
    for c in cells:
        ad = c['env_wcc']
        if not ad['complete']:
            continue
        m = ad['mechanistic']
        lines.append(
            f'| {c["pair"]} / {c["dataset"]} | {ad["agree"]:.1f} | '
            f'{_fmt(m["grad_cosine_ep20"], 3)}/{_fmt(m["grad_cosine_ep100"], 3)} | '
            f'{_fmt(m["shuffle_gap_ep100"], 2)} | '
            f'{_fmt(m["rms_ratio_cal"], 2)}/{_fmt(m["rms_ratio_test"], 2)} | {_fmt(m["beta_scale"], 2)} | '
            f'{_fmt(m["ece_main"], 3)}/{_fmt(m["ece_env"], 3)}/{_fmt(m["ece_dual"], 3)}/{_fmt(m["ece_cal_dual"], 3)} | '
            f'{_fmt(m["main_only_m"], 2)}/{_fmt(m["main_only_e"], 2)} | '
            f'{_fmt(m["env_only_m"], 2)}/{_fmt(m["env_only_e"], 2)} | '
            f'{m["dual_net_rescue"]:+d}/{m["cal_dual_net_rescue"]:+d} |'
        )

    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    build_report()
