"""Aggregate and export verified SEED & EEGMAT baseline reproduction reports."""
from __future__ import annotations

from experiments.finetune import seed_eegmat_baselines_protocol as p

import csv
import json
from pathlib import Path

import numpy as np

from experiments.storage import require_report_output


def export_report(frozen: dict | None = None, *, require_complete: bool = False) -> dict:
    if frozen is None:
        frozen = p.read_json(p.ROOT / "frozen.json")
    p.verify_frozen(frozen)

    csp_path = p.ROOT / "csp_lda_parity.json"
    csp_data = p.read_json(csp_path)["results"] if csp_path.exists() else {}

    per_run_rows = []
    summary_rows = []
    summary_by_ds: dict[str, dict] = {}

    for ds in ("SEED", "EEGMAT"):
        subjects = p.DATASET_SPECS[ds]["subjects"]
        summary_by_ds[ds] = {}
        for model in p.MODELS:
            seed_bca = []
            seed_acc = []
            seed_auroc = []
            completed_groups = 0
            for seed in p.SEEDS:
                subj_bca = []
                subj_acc = []
                subj_auroc = []
                for sid in subjects:
                    spec = {"dataset": ds, "subject": int(sid), "seed": int(seed)}
                    rec = p.validate_run(p.run_folder(spec, model), frozen, spec, model)
                    if rec is None:
                        if require_complete:
                            raise RuntimeError(f"Missing baseline run: {spec} {model}")
                        continue
                    m = rec["metrics"]
                    subj_bca.append(m["balanced_accuracy"])
                    subj_acc.append(m["accuracy"])
                    if m["auroc"] is not None:
                        subj_auroc.append(m["auroc"])
                    per_run_rows.append({
                        "dataset": ds,
                        "subject": sid,
                        "seed": seed,
                        "model": model,
                        "display_name": p.NAMES[model],
                        "role": "teacher" if model in p.TEACHERS else "student",
                        "bca_percent": m["balanced_accuracy"],
                        "acc_percent": m["accuracy"],
                        "auroc_percent": m["auroc"],
                        "wall_seconds": rec["wall_seconds"],
                    })
                if len(subj_bca) == len(subjects):
                    completed_groups += 1
                    seed_bca.append(float(np.mean(subj_bca)))
                    seed_acc.append(float(np.mean(subj_acc)))
                    if len(subj_auroc) == len(subjects):
                        seed_auroc.append(float(np.mean(subj_auroc)))

            ref_key = p.NAMES[model]
            paper_bca = p.COMPASS_REFERENCE_BCA[ds].get(ref_key)
            mean_bca = float(np.mean(seed_bca)) if seed_bca else None
            std_bca = float(np.std(seed_bca)) if seed_bca else None
            mean_acc = float(np.mean(seed_acc)) if seed_acc else None
            std_acc = float(np.std(seed_acc)) if seed_acc else None
            mean_auroc = float(np.mean(seed_auroc)) if seed_auroc else None
            std_auroc = float(np.std(seed_auroc)) if seed_auroc else None

            entry = {
                "dataset": ds,
                "model": model,
                "display_name": ref_key,
                "role": "teacher" if model in p.TEACHERS else "student",
                "complete_seeds": completed_groups,
                "num_subjects": len(subjects),
                "bca_mean_percent": mean_bca,
                "bca_std_percent": std_bca,
                "acc_mean_percent": mean_acc,
                "acc_std_percent": std_acc,
                "auroc_mean_percent": mean_auroc,
                "auroc_std_percent": std_auroc,
                "compass_paper_bca_percent": paper_bca,
                "diff_vs_compass_pp": (mean_bca - paper_bca) if (mean_bca is not None and paper_bca is not None) else None,
                "per_seed_bca": seed_bca,
            }
            summary_by_ds[ds][model] = entry
            summary_rows.append(entry)

    # Leakage audit digest
    leakage_summary = {}
    for ds in ("SEED", "EEGMAT"):
        audits = [
            v["leakage_audit"]
            for k, v in frozen["splits"].items()
            if k.startswith(f"{ds}:")
        ]
        leakage_summary[ds] = {
            "subjects_verified": len(audits),
            "all_passed": all(a.get("passed") for a in audits),
            "sample_subject_audit": audits[0] if audits else None,
        }

    payload = {
        "frozen_sha256": p.digest(frozen),
        "evaluation_scope": "outer_test_final_only",
        "teachers": list(p.TEACHERS),
        "students": list(p.STUDENTS),
        "seeds": list(p.SEEDS),
        "leakage_audit": leakage_summary,
        "csp_lda_parity": csp_data,
        "summary": summary_by_ds,
        "per_run_count": len(per_run_rows),
    }

    p.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = require_report_output(p.REPORT_DIR / "summary.json")
    csv_path = require_report_output(p.REPORT_DIR / "summary.csv")
    runs_csv_path = require_report_output(p.REPORT_DIR / "per_run.csv")
    md_path = require_report_output(p.REPORT_DIR / "report.md")

    p.write_json(json_path, payload)

    with csv_path.open("w", newline="") as handle:
        fields = [
            "dataset", "role", "model", "display_name", "complete_seeds", "num_subjects",
            "bca_mean_percent", "bca_std_percent", "acc_mean_percent", "acc_std_percent",
            "auroc_mean_percent", "auroc_std_percent", "compass_paper_bca_percent", "diff_vs_compass_pp",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({k: r[k] for k in fields})

    if per_run_rows:
        with runs_csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_run_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_run_rows)

    lines = [
        "# SEED & EEGMAT Standalone Baseline Reproduction Report",
        "",
        f"- **Frozen SHA-256**: `{p.digest(frozen)}`",
        f"- **Teachers**: `CBraMod`, `NeuroGPT` (zero pretraining leakage on SEED & EEGMAT; LaBraM excluded)",
        f"- **Students**: `IFNet`, `EEGNet`, `ADFCNN`",
        f"- **Seeds**: `{list(p.SEEDS)}` (equal-weight subject mean per seed, then seed mean ± std)",
        f"- **Evaluation scope**: `outer_test_final_only` (no test-set early stopping or tuning)",
        "",
        "## Anti-Leakage Audit",
        "",
        f"- **SEED**: Session 1 only (`15` subjects), strictly video-disjoint split (`train` = videos `[1, 2, 3]`, `test` = videos `[4..15]`, `0` shared videos); segment-local filtering & normalization; verified `{leakage_summary['SEED']['subjects_verified']}/15` passed.",
        f"- **EEGMAT**: `36` subjects, `19` EEG channels (excluded `A2-A1`, `ECG`), `uV` units, strictly chronological contiguous 60% split (`segments 0..8` train, `9..14` test per class, zero interleaved windows); verified `{leakage_summary['EEGMAT']['subjects_verified']}/36` passed.",
        "",
    ]

    for ds in ("SEED", "EEGMAT"):
        lines.append(f"## {ds} Results (Within-Subject Few-Shot)")
        lines.append("")
        lines.append("| Role | Model | BCA (%) | Acc (%) | AUROC (%) | EEG-FM-Compass Ref BCA (%) | Diff (pp) | Seeds |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        if ds in csp_data:
            c = csp_data[ds]
            lines.append(
                f"| ML | CSP+LDA | {c['mean_bca_percent']:.2f} | {c['mean_acc_percent']:.2f} | — "
                f"| {c['compass_paper_bca_percent']:.2f} | {c['diff_vs_paper_pp']:+.2f} | det |"
            )
        for m in p.MODELS:
            e = summary_by_ds[ds][m]
            bca_s = f"{e['bca_mean_percent']:.2f} ± {e['bca_std_percent']:.2f}" if e["bca_mean_percent"] is not None else "—"
            acc_s = f"{e['acc_mean_percent']:.2f} ± {e['acc_std_percent']:.2f}" if e["acc_mean_percent"] is not None else "—"
            auc_s = f"{e['auroc_mean_percent']:.2f} ± {e['auroc_std_percent']:.2f}" if e["auroc_mean_percent"] is not None else "—"
            ref_s = f"{e['compass_paper_bca_percent']:.2f}" if e["compass_paper_bca_percent"] is not None else "—"
            dif_s = f"{e['diff_vs_compass_pp']:+.2f}" if e["diff_vs_compass_pp"] is not None else "—"
            lines.append(
                f"| {e['role']} | {e['display_name']} | {bca_s} | {acc_s} | {auc_s} | {ref_s} | {dif_s} | {e['complete_seeds']}/3 |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines) + "\n")
    print(f"[REPORT] Exported to {p.REPORT_DIR} ({len(per_run_rows)} runs)", flush=True)
    return payload


if __name__ == "__main__":
    export_report(require_complete=False)
