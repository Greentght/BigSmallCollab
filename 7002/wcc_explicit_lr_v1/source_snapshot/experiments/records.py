"""Run identities, append-only artifacts and coverage-aware reporting."""

from __future__ import annotations

import collections
import json
import os
import re
import subprocess
from pathlib import Path

from experiments.storage import (
    REPORTS_ROOT,
    RESULTS_ROOT,
    require_external_output,
    require_report_output,
)

from .registry import MI, ROOT, digest, file_sha, require

ARTIFACTS = require_external_output(RESULTS_ROOT)
REPORTS = require_report_output(REPORTS_ROOT / "index.md").parent


def serialize(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=serialize
    )
    with path.open("x") as f:
        f.write(data + "\n")


def identity():
    paths = [ROOT / "config.py"]
    for folder in ("experiments", "collab", "data", "models", "eval"):
        paths.extend((ROOT / folder).rglob("*.py"))
    for folder in ("models", "datasets", "protocols"):
        paths.extend((ROOT / "configs" / folder).rglob("*.yaml"))
    files = {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(paths) if p.is_file()}
    source_sha = digest(files)
    for p in sorted((ROOT / "configs/final").glob("*.yaml")):
        files[str(p.relative_to(ROOT))] = file_sha(p)
    files["configs/verified.csv"] = file_sha(ROOT / "configs/verified.csv")
    files["configs/wcc_p_recipes.csv"] = file_sha(ROOT / "configs/wcc_p_recipes.csv")
    head = None
    if (ROOT / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return dict(
        git_head=head,
        files=files,
        source_sha256=source_sha,
        archive_sha256=digest(files),
    )


def summarize(rows):
    import statistics

    groups = collections.defaultdict(dict)
    for row in rows:
        method, mode = row["method"], row.get("fusion_mode")
        row = dict(row, method=method, fusion_mode=mode or "")
        for head, score in row["metrics"].items():
            key = tuple(
                row[x]
                for x in (
                    "method",
                    "dataset",
                    "key",
                    "arm",
                    "fusion_mode",
                    "metric",
                    "config_sha256",
                    "runtime_sha256",
                )
            ) + (head,)
            unit = row["subject"], row["seed"]
            old = groups[key].get(unit)
            if old is not None:
                require(
                    old["prediction_sha256"] == row["prediction_sha256"]
                    and old["metrics"] == row["metrics"]
                    and old["data_sha256"] == row["data_sha256"],
                    f"conflicting repetition {unit} in {key}",
                )
            groups[key][unit] = row
    for key, items in sorted(groups.items()):
        first = next(iter(items.values()))
        needed = first["subjects"] * len(first["seeds"])
        means = [
            statistics.mean(v["metrics"][key[-1]] for (s, z), v in items.items() if z == seed)
            for seed in first["seeds"]
            if any(z == seed for _, z in items)
        ]
        yield dict(
            zip(
                (
                    "method",
                    "dataset",
                    "key",
                    "arm",
                    "fusion_mode",
                    "metric",
                    "config_sha256",
                    "runtime_sha256",
                    "head",
                ),
                key,
            ),
            completed=len(items),
            expected=needed,
            mean_pct=statistics.mean(means) if len(items) == needed else None,
        )


def report():
    rows = [json.loads(f.read_text()) for f in sorted((REPORTS / "runs").glob("*.json"))]
    return list(summarize(rows))


def measure(task, outputs, folder):
    import numpy as np
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    from .mi import array_sha

    y = np.asarray(task.split["y_test"]).reshape(-1)
    score = accuracy_score if task.d in MI else balanced_accuracy_score
    metrics = {}
    arrays = {"y": y, "trial_uid": np.asarray(task.trace["test_uids"], dtype=str)}
    for key, v in outputs.items():
        a = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        require(
            a.shape == (len(y), task.classes) and np.isfinite(a).all(), "invalid prediction matrix"
        )
        arrays[key] = a
        metrics[key] = float(score(y, a.argmax(1)) * 100.0)
    np.savez_compressed(folder / "predictions.npz", **arrays)
    return metrics, digest({k: array_sha(v) for k, v in arrays.items()})


def verify(first, second):
    def read(run):
        require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,99}", run), "invalid run id")
        folder = ARTIFACTS / "runs" / run
        out = json.loads((folder / "completed.json").read_text())
        import numpy as np

        from .mi import array_sha

        with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
            require(
                digest({k: array_sha(arrays[k]) for k in arrays.files}) == out["prediction_sha256"],
                "prediction file mismatch",
            )
        return out, json.loads((folder / "trace.json").read_text())

    a, ta = read(first)
    b, tb = read(second)
    keys = (
        "config_sha256",
        "subject",
        "seed",
        "runtime_sha256",
        "data_sha256",
        "prediction_sha256",
        "metrics",
    )
    differences = [k for k in keys if a[k] != b[k]]
    for k in ta.keys() | tb.keys():
        if ta.get(k) != tb.get(k):
            differences.append("trace." + k)
    return dict(matches=not differences, differences=differences)


def archive_sources(code):
    """One source-only archive per working-tree fingerprint, including untracked modules."""
    from tempfile import NamedTemporaryFile
    from zipfile import ZIP_DEFLATED, ZipFile

    path = ARTIFACTS / "source_snapshots" / (code["archive_sha256"] + ".zip")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        return
    with NamedTemporaryFile(dir=path.parent) as temp:
        with ZipFile(temp, "w", ZIP_DEFLATED) as z:
            for name, sha in code["files"].items():
                from hashlib import sha256

                data = (ROOT / name).read_bytes()
                require(sha256(data).hexdigest() == sha, "source changed before launch")
                z.writestr(name, data)
        temp.flush()
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass
