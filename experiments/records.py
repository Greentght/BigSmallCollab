"""Run identities, append-only artifacts and coverage-aware reporting."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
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
RUN_RECORD_SCHEMA = "bsc.run_record.v1"
RUN_ARTIFACTS = (
    "plan.json", "sources.json", "runtime.json", "split.json", "trace.json",
    "predictions.npz", "completed.json", "failure.json",
)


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


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _status_counts(status):
    staged = unstaged = untracked = 0
    records = status.split(b"\0")
    index = 0
    while index < len(records):
        record = records[index]
        index += 1
        if not record:
            continue
        code = record[:2]
        if code == b"??":
            untracked += 1
            continue
        if len(code) == 2:
            staged += code[:1] != b" "
            unstaged += code[1:] != b" "
            if b"R" in code or b"C" in code:
                index += 1
    return {
        "staged_count": int(staged),
        "unstaged_count": int(unstaged),
        "untracked_count": int(untracked),
    }


def git_identity(root=ROOT):
    """Capture Git state without failing a run when Git is unavailable."""
    configured = os.environ.get("BSC_GIT_EXECUTABLE")
    executable = shutil.which(configured) if configured else shutil.which("git")
    if executable is None and configured and Path(configured).is_file():
        executable = configured
    base = {
        "available": False,
        "state": "missing",
        "version": None,
        "commit": None,
        "branch": None,
        "detached": None,
        "dirty": None,
        "staged_count": None,
        "unstaged_count": None,
        "untracked_count": None,
        "status_sha256": None,
    }
    if not executable or (configured and not Path(executable).is_file()):
        return base

    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"

    def command(*args):
        return subprocess.run(
            [executable, *args],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )

    try:
        version_result = command("--version")
        version = version_result.stdout.decode("utf-8", "replace").strip()
        top_result = command("rev-parse", "--show-toplevel")
    except (OSError, subprocess.TimeoutExpired):
        return dict(base, available=True, state="unavailable")
    if version_result.returncode != 0:
        return dict(base, available=True, state="unavailable")
    if top_result.returncode != 0:
        return dict(base, available=True, state="not_repository_or_unsupported_worktree", version=version)
    try:
        same_root = Path(top_result.stdout.decode().strip()).resolve() == Path(root).resolve()
    except OSError:
        same_root = False
    if not same_root:
        return dict(base, available=True, state="different_repository", version=version)

    try:
        head_result = command("rev-parse", "--verify", "HEAD")
        branch_result = command("symbolic-ref", "--quiet", "--short", "HEAD")
        status_result = command("status", "--porcelain=v1", "-z", "--untracked-files=all")
    except (OSError, subprocess.TimeoutExpired):
        return dict(base, available=True, state="partial", version=version)
    if head_result.returncode != 0:
        return dict(base, available=True, state="head_unavailable", version=version)
    commit = head_result.stdout.decode("ascii", "replace").strip()
    if branch_result.returncode == 0:
        branch = branch_result.stdout.decode("utf-8", "replace").strip() or None
        detached = False
    elif branch_result.returncode == 1:
        branch = None
        detached = True
    else:
        branch = None
        detached = None
    if status_result.returncode != 0:
        return dict(
            base,
            available=True,
            state="status_unavailable",
            version=version,
            commit=commit,
            branch=branch,
            detached=detached,
        )
    counts = _status_counts(status_result.stdout)
    dirty = any(counts.values())
    return dict(
        available=True,
        state="ok",
        version=version,
        commit=commit,
        branch=branch,
        detached=detached,
        dirty=dirty,
        **counts,
        status_sha256=hashlib.sha256(status_result.stdout).hexdigest(),
    )


def _uid_sha256(values):
    return hashlib.sha256(
        json.dumps(list(values), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def protocol_scope(plan):
    protocol = plan["protocol"]
    split = protocol.get("split")
    if split in ("stratified_random_subject_30_70", "ordered_per_class_subject_30_70"):
        scope, few_shot, loso = "within_subject_calibration_test", False, False
    else:
        scope, few_shot, loso = "registry_declared", None, None
    return {"scope": scope, "split": split, "few_shot": few_shot, "loso": loso}


def _teacher_student(plan):
    parts = str(plan["key"]).split("_")
    if len(parts) == 2:
        return {"teacher": parts[0], "student": parts[1]}
    if plan["method"] == "teacher_ce_100":
        return {"teacher": plan["key"], "student": None}
    if plan["method"] == "student_ce":
        return {"teacher": None, "student": plan["key"]}
    return {"teacher": None, "student": None}


def new_run_record(run_id, plan, folder, report_path, started_at, git_state):
    return {
        "schema_version": RUN_RECORD_SCHEMA,
        "run_id": run_id,
        "status": "running",
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "duration_seconds": None,
        "execution": {
            "method": plan["method"],
            "dataset": plan["dataset"],
            "key": plan["key"],
            "subject": plan["subject"],
            "seed": plan["seed"],
            **_teacher_student(plan),
            "protocol": protocol_scope(plan),
        },
        "configuration": {
            "config_sha256": plan["config_sha256"],
            "artifact": "plan.json",
            "resolved_plan": plan,
        },
        "git": git_state,
        "source": None,
        "data": None,
        "runtime": None,
        "output": {
            "directory": str(folder),
            "relative_directory": f"runs/{run_id}",
            "artifact_root_environment_variable": "BSC_ARTIFACT_ROOT",
            "artifact_root_relative": "results",
            "report_path": str(report_path),
            "report_relative_path": f"runs/{run_id}.json",
        },
        "artifacts": {},
        "external_artifacts": {},
    }


def data_record(trace, plan, *, source_directory=None):
    dataset = plan["dataset"]
    if source_directory is None and dataset == "AlexMI":
        source_directory = "AlexMI/wide_fre_band"
    if source_directory is None:
        try:
            import config

            setting = config.load_dataset_config(dataset).get("loso", {}).get("source_directory")
            if isinstance(setting, str):
                source_directory = setting.replace("\\", "/")
        except (ImportError, OSError, ValueError, KeyError):
            source_directory = None
    calibration = trace.get("calibration_uids", [])
    test = trace.get("test_uids", [])
    return {
        "dataset": dataset,
        "source": {
            "root_environment_variable": "BSC_DATA_ROOT",
            "source_directory_config": source_directory,
            "manifest_sha256": trace.get("source"),
        },
        "split": {
            **protocol_scope(plan),
            "calibration_fraction": plan["protocol"].get("calibration_fraction"),
            "test_fraction": plan["protocol"].get("test_fraction"),
            "calibration_trial_count": len(calibration),
            "test_trial_count": len(test),
            "calibration_trial_uid_sha256": _uid_sha256(calibration),
            "test_trial_uid_sha256": _uid_sha256(test),
            "array_sha256": trace.get("arrays"),
        },
    }


def runtime_record(env, device):
    return {
        "artifact": "runtime.json",
        "environment_sha256": digest(env),
        "python": env.get("python"),
        "platform": env.get("platform"),
        "dependencies": env.get("packages"),
        "cuda": env.get("cuda"),
        "cudnn": env.get("cudnn"),
        "device": str(device),
        "gpu": env.get("gpu"),
        "cpu_threads": env.get("cpu_threads"),
        "interop_threads": env.get("interop_threads"),
        "workers": env.get("workers"),
    }


def artifact_manifest(folder):
    result = {}
    for name in RUN_ARTIFACTS:
        path = Path(folder) / name
        if not path.exists():
            continue
        require(path.is_file() and not path.is_symlink(), f"invalid run artifact: {name}")
        result[name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return result


def external_artifact(path):
    value = Path(path)
    if not value.is_file() or value.is_symlink():
        return None
    try:
        relative = value.resolve(strict=False).relative_to(REPORTS.resolve(strict=False)).as_posix()
    except ValueError:
        relative = None
    return {
        "path": str(value),
        "relative_path": relative,
        "sha256": sha256_file(value),
        "bytes": value.stat().st_size,
    }


def _record_bytes(record):
    return (
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=serialize,
        )
        + "\n"
    ).encode("utf-8")


def _atomic_replace(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        temporary = Path(temp.name)
    os.chmod(temporary, 0o600)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_run_record(folder, record, *, create=False):
    folder = Path(folder)
    path = folder / "run_record.json"
    sidecar = folder / "run_record.json.sha256"
    data = _record_bytes(record)
    record_hash = hashlib.sha256(data).hexdigest()
    if create:
        require(not path.exists() and not sidecar.exists(), "run record already exists")
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        side_data = f"{record_hash}  run_record.json\n".encode("ascii")
        fd = os.open(sidecar, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(side_data)
            stream.flush()
            os.fsync(stream.fileno())
        return record_hash

    current = read_run_record(folder, validate_artifacts=False)
    require(current["run_id"] == record["run_id"], "run record ID changed")
    require(current["status"] == "running", "only a running record can be finalized")
    _atomic_replace(path, data)
    _atomic_replace(sidecar, f"{record_hash}  run_record.json\n".encode("ascii"))
    return record_hash


def read_run_record(folder, *, validate_artifacts=True):
    folder = Path(folder)
    path = folder / "run_record.json"
    sidecar = folder / "run_record.json.sha256"
    require(path.is_file() and not path.is_symlink(), "run record file is missing or linked")
    data = path.read_bytes()
    require(
        sidecar.is_file() and not sidecar.is_symlink(),
        "run record checksum sidecar is missing or linked",
    )
    parts = sidecar.read_text(encoding="ascii").split()
    require(
        len(parts) == 2
        and parts[1] == "run_record.json"
        and parts[0] == hashlib.sha256(data).hexdigest(),
        "run record checksum mismatch",
    )
    value = json.loads(data)
    require(value.get("schema_version") == RUN_RECORD_SCHEMA, "unsupported run record schema")
    if validate_artifacts:
        validate_run_record(folder, value)
    return value


def _validate_source_archive(path, files, manifest_sha256):
    from pathlib import PurePosixPath
    from zipfile import BadZipFile, ZipFile

    require(digest(files) == manifest_sha256, "source archive manifest hash mismatch")
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "source archive is missing")
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            require(len(names) == len(set(names)), "duplicate source archive member")
            require(set(names) == set(files), "source archive member set mismatch")
            for entry in entries:
                member = PurePosixPath(entry.filename)
                require(
                    not member.is_absolute() and ".." not in member.parts,
                    "unsafe source archive member",
                )
                require(
                    hashlib.sha256(archive.read(entry)).hexdigest() == files[entry.filename],
                    f"source archive hash mismatch: {entry.filename}",
                )
    except BadZipFile as error:
        raise ValueError("invalid source archive") from error
    return {
        "path": str(path),
        "manifest_sha256": manifest_sha256,
        "sha256": sha256_file(path),
    }


def validate_source_snapshot(sources):
    meta = sources.get("source_archive")
    require(isinstance(meta, dict), "source archive metadata is missing")
    relative = f"source_snapshots/{sources['archive_sha256']}.zip"
    require(meta.get("relative_path") == relative, "source archive relative path mismatch")
    root = (ARTIFACTS / "source_snapshots").resolve(strict=False)
    path = (ARTIFACTS / relative).resolve(strict=False)
    require(path.parent == root, "source archive path is outside source_snapshots")
    result = _validate_source_archive(path, sources["files"], sources["archive_sha256"])
    require(result["sha256"] == meta.get("sha256"), "source ZIP checksum mismatch")
    require(
        result["manifest_sha256"] == meta.get("manifest_sha256"),
        "source archive identity mismatch",
    )
    return result


def validate_run_record(folder, record=None):
    folder = Path(folder)
    record = record or read_run_record(folder, validate_artifacts=False)
    require(record.get("run_id") == folder.name, "run record ID differs from its directory")
    output = record.get("output", {})
    current_folder = (ARTIFACTS / f"runs/{record['run_id']}").resolve(strict=False)
    require(
        folder.resolve(strict=False) == current_folder,
        "run artifact directory differs from the active artifact root",
    )
    require(
        output.get("relative_directory") == f"runs/{record['run_id']}"
        and output.get("artifact_root_environment_variable") == "BSC_ARTIFACT_ROOT"
        and output.get("artifact_root_relative") == "results"
        and output.get("report_relative_path") == f"runs/{record['run_id']}.json",
        "run output relative paths are invalid",
    )
    status = record.get("status")
    require(status in {"running", "succeeded", "failed"}, "invalid run status")
    if status == "running":
        require(record.get("finished_at_utc") is None, "running record has a finish time")
        require(record.get("duration_seconds") is None, "running record has a duration")
    else:
        require(isinstance(record.get("finished_at_utc"), str), "terminal run has no finish time")
        duration = record.get("duration_seconds")
        require(
            isinstance(duration, (int, float)) and math.isfinite(duration) and duration >= 0,
            "terminal run has an invalid duration",
        )
    for name, meta in record.get("artifacts", {}).items():
        require(name in RUN_ARTIFACTS, f"unknown run artifact: {name}")
        path = folder / name
        require(path.is_file() and not path.is_symlink(), f"run artifact is missing: {name}")
        require(sha256_file(path) == meta.get("sha256"), f"run artifact hash mismatch: {name}")
        require(path.stat().st_size == meta.get("bytes"), f"run artifact size mismatch: {name}")
    if status == "succeeded":
        needed = {
            "plan.json", "sources.json", "runtime.json", "split.json",
            "trace.json", "predictions.npz", "completed.json",
        }
        require(needed <= set(record.get("artifacts", {})), "successful run has incomplete artifacts")
        require(
            all(isinstance(record.get(key), dict) for key in ("source", "data", "runtime")),
            "successful run has incomplete provenance",
        )
        require(
            isinstance(record.get("external_artifacts", {}).get("report"), dict),
            "successful run has no linked report artifact",
        )
    if status == "failed":
        require("failure.json" in record.get("artifacts", {}), "failed run has no failure artifact")

    plan_path = folder / "plan.json"
    plan = None
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        require(
            plan.get("config_sha256") == record["configuration"].get("config_sha256"),
            "run record configuration hash mismatch",
        )
        require(
            digest(plan) == digest(record["configuration"].get("resolved_plan")),
            "resolved plan differs from plan.json",
        )
        execution = record.get("execution", {})
        for key in ("method", "dataset", "key", "subject", "seed"):
            require(execution.get(key) == plan.get(key), f"run record {key} differs from plan.json")
    sources_path = folder / "sources.json"
    if sources_path.is_file():
        sources = json.loads(sources_path.read_text(encoding="utf-8"))
        archive = validate_source_snapshot(sources)
        source = record.get("source") or {}
        require(
            source.get("archive_manifest_sha256") == archive["manifest_sha256"],
            "run record source manifest mismatch",
        )
        require(
            source.get("archive_path") == sources["source_archive"].get("path"),
            "run record source path mismatch",
        )
        require(
            source.get("archive_relative_path") == sources["source_archive"].get("relative_path"),
            "run record source relative path mismatch",
        )
        require(source.get("archive_sha256") == archive["sha256"], "run record source ZIP mismatch")

    split_path = folder / "split.json"
    if split_path.is_file() and plan is not None and record.get("data") is not None:
        split = json.loads(split_path.read_text(encoding="utf-8"))
        stored_source_directory = (
            record["data"].get("source", {}).get("source_directory_config")
            if isinstance(record.get("data"), dict)
            else None
        )
        require(
            data_record(split, plan, source_directory=stored_source_directory) == record["data"],
            "run record split/source identity mismatch",
        )

    runtime_path = folder / "runtime.json"
    if runtime_path.is_file() and record.get("runtime") is not None:
        runtime_value = json.loads(runtime_path.read_text(encoding="utf-8"))
        env = {
            key: value for key, value in runtime_value.items()
            if key not in {"device", "scheduling"}
        }
        expected_runtime = runtime_record(env, runtime_value.get("device"))
        recorded_runtime = dict(record["runtime"])
        recorded_runtime.pop("training_runtime_sha256", None)
        require(expected_runtime == recorded_runtime, "run record runtime metadata mismatch")

    external = record.get("external_artifacts", {}).get("report")
    if external:
        recorded_path = Path(external["path"])
        relative = f"runs/{record['run_id']}.json"
        require(recorded_path.is_absolute(), "external report path is not absolute")
        require(external.get("relative_path") == relative, "external report relative path mismatch")
        require(
            recorded_path.name == f"{record['run_id']}.json"
            and recorded_path.parent.name == "runs"
            and recorded_path.parent.parent.name == "results",
            "external report path is outside checkout results/runs",
        )
        require(
            str(recorded_path) == record.get("output", {}).get("report_path"),
            "external report path differs from the recorded output path",
        )
        current_root = REPORTS.resolve(strict=False)
        require(
            REPORTS.name == "results"
            and not REPORTS.is_symlink()
            and current_root == REPORTS
            and (REPORTS.parent / ".git").exists(),
            "current report root is not a real checkout results directory",
        )
        current_path = (REPORTS / relative).resolve(strict=False)
        require(
            current_path == REPORTS / relative
            and not (REPORTS / relative).is_symlink(),
            "current report path traverses a link",
        )
        # The recorded absolute path is provenance only. Read the report from
        # the active checkout's validated relative location so a changed record
        # cannot make verification probe another checkout or private path.
        candidates = [current_path]
        matched_path = None
        for candidate in candidates:
            if candidate.is_file() and not candidate.is_symlink():
                if (
                    sha256_file(candidate) == external.get("sha256")
                    and candidate.stat().st_size == external.get("bytes")
                ):
                    matched_path = candidate
                    break
        require(matched_path is not None, "external report is missing or its hash differs")
        completed_path = folder / "completed.json"
        if status == "succeeded" and completed_path.is_file():
            require(
                json.loads(matched_path.read_text(encoding="utf-8"))
                == json.loads(completed_path.read_text(encoding="utf-8")),
                "external report differs from completed result",
            )
    return record


def identity():
    paths = [ROOT / "config.py"]
    for folder in ("experiments", "collab", "data", "models", "eval"):
        paths.extend((ROOT / folder).rglob("*.py"))
    for folder in ("models", "datasets", "protocols"):
        paths.extend((ROOT / "configs" / folder).rglob("*.yaml"))
    for path in (ROOT / "configs").glob("paper_*/**/*"):
        if path.is_file() and path.suffix in (".yaml", ".csv"):
            paths.append(path)
    files = {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(paths) if p.is_file()}
    source_sha = digest(files)
    for p in sorted((ROOT / "configs/final").glob("*.yaml")):
        files[str(p.relative_to(ROOT))] = file_sha(p)
    files["configs/verified.csv"] = file_sha(ROOT / "configs/verified.csv")
    files["configs/cg_tkd_recipes.csv"] = file_sha(ROOT / "configs/cg_tkd_recipes.csv")
    files["configs/legacy_methods.csv"] = file_sha(ROOT / "configs/legacy_methods.csv")
    # Kept in the identity for backward compatibility with pre-rename plans.
    files["configs/wcc_p_recipes.csv"] = file_sha(ROOT / "configs/wcc_p_recipes.csv")
    git = git_identity()
    return dict(
        git_head=git.get("commit"),
        git=git,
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
        if (folder / "run_record.json").is_file():
            record = read_run_record(folder)
            require(record["status"] == "succeeded", "run provenance is not successful")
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
    """Create or validate one source-only ZIP per working-tree fingerprint."""
    from tempfile import NamedTemporaryFile
    from zipfile import ZIP_DEFLATED, ZipFile

    require(digest(code["files"]) == code["archive_sha256"], "source manifest hash mismatch")
    path = ARTIFACTS / "source_snapshots" / (code["archive_sha256"] + ".zip")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as temp:
            with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
                for name, expected_sha in sorted(code["files"].items()):
                    source = ROOT / name
                    data = source.read_bytes()
                    require(
                        hashlib.sha256(data).hexdigest() == expected_sha,
                        f"source changed before archive creation: {name}",
                    )
                    archive.writestr(name, data)
            temp.flush()
            try:
                os.link(temp.name, path)
            except FileExistsError:
                pass
    checked = _validate_source_archive(path, code["files"], code["archive_sha256"])
    return {
        "path": str(path),
        "relative_path": f"source_snapshots/{code['archive_sha256']}.zip",
        "manifest_sha256": checked["manifest_sha256"],
        "sha256": checked["sha256"],
        "file_count": len(code["files"]),
    }
