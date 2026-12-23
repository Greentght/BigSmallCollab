"""Fixed, isolated sfkd_imbalance_stress_v1; no fitting/selection on eval.

Run with nice -n 10 and mirepnet/bin/python -B. Only this experiment's external
directory and require_report_output-validated reports are writable. Source
artifacts are opened read-only. No checkpoints, caches, or DataLoaders are made.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS",
             "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.stats import t as student_t
from collab.sfkd_deft import (UnlabeledAdapt, center_logits, chronological_split,
                              train_student)
from experiments.storage import (DATA_CACHE_ROOT, RESULTS_ROOT, REPORTS_ROOT,
                                 require_external_output, require_report_output)

EXPERIMENT = "sfkd_imbalance_stress_v1"
CACHE = DATA_CACHE_ROOT / "sfkd_target_split_v1"
TEACHER_ROOT = RESULTS_ROOT / "loso/sfkd_target_split_v1/teachers"
OUT = RESULTS_ROOT / "loso" / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT
PYTHON = "/home/lixinli/anaconda3/envs/mirepnet/bin/python"
DATASETS = ("BNCI2014001", "BNCI2014004")
TEACHERS = ("mirepnet_inductive_ea", "cbramod_vanilla", "cbramod_deft")
SEEDS = (666, 667, 668)
RATIOS = {"50:50": (15, 15), "60:40": (18, 12), "70:30": (21, 9),
          "80:20": (24, 6), "90:10": (27, 3)}
STUDENT_RATIOS = ("50:50", "70:30", "80:20")
MODES = ("raw_teacher_sfkd", "centered_teacher_sfkd")
CORE = ("accuracy", "balanced_accuracy", "class0_recall", "class1_recall",
        "predicted_class0_rate", "predicted_class1_rate")
ROLE = ("majority_recall", "minority_recall", "predicted_minority_rate")
METRICS = CORE + ROLE
RECIPE = dict(epochs=100, batch_size=16, lr=.001, weight_decay=.01,
              optimizer="AdamW", scheduler="epoch_end_CosineAnnealingLR",
              grad_clip_norm=1., temperature=2., num_workers=0, cpu_threads=1,
              loss="collab.sfkd_deft.sfkd_loss: T^2 KL(student||detached_teacher)",
              evaluation="terminal_epoch_100_eval_raw", deterministic=True, tf32=False)


def configure():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def array_hash(value):
    a = np.ascontiguousarray(value)
    if a.dtype.hasobject:
        raise ValueError("object arrays forbidden")
    h = hashlib.sha256(str((a.dtype, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, report=False):
    path = output_path(path, report)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def output_path(path, report=False):
    path = require_report_output(path) if report else require_external_output(path)
    allowed = REPORT.resolve() if report else OUT.resolve()
    if allowed not in path.parents:
        raise ValueError(f"output outside isolated experiment: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in (a.files if keys is None else keys)}


def checked(path, evidence, keys=None):
    path = Path(path)
    manifest = path.with_suffix(".json")
    meta = read_json(manifest)
    actual = sha_file(path)
    if actual != meta["sha256"]:
        raise ValueError(f"source checksum mismatch: {path}")
    evidence[str(path)] = actual
    evidence[str(manifest)] = sha_file(manifest)
    return load_npz(path, keys), meta["identity"]


def equal(actual, expected, label):
    if not np.array_equal(actual, expected):
        raise ValueError(f"exact alignment mismatch: {label}")


def verify_alignment(evaluation, cloud, target, prediction, edge, subject):
    """Coordinator only: match physical UIDs, then hash them at edge boundary.

    The returned adapt labels are used only by sample_subsets. No label is an
    argument of prepare_targets, fit_student, or the existing train_student.
    """
    uid = np.asarray(cloud["trial_uid"], dtype=str)
    if uid.ndim != 1 or len(set(uid.tolist())) != len(uid):
        raise ValueError("cloud trial UIDs must be unique")
    lookup = {v: i for i, v in enumerate(uid)}
    au = np.asarray(evaluation["adapt_trial_uid"], dtype=str)
    eu = np.asarray(evaluation["trial_uid"], dtype=str)
    if (len(set(au.tolist())) != len(au) or len(set(eu.tolist())) != len(eu)
            or set(au) & set(eu)):
        raise ValueError("duplicate or overlapping adapt/eval trial UID")
    try:
        ai = np.array([lookup[v] for v in au])
        ei = np.array([lookup[v] for v in eu])
    except KeyError as exc:
        raise ValueError("physical trial UID missing from cloud") from exc
    equal(cloud["subjects"][ai], np.full(len(ai), subject), "adapt subject")
    equal(cloud["subjects"][ei], np.full(len(ei), subject), "eval subject")
    su = uid[np.asarray(cloud["subjects"]) == subject]
    ca, ce = chronological_split(su)
    equal(au, su[ca], "chronological adapt")
    equal(eu, su[ce], "chronological eval")
    equal(evaluation["y"], cloud["y"][ei], "eval/cloud labels")
    equal(prediction["trial_uid"], eu, "teacher eval UID")
    equal(prediction["y"], evaluation["y"], "teacher eval labels")
    opaque = np.array([hashlib.sha256(v.encode()).hexdigest() for v in au])
    for label, values in (("adapt_targets.opaque_uid", target["opaque_uid"]),
                          ("predictions.adapt_uid_opaque", prediction["adapt_uid_opaque"]),
                          ("ifnet_adapt.opaque_uid", edge["opaque_uid"])):
        equal(values, opaque, label)
    equal(edge["subjects"], np.full(len(au), subject), "edge adapt subject")
    for key in ("logits_adapt", "source_train_logit_mean"):
        equal(target[key], prediction[key], key)
    for z, shape in ((target["logits_adapt"], (len(au), 2)),
                     (prediction["logits_eval"], (len(eu), 2)),
                     (target["source_train_logit_mean"], (2,))):
        if z.shape != shape or not np.isfinite(z).all():
            raise ValueError("nonfinite or malformed teacher logits")
    ya = np.asarray(cloud["y"][ai])
    if set(ya.tolist()) != {0, 1} or min(np.bincount(ya)) < 27:
        raise ValueError("binary adapt stream needs at least 27/class")
    return ya


def sample_subsets(y_adapt, dataset, subject, seed, part):
    """Dedicated RNG for every draw; same Part A subsets across teachers.

    Trials are disjoint within each draw and sampled without replacement.
    Independent draws can overlap. 50:50 has no majority/minority role.
    """
    y = np.asarray(y_adapt)
    classes = [np.flatnonzero(y == c) for c in (0, 1)]
    if set(y.tolist()) != {0, 1} or min(map(len, classes)) < 27:
        raise ValueError("insufficient binary adapt class counts")
    if part not in ("A", "B"):
        raise ValueError("unknown part")
    result = []
    for ratio in (RATIOS if part == "A" else STUDENT_RATIOS):
        major, minor = RATIOS[ratio]
        directions = [None] if ratio == "50:50" else [0, 1]
        n = (20 if ratio == "50:50" else 10) if part == "A" else 1
        for majority in directions:
            for draw in range(n):
                identity = [EXPERIMENT, part, dataset, subject, seed, ratio, majority, draw]
                rng = np.random.default_rng(int(digest(identity)[:16], 16))
                counts = (minor, major) if majority == 1 else (major, minor)
                idx = np.concatenate([rng.choice(classes[c], counts[c], replace=False)
                                      for c in (0, 1)])
                idx = rng.permutation(idx)
                if len(idx) != 30 or len(np.unique(idx)) != 30:
                    raise ValueError("M=30 without-replacement sampling failed")
                result.append(dict(ratio=ratio, majority=majority, draw=draw,
                                   counts=list(counts), indices=idx.tolist(),
                                   sampling_seed=int(digest(identity)[:16], 16)))
    return result


def prepare_targets(logits_adapt, indices, source_mean, centered):
    """No eval inputs/logits or labels can cross this training-target API."""
    z = np.asarray(logits_adapt)[indices].copy()
    return center_logits(z, z, source_mean) if centered else z


def metrics(y, logits, majority=None):
    y = np.asarray(y)
    z = np.asarray(logits)
    if z.shape != (len(y), 2) or not np.isfinite(z).all() or set(y.tolist()) != {0, 1}:
        raise ValueError("finite binary evaluation required")
    p = z.argmax(-1)
    recall = [float(100 * np.mean(p[y == c] == c)) for c in (0, 1)]
    rates = [float(100 * np.mean(p == c)) for c in (0, 1)]
    return dict(accuracy=float(100 * np.mean(p == y)),
                balanced_accuracy=float(np.mean(recall)),
                class0_recall=recall[0], class1_recall=recall[1],
                predicted_class0_rate=rates[0], predicted_class1_rate=rates[1],
                majority_recall=None if majority is None else recall[majority],
                minority_recall=None if majority is None else recall[1-majority],
                predicted_minority_rate=None if majority is None else rates[1-majority])


def preflight():
    """Verify every fold before Part A calculation or GPU dispatch."""
    from experiments.loso.run_sfkd_target_split import student_config
    evidence, configs, jobs, folds = {}, {}, [], []
    for d in DATASETS:
        provpath = CACHE / d / "verified_source.json"
        prov = read_json(provpath)
        evidence[str(provpath)] = sha_file(provpath)
        cloud, ci = checked(CACHE / d / "cloud_cbramod.npz", evidence,
                            ("trial_uid", "y", "subjects"))
        if ci["source"] != prov["source"] or prov["source"]["dataset"] != d:
            raise ValueError("verified source identity mismatch")
        configs[d] = student_config(d, "ifnet")
        for u in range(9):
            cache = CACHE / d / f"subject_{u}"
            e, em = checked(cache / "evaluation.npz", evidence)
            a, am = checked(cache / "ifnet_adapt.npz", evidence, ("opaque_uid", "subjects"))
            _, im = checked(cache / "ifnet_eval.npz", evidence, ())
            for m in (em, am, im):
                if m["source"] != prov["source"] or m["held_out"] != u:
                    raise ValueError("cache source/fold identity mismatch")
            if am["config"] != configs[d] or im["config"] != configs[d]:
                raise ValueError("IFNet historical/current config mismatch")
            for seed in SEEDS:
                subsets_a = subsets_b = None
                for teacher in TEACHERS:
                    folder = TEACHER_ROOT / d / teacher / "cloud" / f"subject_{u}" / f"seed_{seed}"
                    record = read_json(folder / "result.json")
                    evidence[str(folder / "result.json")] = sha_file(folder / "result.json")
                    identity = record["identity"]
                    for k, v in dict(dataset=d, teacher=teacher, held_out=u, seed=seed,
                                     experiment="sfkd_target_split_v1", role="teacher", smoke=False).items():
                        if identity[k] != v:
                            raise ValueError(f"teacher identity mismatch: {folder}/{k}")
                    if identity["source"] != prov or record["evaluation_epoch"] != identity["epochs"]:
                        raise ValueError("teacher source/terminal epoch mismatch")
                    # Exact native architecture and SFKD training computation.
                    for path, h in identity["implementation_sha256"].items():
                        if path.startswith("models/ifnet/") or path == "collab/sfkd_deft.py":
                            if sha_file(ROOT / path) != h:
                                raise ValueError(f"historical training implementation changed: {path}")
                    target, tm = checked(folder / "adapt_targets.npz", evidence)
                    if tm["run_identity_sha256"] != digest(identity):
                        raise ValueError("target/teacher identity mismatch")
                    ppath = folder / "predictions.npz"
                    ph = sha_file(ppath)
                    if ph != record["predictions_sha256"]:
                        raise ValueError(f"teacher prediction checksum mismatch: {ppath}")
                    evidence[str(ppath)] = ph
                    p = load_npz(ppath)
                    ya = verify_alignment(e, cloud, target, p, a, u)
                    if subsets_a is None:
                        subsets_a = sample_subsets(ya, d, u, seed, "A")
                        subsets_b = sample_subsets(ya, d, u, seed, "B")
                    folds.append(dict(dataset=d, teacher=teacher, subject=u, seed=seed,
                                      folder=str(folder), subsets=subsets_a))
                jobs.append(dict(dataset=d, subject=u, seed=seed, subsets=subsets_b))
        print(f"VERIFIED {d}: 81 teacher folds, exact physical/opaque UID alignment", flush=True)
    return dict(experiment=EXPERIMENT, recipe=RECIPE, configs=configs, files_sha256=evidence,
                folds=folds, jobs=jobs, implementation=implementation(),
                sampling="dedicated SHA256-keyed np.random.default_rng; M=30; symmetric directions",
                rationale="Class-dependent logits can confound adapt mean with nuisance offset; test prior-shift sensitivity.",
                controls="Fixed M; both majority directions; same subset across modes; paired init/shuffle/dropout; terminal eval only.",
                decision="Degradation supported when paired subject accuracy CI lies below zero; otherwise inconclusive. No tuning or module selection.",
                inference="Average draws/directions within seed, then 666/667/668 within subject; equal 9 subjects; Student-t df=8; unadjusted 95% CI.")


def implementation():
    paths = [Path(__file__), ROOT / "tests/test_sfkd_imbalance_stress.py",
             ROOT / "collab/sfkd_deft.py", ROOT / "models/ifnet/ifnet.py",
             ROOT / "models/ifnet/adapter.py", ROOT / "experiments/storage.py",
             ROOT / "experiments/loso/run_sfkd_target_split.py"]
    return {str(p): sha_file(p) for p in paths}


def verify_unchanged(evidence):
    for p, h in evidence.items():
        if sha_file(p) != h:
            raise ValueError(f"read-only input changed: {p}")


def part_a(plan):
    rows = []
    for fold in plan["folds"]:
        p = load_npz(Path(fold["folder"]) / "predictions.npz")
        base = {k: fold[k] for k in ("dataset", "teacher", "subject", "seed")}
        for name, z in (("raw_teacher", p["logits_eval"]),
                        ("centered_full_adapt", center_logits(p["logits_eval"], p["logits_adapt"],
                                                            p["source_train_logit_mean"]))):
            rows.append(dict(**base, method=name, ratio="all", majority=None, draw=0,
                             metrics=metrics(p["y"], z)))
        for s in fold["subsets"]:
            z = center_logits(p["logits_eval"], p["logits_adapt"][s["indices"]],
                              p["source_train_logit_mean"])
            rows.append(dict(**base, **s, method="centered_ratio",
                             metrics=metrics(p["y"], z, s["majority"])))
    write_json(OUT / "teacher_draws.json", rows)
    print(f"PART A complete: {len(plan['folds'])} folds, {len(rows)-324} controlled subset evaluations", flush=True)
    return rows


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def state_hash(model):
    return digest({k: array_hash(v.detach().cpu().numpy()) for k, v in model.state_dict().items()})


def fit_student(factory, adapt, targets, seed, epochs=100):
    """Training boundary: no labels, physical UIDs, source data or eval arrays."""
    seed_all(seed)
    model = factory()
    initial = state_hash(model)
    history, rng = train_student(model, adapt, targets, epochs=epochs, batch_size=16,
                                 lr=.001, weight_decay=.01, seed=seed, temperature=2.)
    return model, dict(initial_state_sha256=initial, epochs=rng), history


def train_pair(factory, adapt, logits_adapt, indices, source_mean, seed, epochs=100):
    """Both runs reset initialization and CPU/current-device CUDA generators."""
    result, anchor = {}, None
    for mode in MODES:
        targets = prepare_targets(logits_adapt, indices, source_mean, mode == MODES[1])
        model, rng, history = fit_student(factory, adapt,
            torch.as_tensor(targets, device=adapt.x.device), seed, epochs)
        if anchor is None:
            anchor = rng
        elif rng != anchor:
            raise ValueError("paired student initialization/shuffle/dropout RNG mismatch")
        result[mode] = (model, history)
    return result, anchor


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b, return_features=True)[1].detach().cpu()
                      for b in x.split(16)]).numpy()


def worker(args):
    from models import get_adapter
    if args.gpu in (3, 4) or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise ValueError("one visible allowed physical GPU required; 3/4 prohibited")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise ValueError("nice >=10 required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible CUDA GPU required")
    plan = read_json(OUT / "plan.json")
    if plan["implementation"] != implementation():
        raise ValueError("implementation changed after freeze")
    resource = dict(gpu=args.gpu, pid=os.getpid(), nice=os.getpriority(os.PRIO_PROCESS, 0),
                    cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                    num_workers=0, torch=torch.__version__, numpy=np.__version__, python=sys.version)
    jobs = plan["jobs"][args.worker_index::args.workers]
    for job in jobs:
        d, u, seed = job["dataset"], job["subject"], job["seed"]
        cache = CACHE / d / f"subject_{u}"
        teacher = TEACHER_ROOT / d / "cbramod_deft/cloud" / f"subject_{u}" / f"seed_{seed}"
        a = load_npz(cache / "ifnet_adapt.npz")
        target = load_npz(teacher / "adapt_targets.npz")
        equal(a["opaque_uid"], target["opaque_uid"], "worker adapt/target UID")
        cfg = plan["configs"][d]
        factory = lambda: get_adapter("ifnet", device="cuda:0", **cfg).build(2)
        for s in job["subsets"]:
            start = time.monotonic()
            idx = s["indices"]
            adapt = UnlabeledAdapt(torch.as_tensor(a["x"][idx], device="cuda:0"),
                                   a["subjects"][idx], a["opaque_uid"][idx], u)
            pair, rng = train_pair(factory, adapt, target["logits_adapt"], idx,
                                   target["source_train_logit_mean"], seed)
            # Eval is opened only after BOTH terminal student fits. No eval centering.
            e = load_npz(cache / "evaluation.npz", ("y", "trial_uid"))
            xe = torch.as_tensor(load_npz(cache / "ifnet_eval.npz")["x"], device="cuda:0")
            record = dict(dataset=d, teacher="cbramod_deft", student="ifnet", subject=u,
                          seed=seed, **s, randomness=rng, paired_rng_verified=True,
                          adapt_opaque_uid_sha256=array_hash(a["opaque_uid"][idx]),
                          eval_trial_uid_sha256=array_hash(e["trial_uid"]), resource=resource,
                          metrics={}, history={}, evaluation_epoch=100, checkpoints_written=0)
            arrays = dict(y=e["y"], trial_uid=e["trial_uid"], adapt_uid_opaque=a["opaque_uid"][idx])
            for mode, (model, history) in pair.items():
                z = predict(model, xe)
                arrays[mode] = z
                record["metrics"][mode] = metrics(e["y"], z, s["majority"])
                record["history"][mode] = history
            record["wall_seconds"] = time.monotonic() - start
            direction = "balanced" if s["majority"] is None else f"major{s['majority']}"
            folder = OUT / "students" / d / f"subject_{u}" / f"seed_{seed}" / f"{s['ratio'].replace(':','_')}_{direction}"
            npz = output_path(folder / "predictions.npz")
            np.savez_compressed(npz, **arrays)
            record["predictions_sha256"] = sha_file(npz)
            write_json(folder / "result.json", record)
            print(f"DONE GPU{args.gpu} {d}/u{u}/seed{seed}/{s['ratio']}/{direction}: both fits, {record['wall_seconds']:.1f}s", flush=True)
            del pair, model, xe, adapt
    print(f"WORKER {args.worker_index} complete", flush=True)


def gpu_snapshot():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.free",
                                     "--format=csv,noheader,nounits"], text=True)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                         "--format=csv,noheader,nounits"], text=True)
    busy = {line.split(",")[0].strip() for line in processes.splitlines() if "," in line}
    return {int(a[0]): dict(uuid=a[1].strip(), utilization=int(a[2]), free_mib=int(a[3]),
                           compute_process_present=a[1].strip() in busy)
            for a in (line.split(",") for line in rows.splitlines())}


def idle(snapshot):
    return (snapshot["utilization"] == 0 and snapshot["free_mib"] >= 8192
            and not snapshot["compute_process_present"])


def part_b(args):
    running, snapshots = [], []
    while True:
        snapshot = gpu_snapshot()
        gpus = [g for g in args.gpus if g not in (3, 4) and idle(snapshot[g])][:args.workers]
        if gpus:
            break
        print("WAIT: no eligible completely idle GPU; GPUs 3/4 excluded", flush=True)
        time.sleep(15)
    # Fixed sharding, one persistent process per GPU. Recheck immediately before spawn.
    workers = len(gpus)
    for index, gpu in enumerate(gpus):
        snapshot = gpu_snapshot()
        if not idle(snapshot[gpu]):
            raise RuntimeError(f"GPU {gpu} ceased to be idle before dispatch")
        logpath = output_path(OUT / f"worker_{index}.log")
        log = logpath.open("w", buffering=1)
        command = ["nice", "-n", "10", PYTHON, "-B", str(Path(__file__)), "--phase", "worker",
                   "--gpu", str(gpu), "--worker-index", str(index), "--workers", str(workers)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((process, log))
        snapshots.append(dict(gpu=gpu, pid=process.pid, snapshot=snapshot[gpu], command=command))
        print(f"DISPATCH GPU {gpu}, pid {process.pid}; {logpath}", flush=True)
    write_json(OUT / "dispatch.json", snapshots)
    while any(p.poll() is None for p, _ in running):
        time.sleep(10)
        for p, _ in running:
            if p.poll() not in (None, 0):
                raise RuntimeError(f"owned worker {p.pid} failed; inspect worker logs")
        count = len(list((OUT / "students").glob("**/result.json")))
        print(f"PART B progress: {count}/270 paired subset fits ({2*count}/540 students)", flush=True)
    for process, log in running:
        log.close()
        if process.returncode:
            raise RuntimeError(f"worker failed: {process.pid}")


def average_metrics(values):
    result = {}
    for metric in METRICS:
        v = [x[metric] for x in values]
        if any(x is None for x in v):
            if not all(x is None for x in v):
                raise ValueError("mixed defined/undefined role metrics")
            result[metric] = None
        else:
            result[metric] = float(np.mean(v))
    return result


def paired_ci(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (9,) or not np.isfinite(v).all():
        raise ValueError("exactly nine complete paired subjects required")
    mean = float(v.mean())
    half = float(student_t.ppf(.975, 8) * v.std(ddof=1) / 3)
    zero = np.abs(v) <= 1e-10
    return dict(mean=mean, ci95_low=mean-half, ci95_high=mean+half, df=8,
                positive=int(((v > 0) & ~zero).sum()), zero=int(zero.sum()),
                negative=int(((v < 0) & ~zero).sum()), subject_deltas=v.tolist())


def aggregate(rows, part):
    """Explicit draw/direction -> seed -> subject aggregation; never pool trials."""
    groups = {}
    for r in rows:
        key = (r["dataset"], r["teacher"], r["method"], r["ratio"])
        folds = groups.setdefault(key, {})
        folds.setdefault((r["subject"], r["seed"]), []).append(r)
    result = {}
    for key, folds in groups.items():
        if set(folds) != set(itertools.product(range(9), SEEDS)):
            raise ValueError(f"incomplete subject/seed group: {key}")
        seed_scores = {}
        for fold, draws in folds.items():
            expected = (20 if key[2] == "centered_ratio" else 1) if part == "A" else (1 if key[3] == "50:50" else 2)
            if len(draws) != expected or len({(x["majority"], x["draw"]) for x in draws}) != expected:
                raise ValueError("missing or duplicate draws")
            directions = [x["majority"] for x in draws]
            if key[3] not in ("all", "50:50") and (directions.count(0) != expected//2 or directions.count(1) != expected//2):
                raise ValueError("asymmetric majority directions")
            seed_scores[fold] = average_metrics([x["metrics"] for x in draws])
        subjects = [average_metrics([seed_scores[u, s] for s in SEEDS]) for u in range(9)]
        result[key] = dict(dataset=key[0], teacher=key[1], method=key[2], ratio=key[3],
                           subjects=subjects, mean=average_metrics(subjects), folds=27,
                           draws_per_fold=expected)
    return result


def contrast(current, reference, label):
    out = dict(dataset=current["dataset"], teacher=current["teacher"], contrast=label,
               method=current["method"], ratio=current["ratio"],
               reference_method=reference["method"], reference_ratio=reference["ratio"], metrics={})
    for m in METRICS:
        a = [x[m] for x in current["subjects"]]
        b = [x[m] for x in reference["subjects"]]
        if a[0] is None:
            continue
        if b[0] is None:
            # The imbalanced group averages both class-majority directions equally.
            # Project a balanced/no-role reference to those same directions.
            b = ([x["balanced_accuracy"] for x in reference["subjects"]]
                 if m in ("majority_recall", "minority_recall") else [50.] * 9)
        out["metrics"][m] = paired_ci(np.asarray(a) - np.asarray(b))
    return out


def student_rows(plan):
    result = []
    expected_paths = set()
    for job in plan["jobs"]:
        for s in job["subsets"]:
            direction = "balanced" if s["majority"] is None else f"major{s['majority']}"
            folder = OUT / "students" / job["dataset"] / f"subject_{job['subject']}" / f"seed_{job['seed']}" / f"{s['ratio'].replace(':','_')}_{direction}"
            path = folder / "result.json"
            expected_paths.add(path)
            r = read_json(path)
            for k in ("dataset", "subject", "seed"):
                if r[k] != job[k]:
                    raise ValueError("student identity mismatch")
            for k, value in s.items():
                if r[k] != value:
                    raise ValueError("student subset mismatch")
            if not r["paired_rng_verified"] or len(r["randomness"]["epochs"]) != 100 or r["evaluation_epoch"] != 100:
                raise ValueError("missing paired terminal epoch evidence")
            if sha_file(folder / "predictions.npz") != r["predictions_sha256"]:
                raise ValueError("student retained prediction checksum mismatch")
            a = load_npz(folder / "predictions.npz")
            e = load_npz(CACHE / r["dataset"] / f"subject_{r['subject']}" / "evaluation.npz", ("trial_uid", "y"))
            equal(a["trial_uid"], e["trial_uid"], "retained student eval UID")
            equal(a["y"], e["y"], "retained student eval labels")
            for mode in MODES:
                m = metrics(a["y"], a[mode], s["majority"])
                if m != r["metrics"][mode]:
                    raise ValueError("student metric/prediction mismatch")
                result.append(dict(dataset=r["dataset"], teacher="cbramod_deft", method=mode,
                                   subject=r["subject"], seed=r["seed"], **s, metrics=m))
    if expected_paths != set((OUT / "students").glob("**/result.json")):
        raise ValueError("unexpected/missing student records")
    return result


def export_csv(path, groups, contrasts):
    rows = []
    for g in groups.values():
        rows.append(dict(record_type="mean", dataset=g["dataset"], teacher=g["teacher"],
                         method=g["method"], ratio=g["ratio"], **g["mean"]))
    for c in contrasts:
        row = {k: v for k, v in c.items() if k != "metrics"}
        row["record_type"] = "paired_contrast_pp"
        for m, v in c["metrics"].items():
            for k, x in v.items():
                if k != "subject_deltas":
                    row[m if k == "mean" else f"{m}_{k}"] = x
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with output_path(path, True).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def reports(plan):
    teachers = aggregate(read_json(OUT / "teacher_draws.json"), "A")
    students = aggregate(student_rows(plan), "B")
    tc, sc = [], []
    for d, teacher in itertools.product(DATASETS, TEACHERS):
        for ratio in RATIOS:
            current = teachers[d, teacher, "centered_ratio", ratio]
            for method, ref_ratio, label in (("raw_teacher", "all", "centered_ratio - raw_teacher"),
                                           ("centered_ratio", "50:50", "centered_ratio - centered_50_50")):
                tc.append(contrast(current, teachers[d, teacher, method, ref_ratio], label))
    for d in DATASETS:
        for ratio in STUDENT_RATIOS:
            raw, centered = [students[d, "cbramod_deft", mode, ratio] for mode in MODES]
            sc.append(contrast(centered, raw, "centered_teacher_sfkd - raw_teacher_sfkd"))
            for g in (raw, centered):
                label = "raw_ratio - raw_50_50" if g["method"] == MODES[0] else "centered_ratio - centered_50_50"
                sc.append(contrast(g, students[d, "cbramod_deft", g["method"], "50:50"], label))
    verify_unchanged(plan["files_sha256"])
    if implementation() != plan["implementation"]:
        raise ValueError("diagnostic implementation changed during execution")
    summary = dict(experiment=EXPERIMENT, full_complete=True,
                   counts=dict(teacher_folds=162, teacher_subset_evaluations=16200,
                               student_folds=54, student_subset_pairs=270, student_fits=540),
                   recipe=RECIPE, seeds=list(SEEDS), subset_size=30,
                   aggregation=plan["inference"], all_metrics="percent; differences percentage points",
                   teacher=list(teachers.values()), student=list(students.values()),
                   teacher_contrasts=tc, student_contrasts=sc,
                   role_metrics="Roles follow adapt-subset majority, not eval frequency. 50:50 reports class0/class1; role fields blank. Symmetric contrasts project balanced reference recalls to BA and predicted-minority rate to 50%.",
                   interpretation="A stress test of class-prior sensitivity, not evidence for a replacement correction. Labels construct subsets only; no labels enter centering/KD. Both raw and centered training see prior shift. Fixed M controls sample count, not class diversity. Nine-subject CIs are unadjusted across comparisons.",
                   read_only_sources_verified_after_run=True, heavy_checkpoints_written=0,
                   plan_sha256=sha_file(OUT / "plan.json"), source_hashes=plan["files_sha256"],
                   implementation=plan["implementation"], dispatch=read_json(OUT / "dispatch.json"))
    export_csv(REPORT / "teacher_imbalance.csv", teachers, tc)
    export_csv(REPORT / "student_imbalance.csv", students, sc)
    write_json(REPORT / "summary.json", summary, True)
    print("\nPart A — Accuracy (%); delta pp [paired 95% CI]", flush=True)
    print("dataset teacher raw centered50 centered90 delta90-v50 [95% CI]", flush=True)
    for d, t in itertools.product(DATASETS, TEACHERS):
        raw = teachers[d, t, "raw_teacher", "all"]["mean"]["accuracy"]
        b = teachers[d, t, "centered_ratio", "50:50"]["mean"]["accuracy"]
        z = teachers[d, t, "centered_ratio", "90:10"]["mean"]["accuracy"]
        c = next(x for x in tc if x["dataset"] == d and x["teacher"] == t and x["ratio"] == "90:10" and x["contrast"] == "centered_ratio - centered_50_50")["metrics"]["accuracy"]
        print(f"{d} {t} {raw:.2f} {b:.2f} {z:.2f} {c['mean']:+.2f} [{c['ci95_low']:.2f}, {c['ci95_high']:.2f}]", flush=True)
    print("\nPart B — IFNet Accuracy (%); centered - raw pp [paired 95% CI]", flush=True)
    for d, ratio in itertools.product(DATASETS, STUDENT_RATIOS):
        raw, cent = [students[d, "cbramod_deft", m, ratio]["mean"]["accuracy"] for m in MODES]
        c = next(x for x in sc if x["dataset"] == d and x["ratio"] == ratio and x["contrast"] == "centered_teacher_sfkd - raw_teacher_sfkd")["metrics"]["accuracy"]
        print(f"{d} {ratio} raw={raw:.2f} centered={cent:.2f} delta={c['mean']:+.2f} [{c['ci95_low']:.2f}, {c['ci95_high']:.2f}]", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("run", "worker", "report"), default="run")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 5, 6, 7, 8, 9])
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--worker-index", type=int)
    args = parser.parse_args()
    configure()
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise ValueError("launch with nice -n 10")
    if not 1 <= args.workers <= 2 or set(args.gpus) & {3, 4} or len(set(args.gpus)) != len(args.gpus):
        raise ValueError("at most two workers; GPUs 3/4 forbidden; unique GPU list")
    if args.phase == "worker":
        worker(args)
    elif args.phase == "report":
        reports(read_json(OUT / "plan.json"))
    else:
        if (OUT / "plan.json").exists():
            raise ValueError("existing experiment: refusing overwrite/retraining; use --phase report")
        start = time.monotonic()
        plan = preflight()
        write_json(OUT / "plan.json", plan)
        part_a(plan)
        part_b(args)
        reports(plan)
        write_json(OUT / "completion.json", dict(wall_seconds=time.monotonic()-start, full_complete=True))


if __name__ == "__main__":
    main()
