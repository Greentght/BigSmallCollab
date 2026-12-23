"""Fast verification of unified 4-block pack + 1 shared Linear(L_w*D -> K) on BNCI2014001."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_k] = "1"

import argparse
import fcntl
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import config
from diagnostics.wcc_unified_pack4_helpers import (
    DATASET, EPOCHS, GLOBAL_PROBE_LR, GLOBAL_PROBE_WD, SEEDS, STUDENTS, TARGET_STEPS,
    apply_cosine_lr, get_block_modules, run_student_wcc_fixed as _run_student_wcc_fixed,
    setup_device as _setup_device,
)
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.gpu_dispatch import eligible_gpus, settings as gpu_settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK, workers as shared_workers
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output

EXT_ROOT = require_external_output(RESULTS_ROOT / "diagnostics/wcc_unified_pack4_check_v1")

ARMS = {
    "mirepnet": (
        dict(name="B1_SharedPack4", block_idx=0, seed_offset=951001),
        dict(name="B6_SharedPack4", block_idx=5, seed_offset=951002),
    ),
    "neurogpt": (
        dict(name="B6_SharedPack4", block_idx=5, seed_offset=953001),
    ),
}


def pack_4_windows(seq_btd: torch.Tensor, target_steps: int = TARGET_STEPS) -> torch.Tensor:
    """Unified teacher window packer: [B, T, D] -> pad T to 4*ceil(T/4) -> [B, 4, L_w*D]."""
    b, t, d = seq_btd.shape
    l_w = math.ceil(t / target_steps)
    pad_t = l_w * target_steps - t
    if pad_t > 0:
        seq_btd = F.pad(seq_btd, (0, 0, 0, pad_t))
    return seq_btd.reshape(b, target_steps, l_w * d)


class UnifiedSharedPack4Probe(nn.Module):
    """Unified teacher probe: normalize to [B, T, D] -> pack_4_windows -> 1 shared Linear(L_w*D -> K)."""

    def __init__(self, architecture: str, num_classes: int, seed: int, in_channels: int = 22):
        super().__init__()
        self.architecture = architecture
        self.num_classes = int(num_classes)
        if architecture == "cbramod":
            win_dim = int(in_channels) * 200
        elif architecture == "mirepnet":
            win_dim = math.ceil(61 / TARGET_STEPS) * 256  # 16 * 256 = 4096
        elif architecture == "neurogpt":
            win_dim = math.ceil(54 / TARGET_STEPS) * 40   # 14 * 40 = 560
        else:
            raise ValueError(architecture)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readout = nn.Linear(win_dim, self.num_classes)

    def _to_btd(self, raw: torch.Tensor, batch_size: int) -> torch.Tensor:
        x = raw.detach()
        if self.architecture == "cbramod":
            # [B, C, 4, 200] -> [B, 4, C*200]
            return x.permute(0, 2, 1, 3).reshape(batch_size, TARGET_STEPS, -1)
        if self.architecture == "mirepnet":
            return x  # [B, 61, 256]
        # neurogpt: [2*B, 27, 40] -> [B, 54, 40]
        return x.reshape(batch_size, 2, x.shape[1], x.shape[2]).flatten(1, 2)

    def forward(self, raw: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self._to_btd(raw, batch_size)
        packed = pack_4_windows(seq, TARGET_STEPS)  # [B, 4, win_dim]
        maps4 = self.readout(packed).transpose(1, 2)  # [B, K, 4]
        return maps4.mean(dim=-1), maps4


def unit_path(teacher: str, subject: int, seed: int) -> Path:
    return require_external_output(EXT_ROOT / "units" / f"{teacher}_s{subject}_seed{seed}.json")


def run_unit(teacher: str, subject: int, seed: int, gpu: int) -> dict:
    out_path = unit_path(teacher, subject, seed)
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    device = _setup_device(gpu)
    frozen = p45.read(p45.ROOT / "frozen.json")
    protocol = frozen["protocol"]
    random.seed(seed)
    np.random.seed(seed)
    _, split, _, _ = f.data_for(DATASET, subject, seed, protocol)
    classes = int(config.load_dataset_config(DATASET)["num_classes"])
    gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=gen) for _ in range(EPOCHS)]

    ref_t = frozen["references"][p45.ref_key(f"{teacher}_{STUDENTS[0]}", DATASET, subject, seed)]["ce"][teacher]
    t_adapter, t_model, t_stream, _ = build_ce_replay(teacher, DATASET, split, classes, seed, device, ref_t, protocol)
    t_x_cal, t_x_test, _ = f.prepare_input(teacher, DATASET, split, t_adapter)
    t_native = ref_t["parameters"]
    t_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t_native["optimizer_type"]]
    t_lr = float(t_native["lr"])
    t_opt = t_cls(
        t_model.parameters(), lr=t_lr, weight_decay=float(t_native["weight_decay"]),
        eps=float(t_native["optimizer_eps"]), betas=tuple(t_native["optimizer_betas"]),
    )
    for g in t_opt.param_groups:
        g["base_lr"] = t_lr

    arms = ARMS[teacher]
    _, block_mods = get_block_modules(t_model, teacher)
    needed = sorted({int(a["block_idx"]) for a in arms})
    cap = {i: None for i in needed}
    handles = [block_mods[i].register_forward_hook(lambda _m, _in, o, idx=i: cap.__setitem__(idx, o.detach())) for i in needed]

    probes, p_opts = {}, {}
    in_ch = int(split["x_cal_raw"].shape[1])
    for a in arms:
        pr = UnifiedSharedPack4Probe(teacher, classes, seed + int(a["seed_offset"]) + int(protocol["model_seed_offsets"][teacher]), in_ch).to(device)
        opt = torch.optim.AdamW(pr.parameters(), lr=GLOBAL_PROBE_LR, weight_decay=GLOBAL_PROBE_WD)
        for g in opt.param_groups:
            g["base_lr"] = GLOBAL_PROBE_LR
        probes[a["name"]] = pr
        p_opts[a["name"]] = opt

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    t_batch = int(t_native["batch_size"])
    maps_series = {a["name"]: [] for a in arms}
    for ep in range(EPOCHS):
        t_model.train()
        ep_bufs = {a["name"]: torch.empty(len(labels), classes, TARGET_STEPS, device=device) for a in arms}
        for rows in orders[ep].split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]
            snap = {i: cap[i] for i in needed}
            for i in needed:
                cap[i] = None
            y_b = labels[rows].to(device)
            F.cross_entropy(z_t, y_b, label_smoothing=float(t_native["label_smoothing"])).backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_native["clip_grad_norm"])
            t_opt.step()
            for a in arms:
                an = a["name"]
                p_opts[an].zero_grad(set_to_none=True)
                p_log, p_m4 = probes[an](snap[int(a["block_idx"])], len(rows))
                ep_bufs[an][rows] = p_m4.detach()
                F.cross_entropy(p_log, y_b).backward()
                torch.nn.utils.clip_grad_norm_(probes[an].parameters(), 1.0)
                p_opts[an].step()
        apply_cosine_lr(t_opt, ep + 1, EPOCHS)
        for opt in p_opts.values():
            apply_cosine_lr(opt, ep + 1, EPOCHS)
        for an, buf in ep_bufs.items():
            maps_series[an].append(buf)

    t_model.eval()
    for pr in probes.values():
        pr.eval()
    p_parts = {a["name"]: [] for a in arms}
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            t_adapter.forward(t_model, chunk.to(device))
            for a in arms:
                an = a["name"]
                p_log, _ = probes[an](cap[int(a["block_idx"])], len(chunk))
                p_parts[an].append(p_log.argmax(-1).cpu())
            for i in needed:
                cap[i] = None
    for h in handles:
        h.remove()

    _, y_ref, _ = p45.prediction(ref_t["path"], teacher)
    probe_acc = {a["name"]: p45.metrics(y_ref, torch.cat(p_parts[a["name"]]).numpy())["accuracy"] for a in arms}

    st_res = {}
    for st in STUDENTS:
        ref_s = frozen["references"][p45.ref_key(f"{teacher}_{st}", DATASET, subject, seed)]["ce"][st]
        st_res[st] = {}
        for a in arms:
            an = a["name"]
            st_res[st][an] = _run_student_wcc_fixed(st, split, classes, seed, device, ref_s, protocol, orders, maps_series[an])

    doc = dict(teacher=teacher, subject=subject, seed=seed, probe_acc=probe_acc, students=st_res)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(out_path)
    return doc


def run_queue(workers: int = 4, poll_seconds: float = 10.0) -> None:
    if not 1 <= workers <= 4 or poll_seconds < 10:
        raise ValueError("Require 1..4 workers and poll_seconds >=10")
    units = [(t, s, z) for t in ("mirepnet", "neurogpt") for s in range(9) for z in SEEDS]
    pending = [u for u in units if not unit_path(*u).exists()]
    log_dir = require_external_output(EXT_ROOT / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    active = []
    policy = gpu_settings()
    while pending or active:
        still = []
        for u, gpu, proc, lp in active:
            ret = proc.poll()
            if ret is None:
                still.append((u, gpu, proc, lp))
            elif ret != 0:
                tail = lp.read_text(errors="replace")[-1500:] if lp.exists() else ""
                for _, _, po, _ in active:
                    if po.poll() is None:
                        po.terminate()
                raise RuntimeError(f"Failed {u}: {tail}")
        active = still
        if pending and len(active) < workers:
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                reservations = {proc.pid: {"gpu": gpu} for _, gpu, proc, _ in active}
                assigned = {**shared_workers(), **reservations}
                if len(assigned) < policy["shared_workers_limit"]:
                    choices = eligible_gpus(snapshot(), assigned, policy)
                    if choices:
                        gpu = choices[0]["gpu"]
                        u = pending.pop(0)
                        lp = log_dir / f"{u[0]}_s{u[1]}_seed{u[2]}.log"
                        cmd = ["nice", "-n", "10", sys.executable, "-u", "-B",
                               "-m", "diagnostics.wcc_unified_pack4_check",
                               "--mode", "unit", "--teacher", u[0], "--subject", str(u[1]),
                               "--seed", str(u[2]), "--gpu", str(gpu)]
                        env = os.environ.copy()
                        env.update({key: "1" for key in (
                            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                            "BIGSMALLCOLLAB_CPU_THREADS")})
                        env["PYTHONDONTWRITEBYTECODE"] = "1"
                        with lp.open("w") as stream:
                            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                                    env=env, cwd=p45.ROOT)
                        active.append((u, gpu, proc, lp))
        if pending or active:
            time.sleep(poll_seconds)
    # Print concise summary
    for t in ("mirepnet", "neurogpt"):
        docs = [json.loads(unit_path(t, s, z).read_text()) for s in range(9) for z in SEEDS]
        for a in ARMS[t]:
            an = a["name"]
            p_m = mean(d["probe_acc"][an] for d in docs)
            st_m = {st: mean(mean(d["students"][st][an]["folded_acc"] for d in docs if d["seed"] == z) for z in SEEDS) for st in STUDENTS}
            print(f"[CHECK] {t:8s} {an:15s} | probe={p_m:5.2f}% | mean={mean(st_m.values()):5.2f}% | ifnet={st_m['ifnet']:5.2f} eegnet={st_m['eegnet']:5.2f} adfcnn={st_m['adfcnn']:5.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "queue"), required=True)
    ap.add_argument("--teacher")
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "unit":
        run_unit(args.teacher, args.subject, args.seed, args.gpu)
    else:
        run_queue()


if __name__ == "__main__":
    main()
