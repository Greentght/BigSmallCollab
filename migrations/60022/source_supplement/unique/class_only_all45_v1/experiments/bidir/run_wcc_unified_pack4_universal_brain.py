"""Stage 2 (`labram` env, torch 2.1.0+cu118): distill IFNet/EEGNet/ADFCNN from Universal Brain across 4 arms."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"

import argparse
import fcntl
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold, receiver, take
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, gradient_probe, student_objective
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_universal_brain_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay


def apply_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int = 100) -> float:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for group in opt.param_groups:
        group["lr"] = float(group["base_lr"]) * factor
    return factor


def setup_device(gpu: int) -> torch.device:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if torch.__version__ != "2.1.0+cu118" or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError(
            f"Retained Student CE environment (2.1.0+cu118) and nice>=10 required, "
            f"got torch={torch.__version__}, nice={os.getpriority(os.PRIO_PROCESS, 0)}"
        )
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return device


def load_verified_targets(frozen: dict, dataset: str, subject: int, seed: int, cal_uids, test_uids, y_test):
    manifest = p.validate_target(frozen, dataset, subject, seed)
    if manifest is None:
        raise FileNotFoundError(f"Missing or invalid Stage 1 target for {dataset} s{subject} seed{seed}")
    if manifest["cal_uid_sha256"] != p.uid_hash(cal_uids) or manifest["test_uid_sha256"] != p.uid_hash(test_uids):
        raise ValueError("Target UID hashes do not match canonical split")
    with np.load(p.target_npz(dataset, subject, seed), allow_pickle=False) as z:
        if not np.array_equal(z["y_test"], y_test):
            raise ValueError("Target y_test differs from canonical split")
        arrays = {
            "trial": torch.from_numpy(z["trial"].copy()),
            "maps_v4": torch.from_numpy(z["maps_v4"].copy()),
            "maps_default": torch.from_numpy(z["maps_default"].copy()),
            "test_pred": z["test_pred"].copy(),
        }
    return manifest, arrays


def run_student_arm(
    frozen: dict,
    device: torch.device,
    dataset: str,
    subject: int,
    seed: int,
    student_name: str,
    arm: str,
    source,
    split: dict,
    cal_uids: list[str],
    test_uids: list[str],
    classes: int,
    orders: list[torch.Tensor],
    t_manifest: dict,
    targets: dict,
    parity: bool = False,
) -> dict:
    existing = p.validate_job(frozen, student_name, dataset, arm, subject, seed, parity=parity)
    if existing is not None:
        return existing

    out = p.job_dir(student_name, dataset, arm, subject, seed, parity=parity)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    params = frozen["parameters"]
    protocol = frozen["protocol"]
    arm_cfg = dict(params["arms"][arm])
    ref_student = frozen["student_ce_refs"][p.ref_key(student_name, dataset, subject, seed)]

    for field, value in (
        ("source_manifest_sha256", source.source_manifest_sha256),
        ("train_uid_sha256", p.uid_hash(cal_uids)),
        ("test_uid_sha256", p.uid_hash(test_uids)),
    ):
        if value != ref_student["identity"][field]:
            raise ValueError(f"Frozen Student CE split/source mismatch on {field}")

    s_adapter, s_model, s_stream, s_trace = build_ce_replay(
        student_name, dataset, split, classes, seed, device, ref_student, protocol
    )
    s_x_cal, s_x_test, s_prep = f.prepare_input(student_name, dataset, split, s_adapter)
    s_native = ref_student["parameters"]
    s_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_native["optimizer_type"]]
    base_lr = float(s_native["lr"])
    s_opt = s_cls(
        s_model.parameters(),
        lr=base_lr,
        weight_decay=float(s_native["weight_decay"]),
        eps=float(s_native["optimizer_eps"]),
        betas=tuple(s_native["optimizer_betas"]),
    )
    s_opt.param_groups[0]["base_lr"] = base_lr

    is_wcc = arm in ("wcc_default_folded", "wcc_unified_pack4_v4_folded")
    uses_head = arm in ("aux_fc_kd_folded", "wcc_default_folded", "wcc_unified_pack4_v4_folded")
    kind = "cam" if is_wcc else "aux"
    n_cal = len(split["y_cal"])

    head = None
    rng_safe = True
    if uses_head:
        cpu_before = torch.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state(device).clone()
        head = receiver(
            s_model,
            student_name,
            kind,
            classes,
            seed + int(arm_cfg["head_seed_offset"]) + int(protocol["model_seed_offsets"][student_name]),
        ).to(device)
        if arm == "wcc_unified_pack4_v4_folded":
            mult = float(arm_cfg["student_head_lr_mult"][student_name])
            lr_scale = max(1.0, float(arm_cfg["low_shot_lr_ref_trials"]) / float(n_cal))
            head_lr = base_lr * mult * lr_scale
        else:
            head_lr = base_lr * float(arm_cfg.get("head_lr_mult", 1.0))
        s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
        rng_safe = torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(
            cuda_before, torch.cuda.get_rng_state(device)
        )
        if not rng_safe:
            raise ValueError("Auxiliary head initialization changed native Student CE RNG")

    target_key = arm_cfg["target_key"]
    t_tensor = targets[target_key]
    teacher_epochs = int(t_tensor.shape[0])
    student_epochs = int(params["student_epochs"])

    crit = (
        WindowClassCAMKDLoss(
            temperature=float(arm_cfg["temperature"]),
            target_steps=int(arm_cfg["target_steps"]),
            use_entropy_gate=bool(arm_cfg["use_entropy_gate"]),
        )
        if is_wcc
        else DirectFCKDLoss(
            temperature=float(arm_cfg["temperature"]),
            use_entropy_gate=bool(arm_cfg["use_entropy_gate"]),
        )
    )

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    s_batch = int(s_native["batch_size"])
    history, diagnostics = [], []

    for ep in range(student_epochs):
        s_model.train()
        order = orders[ep]
        t_ep = p.map_teacher_epoch(ep, teacher_epochs=teacher_epochs, student_epochs=student_epochs)
        t_ep_slice = t_tensor[t_ep].to(device)
        effective = (
            0.0
            if parity
            else effective_kd_weight(
                ep + 1,
                kd_weight=float(arm_cfg["kd_weight"]),
                warmup_epochs=int(arm_cfg["warmup_epochs"]),
                ramp_epochs=int(arm_cfg["ramp_epochs"]),
            )
        )
        total = 0.0
        for bi, rows in enumerate(order.split(s_batch)):
            s_opt.zero_grad(set_to_none=True)
            with s_stream.use(len(rows)):
                z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
            y_b = labels[rows].to(device)
            main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_native["label_smoothing"]))
            aux_z, s_maps = (z_s, None) if head is None else take(head, len(rows))
            sample = bi == 0 and (ep + 1) in p.DIAGNOSTIC_EPOCHS
            if is_wcc:
                kd, diag = crit(t_ep_slice[rows], s_maps, compute_diagnostics=sample)
            else:
                kd, diag = crit(aux_z, t_ep_slice[rows])
            if sample:
                grad = gradient_probe(main_ce, effective * kd, s_model)
                diagnostics.append(
                    dict(
                        epoch=ep + 1,
                        teacher_epoch=t_ep + 1,
                        scope="calibration_training_batch",
                        kd_loss=float(kd.detach()),
                        main_ce=float(main_ce.detach()),
                        effective_weight=effective,
                        **grad,
                        **diag,
                    )
                )
            loss = student_objective(main_ce, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite student distillation loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [v for g in s_opt.param_groups for v in g["params"]],
                s_native["clip_grad_norm"],
            )
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite student gradient")
            s_opt.step()
            total += float(loss.detach()) * len(rows)

        apply_cosine_lr(s_opt, ep + 1, student_epochs)
        history.append(dict(epoch=ep + 1, teacher_epoch=t_ep + 1, student_loss=total / n_cal))

    # Evaluate and verify exact zero-overhead folding when auxiliary head is present.
    s_model.eval()
    reparameterization = None
    native = None
    raw_scores = {}
    raw_handles = []
    alpha = float(arm_cfg.get("alpha", 0.5))

    if head is not None and not parity:
        head.eval()
        native = fold(s_model, head, student_name, kind, alpha=alpha)
        count = sum(v.numel() for v in s_model.parameters())
        folded_count = sum(v.numel() for v in native.parameters())
        hooks = sum(
            len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
            for m in native.modules()
        )
        types = [type(m).__name__ for m in s_model.modules()] == [type(m).__name__ for m in native.modules()]
        same_shapes = [(k, tuple(v.shape)) for k, v in s_model.state_dict().items()] == [
            (k, tuple(v.shape)) for k, v in native.state_dict().items()
        ]
        reparameterization = dict(
            alpha=alpha,
            native_parameters=count,
            folded_parameters=folded_count,
            extra_parameters=folded_count - count,
            extra_inference_flops=0 if types and same_shapes else None,
            hooks=hooks,
            max_abs_logit_diff=0.0,
            max_abs_native_output_diff=0.0,
            differing_predictions=0,
            native_module_types_preserved=types,
        )
        if student_name == "adfcnn":
            raw_handles = [
                classifier(s_model, student_name).register_forward_hook(
                    lambda _m, _x, z: raw_scores.update(main=z.detach().flatten(1))
                ),
                classifier(native, student_name).register_forward_hook(
                    lambda _m, _x, z: raw_scores.update(folded=z.detach().flatten(1))
                ),
            ]

    parts, aux_parts, avg_parts, folded_parts = [], [], [], []
    with torch.no_grad():
        for chunk in s_x_test.split(s_batch):
            xb = chunk.to(device)
            z = s_adapter.forward(s_model, xb)[1]
            parts.append(z.argmax(-1).cpu())
            if head is not None and not parity:
                aux_z, _ = take(head, len(chunk))
                avg_z = ensemble_scores(z, aux_z, student_name, alpha)
                folded_z = native(xb)
                output_diff = float((folded_z - avg_z).abs().max())
                linear_avg = ((1.0 - alpha) * raw_scores["main"] + alpha * aux_z) if student_name == "adfcnn" else avg_z
                linear_folded = raw_scores["folded"] if student_name == "adfcnn" else folded_z
                diff = float((linear_folded - linear_avg).abs().max())
                differing = int((folded_z.argmax(-1) != avg_z.argmax(-1)).sum())
                if diff >= 1e-4 or output_diff >= 1e-4 or differing:
                    raise ValueError(f"Literal folding failed: diff={diff}, out_diff={output_diff}, differing={differing}")
                reparameterization["max_abs_logit_diff"] = max(diff, reparameterization["max_abs_logit_diff"])
                reparameterization["max_abs_native_output_diff"] = max(output_diff, reparameterization["max_abs_native_output_diff"])
                reparameterization["differing_predictions"] += differing
                aux_parts.append(aux_z.argmax(-1).cpu())
                avg_parts.append(avg_z.argmax(-1).cpu())
                folded_parts.append(folded_z.argmax(-1).cpu())

    for handle in raw_handles:
        handle.remove()
    if head is not None:
        head.close()

    s_pred = torch.cat(parts).numpy()
    t_pred = targets["test_pred"]
    y_test = np.asarray(split["y_test"], dtype=np.int64)

    predictions = {p.TEACHER: t_pred, student_name: s_pred}
    measured = {
        p.TEACHER: p.metrics(y_test, t_pred),
        student_name: p.metrics(y_test, s_pred),
    }
    if head is not None and not parity:
        predictions[student_name + "_aux"] = torch.cat(aux_parts).numpy()
        predictions[student_name + "_avg_head"] = torch.cat(avg_parts).numpy()
        predictions[student_name + "_folded"] = torch.cat(folded_parts).numpy()
        measured[student_name].update(
            aux=p.metrics(y_test, predictions[student_name + "_aux"]),
            folded=p.metrics(y_test, predictions[student_name + "_folded"]),
            agree=float((s_pred == predictions[student_name + "_aux"]).mean() * 100.0),
        )

    # Compare against exact frozen Student CE baseline.
    ce_uids, ce_y, ce_pred = p.student_ce_prediction(ref_student["path"], student_name)
    if p.uid_hash(ce_uids) != p.uid_hash(test_uids) or not np.array_equal(ce_y, y_test):
        raise ValueError("Frozen Student CE test UIDs/labels differ from current split")
    ce_metrics = p.metrics(y_test, ce_pred)
    eval_pred = predictions[student_name + "_folded"] if (head is not None and not parity) else s_pred
    eval_metrics = measured[student_name]["folded"] if (head is not None and not parity) else measured[student_name]
    diff_vs_ce = int(np.count_nonzero(s_pred != ce_pred))
    if parity and diff_vs_ce != 0:
        raise ValueError(
            f"Zero-KD parity failed for {student_name} {dataset} s{subject} seed{seed}: {diff_vs_ce} differing predictions"
        )

    identity = dict(
        teacher=p.TEACHER,
        student=student_name,
        dataset=dataset,
        subject=subject,
        seed=seed,
        arm=arm,
        parity=parity,
        student_parameters=s_native,
        student_initial=s_trace,
        student_preprocessing=s_prep,
        arm_module=arm_cfg,
        epoch_alignment=params["epoch_alignment"],
        teacher_epochs=teacher_epochs,
        student_epochs=student_epochs,
        teacher_target_sha256=t_manifest["npz_sha256"],
        source_manifest_sha256=source.source_manifest_sha256,
        train_uid_sha256=p.uid_hash(cal_uids),
        test_uid_sha256=p.uid_hash(test_uids),
        frozen_sha256=p.digest(frozen),
        rng_unchanged_by_head_initialization=rng_safe,
        environment=dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            nice=os.getpriority(os.PRIO_PROCESS, 0),
            cpu_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        ),
    )
    p.write_json(out / "resolved_identity.json", identity)

    result = dict(
        tag=p.TAG,
        frozen_sha256=p.digest(frozen),
        pair=f"{p.TEACHER}_{student_name}",
        teacher=p.TEACHER,
        student=student_name,
        dataset=dataset,
        subject=subject,
        seed=seed,
        arm=arm,
        parity=parity,
        models=measured,
        student_ce_reference=dict(path=ref_student["path"], metrics=ce_metrics),
        effective_metrics=eval_metrics,
        verification=dict(
            native_differing_predictions_vs_ce=diff_vs_ce,
            effective_delta_acc_vs_ce=float(eval_metrics["accuracy"] - ce_metrics["accuracy"]),
            effective_delta_ba_vs_ce=float(eval_metrics["balanced_accuracy"] - ce_metrics["balanced_accuracy"]),
        ),
        reparameterization=reparameterization,
        diagnostics=diagnostics,
        wall_seconds=time.monotonic() - started,
    )
    np.savez_compressed(out / "predictions.npz", uids=np.asarray(test_uids, dtype=str), y=y_test, **predictions)
    p.write_json(out / "evaluation.json", result)
    p.write_json(out / "training.json", dict(history=history))
    p.write_json(
        out / "completion.json",
        dict(
            evaluation_sha256=p.sha(out / "evaluation.json"),
            predictions_sha256=p.sha(out / "predictions.npz"),
            pair=result["pair"],
            dataset=dataset,
            arm=arm,
            subject=subject,
            seed=seed,
            parity=parity,
        ),
    )
    del s_model, s_opt, head, native
    return result


def run_group(frozen: dict, device: torch.device, dataset: str, subject: int, seed: int, include_parity: bool = True) -> None:
    protocol = frozen["protocol"]
    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    t_manifest, targets = load_verified_targets(frozen, dataset, subject, seed, cal_uids, test_uids, split["y_test"])

    generator = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=generator) for _ in range(int(frozen["parameters"]["student_epochs"]))]

    summary = {}
    for student in p.STUDENTS:
        if include_parity and subject == 0 and seed == 666:
            run_student_arm(
                frozen, device, dataset, subject, seed, student,
                "wcc_unified_pack4_v4_folded", source, split, cal_uids, test_uids,
                classes, orders, t_manifest, targets, parity=True,
            )
        for arm in p.ARMS:
            res = run_student_arm(
                frozen, device, dataset, subject, seed, student, arm,
                source, split, cal_uids, test_uids, classes, orders, t_manifest, targets, parity=False,
            )
            summary[f"{student}:{arm}"] = round(res["effective_metrics"]["accuracy"], 2)
    torch.cuda.empty_cache()
    print(json.dumps(dict(stage="student", dataset=dataset, subject=subject, seed=seed, acc=summary)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "worker"), required=True)
    parser.add_argument("--dataset", choices=tuple(p.DATASETS.keys()))
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=p.SEEDS)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--folder")
    args = parser.parse_args()

    frozen = p.freeze()
    device = setup_device(args.gpu)

    if args.mode == "single":
        if args.dataset is None or args.subject is None or args.seed is None:
            raise ValueError("--dataset, --subject, and --seed are required for single mode")
        run_group(frozen, device, args.dataset, args.subject, args.seed, include_parity=True)
        return

    all_groups = p.groups()
    mine = [g for idx, g in enumerate(all_groups) if idx % args.worker_count == args.worker_index]
    for g in mine:
        lock_path = p.ROOT / "locks" / f"{g['dataset']}_s{g['subject']}_seed{g['seed']}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_group(frozen, device, g["dataset"], g["subject"], g["seed"], include_parity=True)


if __name__ == "__main__":
    main()
