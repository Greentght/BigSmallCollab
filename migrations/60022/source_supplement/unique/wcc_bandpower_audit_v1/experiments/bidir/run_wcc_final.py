"""WCC-Final runner: frozen native CE replay, branch-aligned ADFCNN, Phase A gates."""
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
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold as historical_fold, receiver as historical_receiver, take
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.direct_fc_kd import effective_kd_weight, gradient_probe, student_objective
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_final_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


from collab.wcc_final_adfcnn import BranchAlignedADFReceiver, fold_branch_aligned_adfcnn
from experiments.bidir.wcc_final_preprocessing import prepare_input, numeric_backend


def receiver(model, architecture, kind, classes, seed, input_samples=1000, target_steps=4):
    if architecture == 'adfcnn':
        return BranchAlignedADFReceiver(model, classes, seed, input_samples, target_steps)
    return historical_receiver(model, architecture, kind, classes, seed)


def fold(model, head, architecture, kind, alpha=.5):
    return fold_branch_aligned_adfcnn(model, head, alpha) if architecture == 'adfcnn' else historical_fold(model, head, architecture, kind, alpha)


def apply_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int = 100) -> float:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for group in opt.param_groups:
        group["lr"] = float(group["base_lr"]) * factor
    return factor


def _setup_device(gpu: int) -> torch.device:
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.__version__ != "2.1.0+cu118" or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError(
            f"Retained CE environment (2.1.0+cu118) and nice>=10 required, got {torch.__version__}, nice={os.getpriority(os.PRIO_PROCESS, 0)}"
        )
    return device


def _run_teacher_trajectory(
    teacher_name: str,
    dataset: str,
    split: dict,
    classes: int,
    seed: int,
    device: torch.device,
    ref_teacher: dict,
    protocol: dict,
    module: dict,
    orders: list[torch.Tensor],
) -> tuple[list[torch.Tensor], np.ndarray, dict, dict]:
    """Run deterministic frozen-CE-replay teacher + detached WCC probe for 100 epochs."""
    t_adapter, t_model, t_stream, t_trace = build_ce_replay(
        teacher_name, dataset, split, classes, seed, device, ref_teacher, protocol
    )
    t_x_cal, t_x_test, t_prep = prepare_input(teacher_name, dataset, split, t_adapter)
    if teacher_name == 'mirepnet':
        original_ea = p.read(ref_teacher['path'])['identity']['mirepnet_ea_sha256']
        if t_prep['ea_sha256'] != original_ea:
            raise ValueError('Retained MIRepNet calibration EA differs from original CE')
    t_native = ref_teacher["parameters"]
    t_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t_native["optimizer_type"]]
    t_lr = float(t_native["lr"])
    t_opt = t_cls(
        t_model.parameters(),
        lr=t_lr,
        weight_decay=float(t_native["weight_decay"]),
        eps=float(t_native["optimizer_eps"]),
        betas=tuple(t_native["optimizer_betas"]),
    )
    for g in t_opt.param_groups:
        g["base_lr"] = t_lr

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    probe = UnifiedPack4TeacherProbe(
        t_model,
        teacher_name,
        classes,
        int(split["x_cal_raw"].shape[1]),
        seed + int(module["probe_head_seed_offset"]) + int(protocol["model_seed_offsets"][teacher_name]),
        target_steps=int(module["target_steps"]),
    ).to(device)
    n_cal = len(split["y_cal"])
    lr_scale = max(1.0, float(module["low_shot_lr_ref_trials"]) / float(n_cal))
    probe_lr = float(module["probe_lr"]) * lr_scale
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=probe_lr, weight_decay=float(module["probe_wd"]))
    for g in probe_opt.param_groups:
        g["base_lr"] = probe_lr
    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Teacher probe initialization changed native RNG")

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    t_batch = int(t_native["batch_size"])
    target_steps = int(module["target_steps"])
    epoch_maps_series: list[torch.Tensor] = []

    for ep in range(100):
        t_model.train()
        order = orders[ep]
        ep_maps = torch.empty(len(labels), classes, target_steps, device=device)
        for rows in order.split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]
            probe_logits, maps = probe.take(len(rows))
            ep_maps[rows] = F.adaptive_avg_pool1d(maps.detach(), target_steps)
            y_b = labels[rows].to(device)
            ce = F.cross_entropy(z_t, y_b, label_smoothing=float(t_native["label_smoothing"]))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_native["clip_grad_norm"])
            t_opt.step()

            probe_opt.zero_grad(set_to_none=True)
            probe_ce = F.cross_entropy(probe_logits, y_b)
            probe_ce.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float(module["probe_clip"]))
            probe_opt.step()

        apply_cosine_lr(t_opt, ep + 1, 100)
        apply_cosine_lr(probe_opt, ep + 1, 100)
        epoch_maps_series.append(ep_maps)

    t_model.eval()
    t_parts = []
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            t_parts.append(t_adapter.forward(t_model, chunk.to(device))[1].argmax(-1).cpu())
    t_pred = torch.cat(t_parts).numpy()
    probe.close()
    del t_model, t_opt, probe, probe_opt
    return epoch_maps_series, t_pred, t_trace, t_prep


def _run_student_for_spec(
    frozen: dict,
    spec: dict,
    device: torch.device,
    source_manifest_sha256: str,
    split: dict,
    cal_uids: list[str],
    test_uids: list[str],
    classes: int,
    orders: list[torch.Tensor],
    epoch_maps_series: list[torch.Tensor],
    t_pred: np.ndarray,
    t_trace: dict,
    t_prep: dict,
    teacher_wall_share: float,
) -> dict:
    out = require_external_output(p.folder(spec))
    out.mkdir(parents=True, exist_ok=True)
    if p.validate_job(frozen, spec):
        return p.read(out / "evaluation.json")

    started = time.monotonic()
    module = p.expected_module(frozen, spec)
    if float(module["aux_ce_weight"]) != 0.0:
        raise ValueError("aux_ce_weight (cam_weight) must be strictly 0.0")

    protocol = frozen["protocol"]
    pair, dataset, subject, seed = (spec[k] for k in ("pair", "dataset", "subject", "seed"))
    teacher_name, student_name = pair.split("_")
    refs_map = frozen["references"][p.ref_key(pair, dataset, subject, seed)]["ce"]
    ref_teacher, ref_student = refs_map[teacher_name], refs_map[student_name]

    for ref in (ref_teacher, ref_student):
        for field, value in (
            ("source_manifest_sha256", source_manifest_sha256),
            ("train_uid_sha256", f.uid_hash(cal_uids)),
            ("test_uid_sha256", f.uid_hash(test_uids)),
        ):
            if value != ref["identity"][field]:
                raise ValueError("Broadband source or frozen split changed")

    s_adapter, s_model, s_stream, s_trace = build_ce_replay(
        student_name, dataset, split, classes, seed, device, ref_student, protocol
    )
    s_x_cal, s_x_test, s_prep = prepare_input(student_name, dataset, split, s_adapter)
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

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    head = receiver(
        s_model,
        student_name,
        "cam",
        classes,
        seed + int(module["head_seed_offset"]) + int(protocol["model_seed_offsets"][student_name]),
        input_samples=int(s_x_cal.shape[-1]), target_steps=int(module["target_steps"]),
    ).to(device)
    n_cal = len(split["y_cal"])
    lr_scale = max(1.0, float(module["low_shot_lr_ref_trials"]) / float(n_cal))
    head_lr = base_lr * float(module["head_lr_mult"]) * lr_scale
    s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
    rng_safe = torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))
    if not rng_safe:
        raise ValueError("Head initialization changed native RNG")

    architecture = dict(
        student_parameters=sum(v.numel() for v in s_model.parameters()),
        auxiliary_parameters=sum(v.numel() for v in head.parameters()),
        teacher_probe=True,
        folding=True,
        rng_unchanged_by_head_initialization=rng_safe,
        native_classifier=type(classifier(s_model, student_name)).__name__,
        adfcnn_native_logsoftmax=(student_name == "adfcnn"),
    )
    if n_cal != p.learning_rates(frozen, spec)["n_cal"]:
        raise ValueError("Actual calibration count differs from frozen split")
    identity = dict(
        **p.learning_rates(frozen, spec),
        numeric_backend=numeric_backend(),
        parameters={teacher_name: ref_teacher["parameters"], student_name: ref_student["parameters"]},
        initial={teacher_name: t_trace, student_name: s_trace},
        preprocessing={teacher_name: t_prep, student_name: s_prep},
        protocol=protocol,
        module=module,
        source_manifest_sha256=source_manifest_sha256,
        train_uid_sha256=f.uid_hash(cal_uids),
        test_uid_sha256=f.uid_hash(test_uids),
        epochs=100,
        CPU_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        dataloader_workers=0,
        runner_sha256=f.sha(__file__),
        frozen_sha256=p.frozen_hash(frozen),
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        effective_nice=os.getpriority(os.PRIO_PROCESS, 0),
        thread_environment={k: os.environ[k] for k in p.THREAD_KEYS},
        target_timing="teacher native training forward before CE/probe updates; same-epoch aligned calibration rows",
    )
    f.write_json(out / "resolved_identity.json", identity)

    crit = WindowClassCAMKDLoss(
        temperature=float(module["temperature"]),
        target_steps=int(module["target_steps"]),
        use_entropy_gate=bool(module["use_entropy_gate"]),
    )
    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    s_batch = int(s_native["batch_size"])
    history, diagnostics = [], []

    for ep in range(100):
        s_model.train()
        order = orders[ep]
        ep_maps = epoch_maps_series[ep]
        effective = effective_kd_weight(
            ep + 1,
            kd_weight=float(module["kd_weight"]),
            warmup_epochs=int(module["warmup_epochs"]),
            ramp_epochs=int(module["ramp_epochs"]),
        )
        total = 0.0
        for bi, rows in enumerate(order.split(s_batch)):
            s_opt.zero_grad(set_to_none=True)
            with s_stream.use(len(rows)):
                z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
            y_b = labels[rows].to(device)
            main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_native["label_smoothing"]))
            _, s_maps = take(head, len(rows))
            sample = bi == 0 and (ep + 1) in p.DIAGNOSTIC_EPOCHS
            kd, diag = crit(ep_maps[rows], s_maps, compute_diagnostics=sample)
            if sample:
                grad = gradient_probe(main_ce, effective * kd, s_model)
                diagnostics.append(
                    dict(
                        epoch=ep + 1,
                        scope="calibration_training_batch",
                        batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),
                        kd_loss=float(kd.detach()),
                        main_ce=float(main_ce.detach()),
                        effective_weight=effective,
                        **grad,
                        **diag,
                    )
                )
            loss = student_objective(main_ce, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite KD loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [v for g in s_opt.param_groups for v in g["params"]],
                s_native["clip_grad_norm"],
            )
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite student gradient")
            s_opt.step()
            total += float(loss.detach()) * len(rows)

        apply_cosine_lr(s_opt, ep + 1, 100)
        history.append(dict(epoch=ep + 1, student_loss=total / len(labels)))

    # Evaluate & verify exact zero-overhead folding at config-specified `alpha`
    s_model.eval()
    head.eval()
    alpha = float(module["alpha"])
    native = fold(s_model, head, student_name, "cam", alpha=alpha)
    count = sum(v.numel() for v in s_model.parameters())
    folded_count = sum(v.numel() for v in native.parameters())
    hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks) for m in native.modules())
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
        max_abs_pooled_folded_diff=0.0 if student_name == "adfcnn" else None,
        differing_predictions=0,
        native_module_types_preserved=types,
        definition="raw Conv2d logit weighted average; native LogSoftmax verified separately"
        if student_name == "adfcnn"
        else "linear score weighted average",
    )

    raw_scores = {}
    raw_handles = []
    if student_name == "adfcnn":
        raw_handles = [
            classifier(s_model, student_name).register_forward_hook(
                lambda _m, _x, z: raw_scores.update(main=z.detach().flatten(1), feature=_x[0].detach())
            ),
            classifier(native, student_name).register_forward_hook(
                lambda _m, _x, z: raw_scores.update(folded=z.detach().flatten(1))
            ),
        ]

    parts, aux_parts, avg_parts, folded_parts = [], [], [], []
    with torch.no_grad():
        for chunk in s_x_test.split(s_batch):
            z = s_adapter.forward(s_model, chunk.to(device))[1]
            parts.append(z.argmax(-1).cpu())
            aux_z, _ = take(head, len(chunk))
            avg_z = ensemble_scores(z, aux_z, student_name, alpha)
            folded_z = native(chunk.to(device))
            output_diff = float((folded_z - avg_z).abs().max())
            linear_avg = ((1.0 - alpha) * raw_scores["main"] + alpha * aux_z) if student_name == "adfcnn" else avg_z
            linear_folded = raw_scores["folded"] if student_name == "adfcnn" else folded_z
            diff = float((linear_folded - linear_avg).abs().max())
            if student_name == 'adfcnn':
                extra = head.readout.weight[:, :, 0, None, None] * head.c[None, None, None, :]
                folded_aux = F.conv2d(raw_scores['feature'], extra, head.readout.bias).flatten(1)
                pooled_diff = float((folded_aux - aux_z).abs().max())
                if pooled_diff >= 1e-4 or diff >= 1e-4:
                    raise ValueError('ADFCNN exact aligned pooling/folding tolerance exceeded')
                reparameterization['max_abs_pooled_folded_diff'] = max(pooled_diff, reparameterization['max_abs_pooled_folded_diff'])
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
    head.close()

    s_pred = torch.cat(parts).numpy()
    predictions = {
        teacher_name: t_pred,
        student_name: s_pred,
        student_name + "_aux": torch.cat(aux_parts).numpy(),
        student_name + "_avg_head": torch.cat(avg_parts).numpy(),
        student_name + "_folded": torch.cat(folded_parts).numpy(),
    }
    measured = {
        teacher_name: p.metrics(split["y_test"], t_pred),
        student_name: p.metrics(split["y_test"], s_pred),
    }
    measured[student_name].update(
        aux=p.metrics(split["y_test"], predictions[student_name + "_aux"]),
        folded=p.metrics(split["y_test"], predictions[student_name + "_folded"]),
        agree=float((s_pred == predictions[student_name + "_aux"]).mean() * 100.0),
    )

    verification = {}
    for model_name, ref, pred_arr in ((teacher_name, ref_teacher, t_pred), (student_name, ref_student, s_pred)):
        baseline = p.prediction(ref["path"], model_name)[2]
        verification[model_name] = dict(
            differing_predictions_vs_ce=int(np.count_nonzero(pred_arr != baseline)),
            delta_vs_ce=measured[model_name]["accuracy"] - p.metrics(split["y_test"], baseline)["accuracy"],
        )

    result = dict(
        **p.learning_rates(frozen, spec),
        job=spec,
        identity=identity,
        pair=pair,
        dataset=dataset,
        subject=subject,
        seed=seed,
        module=module,
        epochs=100,
        evaluation_scope="test",
        models=measured,
        diagnostics=diagnostics,
        architecture=architecture,
        reparameterization=reparameterization,
        verification=verification,
        wall_seconds=(time.monotonic() - started) + teacher_wall_share,
    )
    np.savez_compressed(out / "predictions.npz", uids=np.asarray(test_uids, dtype=str), y=split["y_test"], **predictions)
    f.write_json(out / "evaluation.json", result)
    f.write_json(out / "training.json", dict(history=history))
    p.validate_result(frozen, spec)
    f.write_json(
        out / "completion.json",
        dict(
            evaluation_sha256=f.sha(out / "evaluation.json"),
            predictions_sha256=f.sha(out / "predictions.npz"),
            job=spec,
        ),
    )
    return result


def run_single_job(spec: dict, gpu: int) -> dict:
    frozen = p.read(p.ROOT / "frozen.json")
    p.verify_frozen(frozen)
    if p.validate_job(frozen, spec):
        return p.read(p.folder(spec) / "evaluation.json")

    device = _setup_device(gpu)
    seed, subject, pair, dataset = (spec[k] for k in ("seed", "subject", "pair", "dataset"))
    teacher_name = pair.split("_")[0]
    protocol = frozen["protocol"]
    module = p.expected_module(frozen, spec)

    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    generator = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=generator) for _ in range(100)]

    t_started = time.monotonic()
    ref_teacher = frozen["references"][p.ref_key(pair, dataset, subject, seed)]["ce"][teacher_name]
    epoch_maps, t_pred, t_trace, t_prep = _run_teacher_trajectory(
        teacher_name, dataset, split, classes, seed, device, ref_teacher, protocol, module, orders
    )
    t_elapsed = time.monotonic() - t_started

    return _run_student_for_spec(
        frozen=frozen,
        spec=spec,
        device=device,
        source_manifest_sha256=source.source_manifest_sha256,
        split=split,
        cal_uids=cal_uids,
        test_uids=test_uids,
        classes=classes,
        orders=orders,
        epoch_maps_series=epoch_maps,
        t_pred=t_pred,
        t_trace=t_trace,
        t_prep=t_prep,
        teacher_wall_share=t_elapsed,
    )


def run_teacher_group(teacher_name: str, dataset: str, subject: int, seed: int, gpu: int) -> list[dict]:
    frozen = p.read(p.ROOT / "frozen.json")
    p.verify_frozen(frozen)
    group = next(g for g in p.formal_groups(frozen) if all(g[k] == v for k, v in dict(teacher=teacher_name, dataset=dataset, subject=subject, seed=seed).items()))
    specs = group["jobs"]
    pending_specs = [sp for sp in specs if not p.validate_job(frozen, sp)]
    if not pending_specs:
        return [p.read(p.folder(sp) / "evaluation.json") for sp in specs]

    device = _setup_device(gpu)
    protocol = frozen["protocol"]
    # All 3 student pairs in this dataset share the exact same dataset-level module recipe
    module = p.expected_module(frozen, pending_specs[0])

    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    generator = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=generator) for _ in range(100)]

    t_started = time.monotonic()
    ref_teacher = frozen["references"][p.ref_key(f"{teacher_name}_{p.STUDENTS[0]}", dataset, subject, seed)]["ce"][teacher_name]
    epoch_maps, t_pred, t_trace, t_prep = _run_teacher_trajectory(
        teacher_name, dataset, split, classes, seed, device, ref_teacher, protocol, module, orders
    )
    t_share = (time.monotonic() - t_started) / len(pending_specs)

    results = []
    for sp in specs:
        out_dir = require_external_output(p.folder(sp))
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            res = _run_student_for_spec(
                frozen=frozen,
                spec=sp,
                device=device,
                source_manifest_sha256=source.source_manifest_sha256,
                split=split,
                cal_uids=cal_uids,
                test_uids=test_uids,
                classes=classes,
                orders=orders,
                epoch_maps_series=epoch_maps,
                t_pred=t_pred,
                t_trace=t_trace,
                t_prep=t_prep,
                teacher_wall_share=t_share,
            )
            results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("job", "group"), required=True)
    parser.add_argument("--pair")
    parser.add_argument("--teacher", choices=p.TEACHERS)
    parser.add_argument("--dataset", choices=tuple(p.DATASETS.keys()), required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--spotcheck", action="store_true")
    parser.add_argument("--folder", type=Path, required=True, help="Shared reservation identity; validated against job/group output")
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()

    if args.mode == "job":
        if not args.pair:
            raise ValueError("--pair required for --mode job")
        spec = p.job(args.pair, args.dataset, p.ARM, args.subject, args.seed, args.parity, args.spotcheck)
        out = require_external_output(p.folder(spec))
        if args.folder != out:
            raise ValueError("Reservation folder differs from actual job")
        out.mkdir(parents=True, exist_ok=True)
        try:
            with (out / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run_single_job(spec, args.gpu)
                if args.spotcheck:
                    p.validate_spotcheck(p.read(p.ROOT / "frozen.json"), spec)
        except BaseException:
            f.write_json(out / "failure.json", dict(pid=os.getpid(), error=traceback.format_exc(), updated_unix=time.time()))
            raise
    else:
        if not args.teacher:
            raise ValueError("--teacher required for --mode group")
        run_teacher_group(args.teacher, args.dataset, args.subject, args.seed, args.gpu)


if __name__ == "__main__":
    main()
