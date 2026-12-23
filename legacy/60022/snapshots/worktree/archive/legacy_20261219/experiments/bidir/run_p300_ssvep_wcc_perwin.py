"""Deterministic subject/seed group runner for 27-cell P300/SSVEP Per-Window WCC + Class-Weighted KD."""
from __future__ import annotations

from experiments.bidir import p300_ssvep_wcc_perwin_protocol as p  # thread limits first

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight, gradient_probe, student_objective
from collab.wcc_class_weighted_kd import (
    ClassWeightedDirectFCKDLoss,
    ClassWeightedWindowClassCAMKDLoss,
)
from collab.wcc_per_window_head import (
    PerWindowPack4TeacherProbe,
    PerWindowStudentHead,
    fold_per_window_student,
)
from experiments.storage import require_external_output


@contextmanager
def seeded(seed, device):
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


class ModelRNG:
    def __init__(self, seed, device):
        self.device = device
        self.cpu = torch.Generator().manual_seed(seed).get_state()
        self.cuda = torch.Generator(device=device).manual_seed(seed).get_state() if device.type == "cuda" else None

    @contextmanager
    def use(self):
        with torch.random.fork_rng(devices=[self.device.index] if self.cuda is not None else []):
            torch.set_rng_state(self.cpu)
            if self.cuda is not None:
                torch.cuda.set_rng_state(self.cuda, self.device)
            try:
                yield
            finally:
                self.cpu = torch.get_rng_state()
                if self.cuda is not None:
                    self.cuda = torch.cuda.get_rng_state(self.device)


def state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build(name, dataset, seed, device, cfg):
    entry = cfg["datasets"][dataset]
    channels, classes, samples = (entry[k] for k in ("channels", "classes", "samples_250"))
    arch = dict(cfg["architecture"][name])
    with seeded(seed + cfg["model_seed_offsets"][name], device):
        if name == "cbramod":
            from models.cbramod.adapter import _CBraModModel
            model = _CBraModModel(
                classes, channels, n_patch=int(arch.get("n_patch", 4)),
                dropout=arch["dropout"], feature_head=arch["feature_head"],
                pretrain=p.config.weight_path(name),
            ).to(device)
            forward = lambda m, x: m(x)[1]
        elif name == "labram":
            from models.labram.adapter import LaBraMAdapter
            adapter = LaBraMAdapter(device=device, dataset_name=dataset, **arch)
            model = adapter.build(classes)
            forward = lambda m, x: adapter.forward(m, x)[1]
        elif name == "neurogpt":
            from models.neurogpt.adapter import NeuroGPTAdapter
            adapter = NeuroGPTAdapter(
                device=device, input_channels=channels, samples=samples,
                head_dropout=arch["head_dropout"],
            )
            model = adapter.build(classes)
            forward = lambda m, x: m(x)[1]
        elif name == "ifnet":
            from models.ifnet.ifnet import IFNet
            model = IFNet(
                channels, samples, classes, use_filter_bank=True,
                patch_size=arch["ssvep_patch_size"] if classes == 12 else arch["erp_patch_size"],
            ).to(device)
            forward = lambda m, x: m(x)
        elif name == "eegnet":
            from models.eegnet.residual_eegnet import ResidualEEGNet
            model = ResidualEEGNet(channels, samples, classes).to(device)
            forward = lambda m, x: m(x)
        elif name == "adfcnn":
            from models.adfcnn.adfcnn import ADFCNN_Net
            model = ADFCNN_Net(channels, samples, classes).to(device)
            forward = lambda m, x: m(x)
        else:
            raise ValueError(name)
    return model, forward


def make_probe(model, name, spec, cfg):
    entry = cfg["datasets"][spec["dataset"]]
    samples = entry["samples_250"]
    chunks = 2 if samples == 1000 else 1
    tokens = chunks * ((samples // chunks - 25 + 1 - 75) // 15 + 1)
    return PerWindowPack4TeacherProbe(
        model, name, entry["classes"], entry["channels"],
        spec["seed"] + cfg["model_seed_offsets"][name] + cfg["module"]["probe_head_seed_offset"],
        target_steps=int(cfg["module"]["target_steps"]),
        seq_tokens=tokens if name == "neurogpt" else 4,
    )


def optimizer(model, recipe, cfg):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[recipe["optimizer"]]
    opt = cls(
        model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"],
        eps=cfg["optimizer_eps"], betas=tuple(cfg["optimizer_betas"]),
    )
    for group in opt.param_groups:
        group["base_lr"] = group["lr"]
    return opt


def cosine(opt, epoch, epochs):
    for group in opt.param_groups:
        group["lr"] = group["base_lr"] * 0.5 * (1.0 + np.cos(np.pi * epoch / epochs))


def target_path(spec, teacher):
    return require_external_output(p.CACHE / spec["dataset"] / f"s{spec['subject']}_seed{spec['seed']}" / teacher)


def load_targets(spec, teacher, frozen):
    path = target_path(spec, teacher)
    manifest = p.read(path.with_suffix(".json"))
    ce = p.run_folder(spec, teacher, "teacher_ce")
    if (
        manifest["frozen_sha256"] != p.digest(frozen) or manifest["spec"] != spec
        or manifest["teacher"] != teacher or p.sha256(path.with_suffix(".npz")) != manifest["sha256"]
        or p.sha256(ce / "predictions.npz") != manifest["teacher_predictions_sha256"]
    ):
        raise ValueError("Teacher target cache identity mismatch")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        return {k: torch.from_numpy(arrays[k].copy()) for k in ("trial", "maps")}


@torch.no_grad()
def evaluate(model, forward, x, batch, device, name, head=None, kind=None, alpha=0.5):
    model.eval()
    native_parts, result_parts, aux_parts = [], [], []
    gate = None
    folded = None
    handles, raw = [], {}
    if head is not None:
        head.eval()
        folded = (
            fold_per_window_student(model, head, name, alpha)
            if kind == "perwin_pack"
            else fold(model, head, name, "aux", alpha)
        )
        same_types = [type(m) for m in model.modules()] == [type(m) for m in folded.modules()]
        same_shapes = [(k, tuple(v.shape)) for k, v in model.state_dict().items()] == [
            (k, tuple(v.shape)) for k, v in folded.state_dict().items()
        ]
        gate = dict(
            max_abs_logit_diff=0.0, max_abs_native_output_diff=0.0, differing_predictions=0,
            extra_parameters=sum(v.numel() for v in folded.parameters()) - sum(v.numel() for v in model.parameters()),
            extra_inference_flops=0 if same_types and same_shapes else None,
            native_graph_types_and_shapes_preserved=same_types and same_shapes,
            hooks=sum(
                len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
                for m in folded.modules()
            ),
            alpha=alpha,
        )
        if name == "adfcnn":
            handles = [
                classifier(model, name).register_forward_hook(lambda m, x, y: raw.update(main=y.flatten(1))),
                classifier(folded, name).register_forward_hook(lambda m, x, y: raw.update(folded=y.flatten(1))),
            ]
    for chunk in x.split(batch):
        xb = chunk.to(device)
        z = forward(model, xb)
        native_parts.append(z.cpu())
        if head is not None:
            aux, _ = take(head, len(chunk))
            aux_parts.append(aux.cpu())
            expected = ensemble_scores(z, aux, name, alpha)
            z = forward(folded, xb)
            raw_diff = (
                float((raw["folded"] - ((1.0 - alpha) * raw["main"] + alpha * aux)).abs().max())
                if name == "adfcnn"
                else float((z - expected).abs().max())
            )
            gate["max_abs_logit_diff"] = max(raw_diff, gate["max_abs_logit_diff"])
            gate["max_abs_native_output_diff"] = max(float((z - expected).abs().max()), gate["max_abs_native_output_diff"])
            gate["differing_predictions"] += int((z.argmax(1) != expected.argmax(1)).sum())
        result_parts.append(z.cpu())
    for handle in handles:
        handle.remove()
    if gate and (
        gate["max_abs_logit_diff"] >= 1e-4 or gate["max_abs_native_output_diff"] >= 1e-4
        or gate["differing_predictions"] or gate["extra_parameters"]
        or gate["extra_inference_flops"] != 0 or gate["hooks"]
    ):
        raise ValueError(f"Literal zero-overhead folding failed: {gate}")
    aux_np = torch.cat(aux_parts).numpy() if aux_parts else None
    return torch.cat(result_parts).numpy(), torch.cat(native_parts).numpy(), aux_np, gate


def train(spec, name, arm, frozen, split, device, teacher=None, targets=None, parity=False):
    cfg = frozen["parameters"]
    out = p.run_folder(spec, name, arm, teacher)
    if parity:
        out = p.group_folder(spec) / "parity" / name
    if not parity:
        existing = p.validate_run(out, frozen, spec, name, arm, teacher)
        if existing:
            return existing

    started = time.monotonic()
    model, forward = build(name, spec["dataset"], spec["seed"], device, cfg)
    initial_sha256 = state_hash(model)
    rng = ModelRNG(spec["seed"] + cfg["model_seed_offsets"][name] + cfg["model_dropout_seed_offset"], device)
    recipe = cfg["methods"][arm]["models"][name]
    module = cfg["methods"][arm].get("module", cfg["module"])
    opt = optimizer(model, recipe, cfg)
    x = p.preprocess(split["x_cal"], name, spec["dataset"], cfg)
    xt = p.preprocess(split["x_test"], name, spec["dataset"], cfg)
    y = torch.from_numpy(split["y_cal"]).long().to(device)
    entry = cfg["datasets"][spec["dataset"]]
    weights = p.class_weights(split["y_cal"], entry["classes"], entry["weighted_ce"])
    weight = torch.as_tensor(weights, dtype=torch.float32, device=device) if weights is not None else None

    head = probe = probe_opt = None
    is_teacher = arm == "teacher_ce"
    is_wcc = arm == p.ARMS[-1]
    kind = "perwin_pack" if is_wcc else "aux"
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()

    if is_teacher:
        probe = make_probe(model, name, spec, cfg).to(device)
        probe_opt = torch.optim.AdamW(
            probe.parameters(), lr=cfg["module"]["probe_lr"], weight_decay=cfg["module"]["probe_wd"]
        )
        probe_opt.param_groups[0]["base_lr"] = cfg["module"]["probe_lr"]
    elif arm == "aux_fc_folded":
        head = receiver(
            model, name, "aux", entry["classes"],
            spec["seed"] + cfg["model_seed_offsets"][name] + cfg["module"]["head_seed_offset"],
        ).to(device)
        lr = recipe["lr"] * float(cfg["methods"][arm]["module"]["head_lr_mult"])
        opt.add_param_group(dict(params=list(head.parameters()), lr=lr, base_lr=lr))
    elif is_wcc:
        head = PerWindowStudentHead(
            model, name, entry["classes"],
            spec["seed"] + cfg["model_seed_offsets"][name] + cfg["module"]["head_seed_offset"],
            input_samples=entry["samples_250"],
            mode=cfg["module"]["head_mode"],
            target_steps=int(cfg["module"]["target_steps"]),
        ).to(device)
        lr = recipe["lr"] * float(cfg["dataset_head_lr_mult"][spec["dataset"]])
        opt.add_param_group(dict(params=list(head.parameters()), lr=lr, base_lr=lr))

    if not torch.equal(cpu_before, torch.get_rng_state()) or not torch.equal(cuda_before, torch.cuda.get_rng_state(device)):
        raise ValueError("Probe/auxiliary initialization changed native RNG")

    generator = torch.Generator().manual_seed(spec["seed"] + cfg["shuffle_seed_offset"])
    trial_series, map_series, history, diagnostics = [], [], [], []
    criterion = (
        ClassWeightedWindowClassCAMKDLoss(module["temperature"], module["target_steps"], module["use_entropy_gate"])
        if is_wcc
        else ClassWeightedDirectFCKDLoss(module.get("temperature", 4.0), module.get("use_entropy_gate", True))
    )
    use_cw_kd = bool(module.get("class_weighted_kd", False)) and (weight is not None)

    for epoch in range(cfg["epochs"]):
        model.train()
        if probe is not None:
            probe.train()
        order = torch.randperm(len(y), generator=generator)
        total = 0.0
        trial_epoch = torch.empty(len(y), entry["classes"]) if is_teacher else None
        map_epoch = torch.empty(len(y), entry["classes"], int(cfg["module"]["target_steps"])) if is_teacher else None
        effective = (
            effective_kd_weight(epoch + 1, **{k: module[k] for k in ("kd_weight", "warmup_epochs", "ramp_epochs")})
            if arm in p.ARMS
            else 0.0
        )
        if parity:
            effective = 0.0
        for bi, rows in enumerate(order.split(recipe["batch_size"])):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                z = forward(model, x[rows].to(device))
            ce = F.cross_entropy(z, y[rows], weight=weight, label_smoothing=cfg["label_smoothing"])
            auxiliary = maps = None
            if head is not None:
                auxiliary, maps = take(head, len(rows))
            if is_teacher:
                probe_z, probe_maps = probe.take(len(rows))
                map_epoch[rows] = probe_maps.detach().cpu()
                trial_epoch[rows] = z.detach().cpu()
            loss = ce
            if targets is not None and not is_teacher:
                sample = bi == 0 and epoch + 1 in (1, 5, 10, 50, 100)
                sw = weight[y[rows]] if use_cw_kd else None
                if is_wcc:
                    kd, diag = criterion(
                        targets["maps"][epoch, rows].to(device), maps,
                        compute_diagnostics=sample, sample_weight=sw,
                    )
                else:
                    kd, diag = criterion(
                        z if auxiliary is None else auxiliary,
                        targets["trial"][epoch, rows].to(device),
                        sample_weight=sw,
                    )
                if sample:
                    diagnostics.append(dict(
                        epoch=epoch + 1, scope="calibration_only", main_ce=float(ce.detach()),
                        kd_loss=float(kd.detach()), effective_weight=effective, **diag,
                        **gradient_probe(ce, effective * kd, model),
                    ))
                loss = student_objective(ce, kd, effective)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [v for g in opt.param_groups for v in g["params"]], cfg["clip_grad_norm"]
            )
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite training gradient")
            opt.step()
            if is_teacher:
                probe_opt.zero_grad(set_to_none=True)
                F.cross_entropy(probe_z, y[rows], weight=weight).backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), cfg["module"]["probe_clip"])
                probe_opt.step()
            total += float(loss.detach()) * len(rows)
        cosine(opt, epoch + 1, cfg["epochs"])
        if is_teacher:
            cosine(probe_opt, epoch + 1, cfg["epochs"])
            trial_series.append(trial_epoch)
            map_series.append(map_epoch)
        history.append(dict(epoch=epoch + 1, loss=total / len(y)))
        if (epoch + 1) % 25 == 0:
            p.write(out / "progress.json", dict(epoch=epoch + 1, epochs=100, elapsed_seconds=time.monotonic() - started))

    teacher_probe_metrics = None
    if probe is not None:
        model.eval()
        probe.eval()
        p_parts = []
        with torch.no_grad():
            for chunk in xt.split(recipe["batch_size"]):
                _ = forward(model, chunk.to(device))
                pz, _ = probe.take(len(chunk))
                p_parts.append(pz.cpu())
        teacher_probe_metrics = p.metrics(split["y_test"], torch.cat(p_parts).numpy())
        probe.close()

    logits, native, aux_logits, folding = evaluate(
        model, forward, xt, recipe["batch_size"], device, name,
        None if parity else head, kind, cfg["module"]["alpha"],
    )
    if head is not None:
        head.close()

    split_identity = frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]
    result = dict(
        spec=spec, model=name, arm=arm, teacher=teacher, frozen_sha256=p.digest(frozen),
        initial_model_sha256=initial_sha256, resolved_parameters=recipe, resolved_module=module,
        resolved_head_lr_mult=(
            float(cfg["dataset_head_lr_mult"][spec["dataset"]]) if is_wcc
            else (float(cfg["methods"][arm]["module"]["head_lr_mult"]) if arm == "aux_fc_folded" else None)
        ),
        epochs=100, split_identity=split_identity, preprocessing=cfg["architecture"][name],
        metrics=p.metrics(split["y_test"], logits),
        native_metrics=p.metrics(split["y_test"], native),
        aux_metrics=p.metrics(split["y_test"], aux_logits) if aux_logits is not None else None,
        teacher_probe_metrics=teacher_probe_metrics,
        folding=folding, diagnostics=diagnostics,
        wall_seconds=time.monotonic() - started, evaluation_scope="outer_test_final_only",
        cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        num_workers=0, nice=os.getpriority(os.PRIO_PROCESS, 0),
        thread_environment={k: os.environ[k] for k in p.THREAD_KEYS},
        environment=dict(
            torch=torch.__version__, cuda=torch.version.cuda,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        ),
        teacher_predictions_sha256=(
            p.sha256(p.run_folder(spec, teacher, "teacher_ce") / "predictions.npz") if teacher else None
        ),
        teacher_target_windows=(int(targets["maps"].shape[-1]) if targets is not None else None),
    )
    out.mkdir(parents=True, exist_ok=True)
    save_kw = dict(
        y=split["y_test"], uids=np.asarray(split["uids_test"], dtype=str),
        logits=logits, native_logits=native, prediction=logits.argmax(1),
    )
    if aux_logits is not None:
        save_kw["aux_logits"] = aux_logits
    np.savez_compressed(out / "predictions.npz", **save_kw)
    p.write(out / "training.json", dict(history=history))
    if parity:
        baseline = p.run_folder(spec, name, "student_ce")
        baseline_result = p.validate_run(baseline, frozen, spec, name, "student_ce")
        with np.load(baseline / "predictions.npz", allow_pickle=False) as data:
            result["differing_predictions"] = int(np.count_nonzero(logits.argmax(1) != data["prediction"]))
            result["max_abs_logit_diff"] = float(np.max(np.abs(logits - data["logits"])))
        if (
            result["differing_predictions"] or baseline_result["initial_model_sha256"] != initial_sha256
            or result["max_abs_logit_diff"] != 0.0
        ):
            raise ValueError("Zero-KD does not reproduce matched Student CE exactly")
        result["kd_weight"] = 0.0
    p.write(out / "evaluation.json", result)
    p.write(out / "completion.json", {n: p.sha256(out / n) for n in ("evaluation.json", "predictions.npz")})
    if is_teacher:
        target = target_path(spec, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, trial=torch.stack(trial_series).numpy(), maps=torch.stack(map_series).numpy())
        tmp.replace(target.with_suffix(".npz"))
        p.write(target.with_suffix(".json"), dict(
            spec=spec, teacher=name, frozen_sha256=p.digest(frozen),
            sha256=p.sha256(target.with_suffix(".npz")),
            teacher_predictions_sha256=p.sha256(out / "predictions.npz"),
        ))
    if not parity:
        p.validate_run(out, frozen, spec, name, arm, teacher)
    print(f"[DONE] {spec} {name} {arm} parity={parity} bca={result['metrics']['balanced_accuracy']:.2f} ({result['wall_seconds']:.1f}s)", flush=True)
    return result


def smoke(spec, frozen, split, device):
    cfg = frozen["parameters"]
    entry = cfg["datasets"][spec["dataset"]]
    checks = []
    for name in p.TEACHERS + p.STUDENTS:
        model, forward = build(name, spec["dataset"], spec["seed"], device, cfg)
        x = p.preprocess(split["x_cal"][:2], name, spec["dataset"], cfg).to(device)
        recipe = cfg["methods"]["teacher_ce" if name in p.TEACHERS else "student_ce"]["models"][name]
        opt = optimizer(model, recipe, cfg)
        weight_values = p.class_weights(split["y_cal"], entry["classes"], entry["weighted_ce"])
        weight = torch.as_tensor(weight_values, dtype=torch.float32, device=device) if weight_values is not None else None
        y = torch.as_tensor(split["y_cal"][:2], device=device)
        probe = make_probe(model, name, spec, cfg).to(device) if name in p.TEACHERS else None
        z = forward(model, x)
        loss = F.cross_entropy(z, y, weight=weight)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise ValueError("Nonfinite smoke optimizer step")
        opt.step()
        if probe:
            probe_z, maps = probe.take(2)
            if maps.shape[-1] != 4:
                raise ValueError(f"Expected 4 teacher windows, got {tuple(maps.shape)}")
            checks.append(dict(model=name, input=list(x.shape), probe=list(maps.shape), logits=list(z.shape)))
            F.cross_entropy(probe_z, y, weight=weight).backward()
            probe.close()
        else:
            checks.append(dict(model=name, input=list(x.shape), logits=list(z.shape)))
            head_aux = receiver(model, name, "aux", entry["classes"], 123).to(device)
            _, _, _, gate_aux = evaluate(model, forward, x.cpu(), 2, device, name, head_aux, "aux")
            head_aux.close()
            checks[-1]["aux_folding"] = gate_aux
            head_pw = PerWindowStudentHead(model, name, entry["classes"], 123, entry["samples_250"], mode="pack", target_steps=4).to(device)
            _, _, _, gate_pw = evaluate(model, forward, x.cpu(), 2, device, name, head_pw, "perwin_pack")
            head_pw.close()
            checks[-1]["perwin_folding"] = gate_pw
        del model, probe, opt
    p.write(p.group_folder(spec) / "smoke.json", dict(
        frozen_sha256=p.digest(frozen), checks=checks, optimizer_step_verified=True,
    ))


def run(args):
    spec = dict(dataset=args.dataset, subject=args.subject, seed=args.seed)
    out = p.group_folder(spec)
    if args.folder and Path(args.folder).resolve() != out:
        raise ValueError("Reservation folder mismatch")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.read(p.ROOT / "frozen.json")
        p.verify_frozen(frozen)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        if torch.__version__ != "2.1.0+cu118" or os.getpriority(os.PRIO_PROCESS, 0) < 10:
            raise RuntimeError("Require labram PyTorch 2.1.0+cu118 and nice >=10")
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        source, split = p.load_split(spec, frozen["parameters"])
        expected = frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]
        if (
            source.manifest_sha256 != frozen["sources"][spec["dataset"]]["manifest_sha256"]
            or p.digest(split["uids_cal"]) != expected["cal_uid_sha256"]
            or p.digest(split["uids_test"]) != expected["test_uid_sha256"]
        ):
            raise ValueError("Source or split identity mismatch")
        if args.smoke:
            return smoke(spec, frozen, split, device)
        if p.group_complete(spec, frozen):
            return
        for student in p.STUDENTS:
            train(spec, student, "student_ce", frozen, split, device)
        for teacher in p.TEACHERS:
            todo = [
                (s, a) for s in p.STUDENTS for a in p.ARMS
                if not p.validate_run(p.run_folder(spec, s, a, teacher), frozen, spec, s, a, teacher)
            ]
            if not todo:
                continue
            train(spec, teacher, "teacher_ce", frozen, split, device)
            targets = load_targets(spec, teacher, frozen)
            for student in p.STUDENTS:
                if teacher == "cbramod" and spec["subject"] == 1 and spec["seed"] == 666:
                    parity_path = p.group_folder(spec) / "parity" / student / "evaluation.json"
                    if not parity_path.exists():
                        train(spec, student, p.ARMS[-1], frozen, split, device, teacher, targets, parity=True)
                for arm in p.ARMS:
                    if (student, arm) in todo:
                        train(spec, student, arm, frozen, split, device, teacher, targets)
            del targets
        if not p.group_complete(spec, frozen):
            raise ValueError("Group completed without all validated arms")
        p.write(out / "group_completion.json", dict(spec=spec, frozen_sha256=p.digest(frozen), trainings=33))
        for teacher in p.TEACHERS:
            for suffix in (".npz", ".json"):
                target_path(spec, teacher).with_suffix(suffix).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=p.DATASETS, required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--folder")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
