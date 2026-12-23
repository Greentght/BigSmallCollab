"""Train or run the zero-aux parity gate for WCC Temporal-CE."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import fcntl
import random
import time
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_preprocessing as preprocessing
from experiments.bidir import wcc_temporal_ce_all15_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_wcc_final import (
    _setup_device, apply_cosine_lr, fold, receiver,
)
from experiments.storage import require_external_output


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _native_optimizer(model, native):
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[native["optimizer_type"]]
    base_lr = float(native["lr"])
    optimizer = optimizer_class(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(native["weight_decay"]),
        eps=float(native["optimizer_eps"]),
        betas=tuple(native["optimizer_betas"]),
    )
    for group in optimizer.param_groups:
        group["base_lr"] = base_lr
    return optimizer


def _optimizer_groups(optimizer):
    return [dict(
        lr=float(group["lr"]),
        base_lr=float(group["base_lr"]),
        weight_decay=float(group["weight_decay"]),
        eps=float(group["eps"]),
        betas=list(group["betas"]),
        parameter_count=sum(parameter.numel() for parameter in group["params"]),
    ) for group in optimizer.param_groups]


def _raw_classifier_output(model, student):
    if student == "adfcnn":
        return classifier(model, student)
    return None


def run_job(spec, gpu):
    frozen = p.verify_frozen()
    if p.validate_job(frozen, spec):
        return p.read(p.folder(spec) / "evaluation.json")

    device = _setup_device(gpu)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dataset, student, subject, seed = (spec[k] for k in ("dataset", "student", "subject", "seed"))
    module = p.expected_module(frozen["parameters"], spec)
    reference = p.reference_for(frozen, spec)
    protocol = frozen["protocol"]

    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = fixed.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    source_manifest_sha256 = getattr(source, "source_manifest_sha256", None)
    if not source_manifest_sha256:
        raise ValueError("Broadband dataset loader did not expose its source manifest identity")
    if fixed.uid_hash(cal_uids) != reference["identity"]["train_uid_sha256"]:
        raise ValueError("Calibration UID order differs from retained Student CE")
    if fixed.uid_hash(test_uids) != reference["identity"]["test_uid_sha256"]:
        raise ValueError("Outer-test UID order differs from retained Student CE")
    if source_manifest_sha256 != reference["identity"]["source_manifest_sha256"]:
        raise ValueError("Broadband source manifest differs from retained Student CE")

    generator = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=generator) for _ in range(100)]
    adapter, model, stream, initial_trace = build_ce_replay(
        student, dataset, split, classes, seed, device, reference, protocol,
    )
    x_cal, x_test, prep_trace = preprocessing.prepare_input(student, dataset, split, adapter)
    if tuple(x_cal.shape[:1]) != (len(split["y_cal"]),) or tuple(x_test.shape[:1]) != (len(split["y_test"]),):
        raise ValueError("Student preprocessing changed the calibration/test split size")
    if prep_trace.get("policy") != "configured_native_adapter" or "ea_sha256" in prep_trace:
        raise ValueError("WCC-Final student input must use its native broadband adapter without EA")

    native = reference["parameters"]
    optimizer = _native_optimizer(model, native)
    cpu_rng_before_head = torch.get_rng_state().clone()
    cuda_rng_before_head = torch.cuda.get_rng_state(device).clone()
    head_seed = seed + int(module["head_seed_offset"]) + int(protocol["model_seed_offsets"][student])
    head = receiver(
        model, student, "cam", classes, head_seed,
        input_samples=int(x_cal.shape[-1]), target_steps=int(module["target_steps"]),
    ).to(device)
    head_init_sha256 = fixed.state_hash(head)
    n_cal = len(split["y_cal"])
    lr_scale = max(1.0, float(module["low_shot_lr_ref_trials"]) / n_cal)
    native_lr = float(native["lr"])
    head_lr = native_lr * float(module["head_lr_mult"]) * lr_scale
    expected_head_lr = native_lr * float(module["student_head_lr_mult"][student]) * max(1.0, 40.0 / n_cal)
    _check(abs(head_lr - expected_head_lr) < 1e-15, "Head LR differs from WCC-Final student recipe")
    optimizer.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
    rng_unchanged = (
        torch.equal(cpu_rng_before_head, torch.get_rng_state())
        and torch.equal(cuda_rng_before_head, torch.cuda.get_rng_state(device))
    )
    _check(rng_unchanged, "Shared-head initialization changed native model RNG")

    optimizer_groups = _optimizer_groups(optimizer)
    _check(len(optimizer_groups) == 2, "Expected the WCC native model and shared-head optimizer groups")
    _check(optimizer_groups[1]["weight_decay"] == optimizer_groups[0]["weight_decay"], "Head weight decay differs from WCC-Final")
    _check(optimizer_groups[1]["eps"] == optimizer_groups[0]["eps"], "Head optimizer epsilon differs from WCC-Final")
    _check(optimizer_groups[1]["betas"] == optimizer_groups[0]["betas"], "Head optimizer betas differ from WCC-Final")

    output = require_external_output(p.folder(spec))
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(
        job=spec,
        module=module,
        protocol=protocol,
        parameters=native,
        initial=initial_trace,
        initial_model_sha256=initial_trace.get("initial_model_sha256"),
        shared_head=dict(
            kind="single shared linear readout",
            seed=head_seed,
            state_sha256=head_init_sha256,
            head_lr=head_lr,
            lr_scale=lr_scale,
            alpha=float(module["alpha"]),
            target_steps=int(module["target_steps"]),
            receiver_version=("branch_aligned_interval_overlap_v1" if student == "adfcnn" else "native_temporal_cam_v1"),
            rng_unchanged_by_initialization=rng_unchanged,
        ),
        optimizer=dict(
            type=native["optimizer_type"],
            scheduler="epoch_cosine",
            scheduler_update="epoch_end",
            native_batch_size=int(native["batch_size"]),
            weight_decay=float(native["weight_decay"]),
            eps=float(native["optimizer_eps"]),
            betas=list(native["optimizer_betas"]),
            clip_grad_norm=float(native["clip_grad_norm"]),
            label_smoothing=float(native["label_smoothing"]),
            parameter_groups=optimizer_groups,
        ),
        source_manifest_sha256=source_manifest_sha256,
        train_uid_sha256=fixed.uid_hash(cal_uids),
        test_uid_sha256=fixed.uid_hash(test_uids),
        input_preprocessing="verified_broadband_canonical_4s_250Hz",
        student_EA=False,
        preprocessing=prep_trace,
        epochs=100,
        CPU_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        dataloader_workers=0,
        allow_tf32=False,
        runner_sha256=p.sha(Path(__file__)),
        frozen_sha256=p.frozen_hash(frozen),
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        effective_nice=os.getpriority(os.PRIO_PROCESS, 0),
        thread_environment={key: os.environ.get(key) for key in p.EXTENDED_THREAD_KEYS},
    )
    fixed.write_json(output / "resolved_identity.json", identity)

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    batch_size = int(native["batch_size"])
    clip_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    history = []
    updates = 0
    started = time.monotonic()
    for epoch_index, order in enumerate(orders):
        epoch = epoch_index + 1
        model.train()
        effective_lambda = effective_kd_weight(
            epoch,
            kd_weight=float(module["kd_weight"]),
            warmup_epochs=int(module["warmup_epochs"]),
            ramp_epochs=int(module["ramp_epochs"]),
        )
        total_loss = 0.0
        main_total = 0.0
        aux_total = 0.0
        for rows in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                main = adapter.forward(model, x_cal[rows].to(device))[1]
            _, feature_maps = take(head, len(rows))
            window_logits = F.adaptive_avg_pool1d(feature_maps, int(module["target_steps"]))
            y_batch = labels[rows].to(device)
            main_ce = F.cross_entropy(main, y_batch, label_smoothing=float(native["label_smoothing"]))
            if effective_lambda > 0.0:
                auxiliary_ce = p.temporal_ce_loss(window_logits, y_batch)
                loss = main_ce + effective_lambda * auxiliary_ce
            else:
                auxiliary_ce = main_ce.detach().new_zeros(())
                loss = main_ce
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(clip_parameters, float(native["clip_grad_norm"]))
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite WCC Temporal-CE gradient norm")
            optimizer.step()
            size = len(rows)
            total_loss += float(loss.detach()) * size
            main_total += float(main_ce.detach()) * size
            aux_total += float(auxiliary_ce.detach()) * size
            updates += 1
        apply_cosine_lr(optimizer, epoch, 100)
        history.append(dict(
            epoch=epoch,
            effective_lambda=float(effective_lambda),
            total_loss=total_loss / n_cal,
            main_ce=main_total / n_cal,
            auxiliary_ce=aux_total / n_cal,
            updates=updates,
        ))

    torch.cuda.synchronize(device)
    training_seconds = time.monotonic() - started
    model.eval()
    head.eval()
    folded_model = fold(model, head, student, "cam", alpha=float(module["alpha"]))

    native_parameters = sum(parameter.numel() for parameter in model.parameters())
    folded_parameters = sum(parameter.numel() for parameter in folded_model.parameters())
    native_types = [type(layer) for layer in model.modules()]
    folded_types = [type(layer) for layer in folded_model.modules()]
    native_shapes = [(key, tuple(value.shape)) for key, value in model.state_dict().items()]
    folded_shapes = [(key, tuple(value.shape)) for key, value in folded_model.state_dict().items()]
    types_preserved = native_types == folded_types
    shapes_preserved = native_shapes == folded_shapes

    native_classifier = _raw_classifier_output(model, student)
    folded_classifier = _raw_classifier_output(folded_model, student)
    raw_scores = {}
    raw_handles = []
    if student == "adfcnn":
        raw_handles = [
            native_classifier.register_forward_hook(
                lambda _module, _inputs, value: raw_scores.update(native=value.detach().flatten(1))
            ),
            folded_classifier.register_forward_hook(
                lambda _module, _inputs, value: raw_scores.update(folded=value.detach().flatten(1))
            ),
        ]

    labels_test = np.asarray(split["y_test"], dtype=np.int64)
    prediction_parts = {name: [] for name in ("main", "aux", "folded")}
    max_logit_diff = 0.0
    max_output_diff = 0.0
    differing_folded = 0
    alpha = float(module["alpha"])
    with torch.no_grad():
        for chunk in x_test.split(batch_size):
            x = chunk.to(device)
            main = adapter.forward(model, x)[1]
            aux, _ = take(head, len(chunk))
            folded_output = adapter.forward(folded_model, x)[1]
            expected_output = ensemble_scores(main, aux, student, alpha)
            output_diff = float((folded_output - expected_output).abs().max())
            max_output_diff = max(max_output_diff, output_diff)
            if student == "adfcnn":
                expected_logits = (1.0 - alpha) * raw_scores["native"] + alpha * aux
                logit_diff = float((raw_scores["folded"] - expected_logits).abs().max())
            else:
                expected_logits = expected_output
                logit_diff = output_diff
            max_logit_diff = max(max_logit_diff, logit_diff)
            different = int((folded_output.argmax(-1) != expected_output.argmax(-1)).sum())
            differing_folded += different
            prediction_parts["main"].append(main.argmax(-1).cpu().numpy())
            prediction_parts["aux"].append(aux.argmax(-1).cpu().numpy())
            prediction_parts["folded"].append(folded_output.argmax(-1).cpu().numpy())

    for handle in raw_handles:
        handle.remove()
    head.close()
    hooks = sum(
        len(layer._forward_hooks) + len(layer._forward_pre_hooks) + len(layer._backward_hooks)
        for layer in folded_model.modules()
    )
    extra_parameters = folded_parameters - native_parameters
    extra_flops = 0 if types_preserved and shapes_preserved else None
    folding = dict(
        alpha=alpha,
        max_abs_logit_diff=max_logit_diff,
        max_abs_output_diff=max_output_diff,
        differing_predictions=differing_folded,
        native_parameters=native_parameters,
        folded_parameters=folded_parameters,
        extra_parameters=extra_parameters,
        extra_flops=extra_flops,
        hooks=hooks,
        native_module_types_preserved=types_preserved,
        native_state_shapes_preserved=shapes_preserved,
        definition="linear pointwise four-window readout folded into the native classifier; no temporal localization claim",
    )
    _check(0 <= max_logit_diff < 1e-4 and max_output_diff < 1e-4, "WCC Temporal-CE fold exceeded 1e-4")
    _check(differing_folded == 0, "Folded and unfused WCC Temporal-CE predictions differ")
    _check(extra_parameters == 0 and extra_flops == 0 and hooks == 0, "Fold introduced inference overhead")
    _check(native_parameters == folded_parameters and types_preserved and shapes_preserved, "Fold changed model architecture")

    predictions = {key: np.concatenate(parts).astype(np.int64, copy=False) for key, parts in prediction_parts.items()}
    reference_uids, reference_labels, ce_prediction = wcc_prediction(reference, student)
    if not np.array_equal(np.asarray(test_uids, dtype=str), reference_uids) or not np.array_equal(labels_test, reference_labels):
        raise ValueError("WCC Temporal-CE test order differs from retained Student CE")
    parity_differences = int(np.count_nonzero(predictions["main"] != ce_prediction))
    if spec["parity"] and parity_differences != 0:
        raise ValueError(f"Zero-aux parity failed: {parity_differences} main-prediction mismatches")

    metrics = {key: p.metrics(labels_test, value) for key, value in predictions.items()}
    trace = dict(
        optimizer=identity["optimizer"],
        head_init_sha256=head_init_sha256,
        effective_head_lr=head_lr,
        n_cal=n_cal,
        lr_scale=lr_scale,
        batch_size=batch_size,
        updates=updates,
        expected_updates=100 * int(np.ceil(n_cal / batch_size)),
        epoch_cosine=True,
        clip_grad_norm=float(native["clip_grad_norm"]),
        label_smoothing=float(native["label_smoothing"]),
        lambda_schedule=dict(kd_weight=module["kd_weight"], warmup_epochs=module["warmup_epochs"], ramp_epochs=module["ramp_epochs"]),
        stream_end=stream.save(),
        history=history,
        training_seconds=training_seconds,
    )
    _check(updates == trace["expected_updates"], "Native batch/update count differs from WCC-Final")
    evaluation = dict(
        job=spec,
        dataset=dataset,
        student=student,
        subject=subject,
        seed=seed,
        epochs=100,
        evaluation_scope="test",
        module=module,
        identity=identity,
        metrics=metrics,
        training=trace,
        folding=folding,
        parity=dict(
            against="retained frozen Student CE",
            differing_predictions_vs_ce=parity_differences,
            predictions_compared=len(labels_test),
            reference_evaluation_sha256=reference["evaluation_sha256"],
            reference_predictions_sha256=reference["predictions_sha256"],
        ),
        wall_seconds=time.monotonic() - started,
    )
    np.savez_compressed(
        output / "predictions.npz",
        uids=np.asarray(test_uids, dtype=str),
        y=labels_test,
        **predictions,
    )
    fixed.write_json(output / "training.json", trace)
    fixed.write_json(output / "evaluation.json", evaluation)
    p.validate_result(frozen, spec)
    fixed.write_json(output / "completion.json", dict(
        evaluation_sha256=p.sha(output / "evaluation.json"),
        predictions_sha256=p.sha(output / "predictions.npz"),
        job=spec,
    ))
    print(
        f"[DONE] {dataset}/{student}/s{subject}/seed{seed} "
        f"main={metrics['main']['accuracy']:.2f} aux={metrics['aux']['accuracy']:.2f} "
        f"folded={metrics['folded']['accuracy']:.2f} parity_diff={parity_differences}",
        flush=True,
    )
    torch.cuda.empty_cache()
    return evaluation


def wcc_prediction(reference, student):
    return p.wcc.prediction(reference["path"], student)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(p.DATASETS), required=True)
    parser.add_argument("--student", choices=p.STUDENTS, required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    spec = p.job(args.dataset, args.student, args.subject, args.seed, args.parity)
    output = require_external_output(p.folder(spec))
    if args.folder != output:
        raise ValueError("Reservation folder differs from actual Temporal-CE output")
    output.mkdir(parents=True, exist_ok=True)
    try:
        with (output / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_job(spec, args.gpu)
    except BaseException:
        fixed.write_json(output / "failure.json", dict(
            pid=os.getpid(), error=traceback.format_exc(), updated_unix=time.time(),
        ))
        raise


if __name__ == "__main__":
    main()
