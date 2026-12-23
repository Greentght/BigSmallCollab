"""WCC-Final window-derangement control, isolated output and fixed endpoints."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import classifier,ensemble_scores,take
from collab.direct_fc_kd import effective_kd_weight,gradient_probe,student_objective
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import fixed_fewshot as f,wcc_final_protocol as p
import itertools,hashlib
def window_derangements(uids,seed):
    possible=[p for p in itertools.permutations(range(4)) if all(p[i]!=i for i in range(4))]
    value=np.empty((len(uids),4),dtype=np.int64)
    for i,uid in enumerate(uids):
        h=hashlib.sha256((str(seed)+"\0"+uid+"\0C_shuffled").encode()).digest()
        value[i]=possible[int.from_bytes(h[:8],"big")%len(possible)]
    if not np.all(value!=np.arange(4)):raise ValueError("Fixed window in permutation")
    return value
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_wcc_final import receiver,fold,apply_cosine_lr,_run_teacher_trajectory
from experiments.bidir.wcc_final_preprocessing import prepare_input,numeric_backend
from experiments.storage import RESULTS_ROOT,require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_final_window_shuffle_all45_v1")
def folder(spec):
    return ROOT/"runs"/spec["pair"]/spec["dataset"]/"wcc_final_window_shuffle"/f's{spec["subject"]}_seed{spec["seed"]}'
def valid(frozen,spec):
    out=folder(spec);mk=out/"completion.json"
    if not mk.exists():return False
    marker=p.read(mk)
    expected=dict(evaluation_sha256=f.sha(out/"evaluation.json"),predictions_sha256=f.sha(out/"predictions.npz"),
                  identity_sha256=f.sha(out/"resolved_identity.json"),permutation_sha256=f.sha(out/"shuffle_permutation.json"),
                  training_sha256=f.sha(out/"training.json"),job=spec)
    if marker!=expected:raise ValueError("Shuffle completion hash mismatch "+str(out))
    d=p.read(out/"evaluation.json");i=d["identity"];perm=p.read(out/"shuffle_permutation.json")
    if (d["job"]!=spec or d["module"]!=p.expected_module(frozen,spec) or d["epochs"]!=100 or d["evaluation_scope"]!="test"
        or i["original_frozen_sha256"]!=p.frozen_hash(frozen) or i["experiment_arm"]!="wcc_final_window_shuffle"
        or i["shuffle_permutation_sha256"]!=f.array_sha(np.asarray(perm["permutation"],dtype=np.int64))
        or not np.array_equal(np.asarray(perm["permutation"]),window_derangements(perm["train_uids"],spec["seed"]))
        or len(i["teacher_target_sha256"])!=100):raise ValueError("Shuffle identity mismatch")
    r=d["reparameterization"]
    if r["differing_predictions"] or r["extra_parameters"] or r["extra_inference_flops"] or r["max_abs_logit_diff"]>=1e-4:
        raise ValueError("Folding mismatch")
    student=spec["pair"].split("_")[1]
    with np.load(out/"predictions.npz",allow_pickle=False) as z:
        for name,suffix in (("main",""),("aux","_aux"),("folded","_folded")):
            m=p.metrics(z["y"],z[student+suffix]);target=d["models"][student]
            if name!="main":target=target[name]
            if m!={k:target[k] for k in m}:raise ValueError("Prediction metric mismatch")
        if not np.array_equal(z[student+"_folded"],z[student+"_avg_head"]):raise ValueError("Fold prediction mismatch")
    return True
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
    target_hashes: list[str],
    order_sha: str,
) -> dict:
    out = require_external_output(folder(spec))
    out.mkdir(parents=True, exist_ok=True)
    if valid(frozen, spec):
        return p.read(out / "evaluation.json")

    started = time.monotonic()
    module = p.expected_module(frozen, spec)
    if float(module["aux_ce_weight"]) != 0.0:
        raise ValueError("aux_ce_weight (cam_weight) must be strictly 0.0")

    protocol = frozen["protocol"]
    pair, dataset, subject, seed = (spec[k] for k in ("pair", "dataset", "subject", "seed"))
    teacher_name, student_name = pair.split("_")
    permutation = window_derangements(cal_uids, seed)
    permutation_sha = f.array_sha(permutation)
    f.write_json(out / "shuffle_permutation.json", dict(
        algorithm="WCC five-arm C: SHA256(seed + NUL + UID + NUL + C_shuffled), first 8 bytes big endian modulo 9 lexicographic derangements",
        seed=seed, train_uids=cal_uids, permutation=permutation.tolist(), permutation_sha256=permutation_sha))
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
    p.validate_initial_trace(s_trace, student_name, ref_student)
    p.validate_initial_trace(t_trace, teacher_name, ref_teacher)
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
        experiment_arm="wcc_final_window_shuffle",
        original_frozen_sha256=p.frozen_hash(frozen),
        original_runner_sha256=f.sha(f.ROOT / "experiments/bidir/run_wcc_final.py"),
        shuffle_permutation_sha256=permutation_sha,
        shuffle_definition="fixed per training UID and seed; gather four teacher logits by derangement, before probability and entropy gate",
        teacher_target_sha256=target_hashes,
        training_order_sha256=order_sha,
        original_comparison=reference_evidence(frozen, spec, s_trace, t_trace),
        target_timing="teacher native training forward before CE/probe updates; same-epoch calibration rows, window derangement",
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
            target = ep_maps[rows]
            perm = torch.as_tensor(permutation[rows.cpu().numpy()], dtype=torch.long, device=device)
            target = torch.gather(target, 2, perm[:, None, :].expand(-1, target.shape[1], -1))
            kd, diag = crit(target, s_maps, compute_diagnostics=sample)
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
    f.write_json(
        out / "completion.json",
        dict(
            evaluation_sha256=f.sha(out / "evaluation.json"),
            predictions_sha256=f.sha(out / "predictions.npz"),
            identity_sha256=f.sha(out / "resolved_identity.json"),
            permutation_sha256=f.sha(out / "shuffle_permutation.json"),
            training_sha256=f.sha(out / "training.json"),
            job=spec,
        ),
    )
    return result


def reference_evidence(frozen,spec,s_trace,t_trace):
    index=p.read(ROOT/"reference_index.json")
    rec=index[f'{spec["pair"]}/{spec["dataset"]}/s{spec["subject"]}_seed{spec["seed"]}']
    original=Path(rec["origin_path"])
    if f.sha(original)!=rec["evaluation_sha256"]:raise ValueError("Original evaluation hash")
    doc=p.read(original)
    rates=p.learning_rates(frozen,spec)
    if (abs(rec["actual_effective_head_lr"]-rates["effective_head_lr"])>1e-12 or
        abs(rec["actual_effective_probe_lr"]-rates["effective_probe_lr"])>1e-12):
        raise ValueError("Actual historical LR mismatch")
    for n,tr in zip(spec["pair"].split("_"),(t_trace,s_trace)):
        old_trace=doc["identity"]["initial"][n]
        p.validate_initial_trace(old_trace,n,frozen["references"][p.ref_key(spec["pair"],spec["dataset"],spec["subject"],spec["seed"])]["ce"][n])
        if old_trace.get("initial_model_sha256")!=tr.get("initial_model_sha256"):
            raise ValueError("Original initialization differs "+n)
    return dict(origin_path=str(original),evaluation_sha256=rec["evaluation_sha256"],origin_version=rec["origin_version"],
                actual_effective_head_lr=rec["actual_effective_head_lr"],actual_effective_probe_lr=rec["actual_effective_probe_lr"],
                actual_module=rec["actual_module"],original_source_manifest_sha256=doc["identity"]["source_manifest_sha256"])
def selftest():
    ids=["sample_"+str(i) for i in range(50)]
    for seed in (666,667,668):
        perms=window_derangements(ids,seed)
        assert np.all(perms!=np.arange(4)) and np.all(np.sort(perms,axis=1)==np.arange(4))
        assert np.array_equal(perms,window_derangements(ids,seed))
        z=torch.arange(50*3*4,dtype=torch.float64).reshape(50,3,4)
        ix=torch.as_tensor(perms)[:,None,:].expand_as(z)
        q=torch.softmax(z/4,dim=1)
        p1=torch.softmax(z,dim=1)
        entropy=-(p1*p1.clamp_min(1e-12).log()).sum(1)
        shuffled=z.gather(2,ix);q2=torch.softmax(shuffled/4,dim=1)
        p2=torch.softmax(shuffled,dim=1);e2=-(p2*p2.clamp_min(1e-12).log()).sum(1)
        assert torch.allclose(q2,q.gather(2,ix)) and torch.allclose(e2,entropy.gather(1,torch.as_tensor(perms)))
    print("SYNTHETIC_PERMUTATION_GATE_PASS",flush=True)
def run_group(teacher,dataset,subject,seed,gpu):
    frozen=p.read(p.ROOT/"frozen.json")
    if f.sha(p.ROOT/"frozen.json")!=p.read(ROOT/"manifest.json")["original_frozen_file_sha256"]:
        raise ValueError("Frozen source changed")
    specs=[p.job(teacher+"_"+s,dataset,subject=subject,seed=seed) for s in p.STUDENTS]
    if all(valid(frozen,sp) for sp in specs):
        print("GROUP_ALREADY_COMPLETE",teacher,dataset,subject,seed,flush=True);return
    device=torch.device(f"cuda:{gpu}");torch.cuda.set_device(device)
    if torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1 or os.getpriority(os.PRIO_PROCESS,0)<10:
        raise ValueError("Thread/nice policy")
    if torch.__version__!="2.1.0+cu118":raise ValueError("Torch version")
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    protocol=frozen["protocol"];random.seed(seed);np.random.seed(seed)
    source,split,cal_uids,test_uids=f.data_for(dataset,subject,seed,protocol)
    import config
    classes=int(config.load_dataset_config(dataset)["num_classes"])
    generator=torch.Generator().manual_seed(seed+int(protocol["shuffle_seed_offset"]))
    orders=[torch.randperm(len(split["y_cal"]),generator=generator) for _ in range(100)]
    ref=frozen["references"][p.ref_key(teacher+"_"+p.STUDENTS[0],dataset,subject,seed)]["ce"][teacher]
    module=p.expected_module(frozen,specs[0])
    print("TEACHER_REPLAY",teacher,dataset,subject,seed,flush=True)
    maps,t_pred,t_trace,t_prep=_run_teacher_trajectory(teacher,dataset,split,classes,seed,device,ref,protocol,module,orders)
    baseline=p.prediction(ref["path"],teacher)[2]
    if not np.array_equal(t_pred,baseline):raise ValueError("Teacher native CE replay predictions differ")
    if len(maps)!=100 or any(x.shape!=(len(cal_uids),classes,4) or not torch.isfinite(x).all() for x in maps):
        raise ValueError("Teacher target shape/finite mismatch")
    target_hashes=[f.array_sha(x) for x in torch.stack(maps).detach().cpu().numpy()]
    order_sha=f.array_sha(torch.stack(orders).numpy())
    for spec in specs:
        out=folder(spec);out.mkdir(parents=True,exist_ok=True)
        with (out/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            _run_student_for_spec(frozen,spec,device,source.source_manifest_sha256,split,cal_uids,test_uids,
                classes,orders,maps,t_pred,t_trace,t_prep,0.0,target_hashes,order_sha)
            if not valid(frozen,spec):raise ValueError("Output validation failed")
            print("PASS_JOB",spec,flush=True)
    print("PASS_GROUP",teacher,dataset,subject,seed,flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--teacher",required=True);ap.add_argument("--dataset",required=True)
    ap.add_argument("--subject",type=int,required=True);ap.add_argument("--seed",type=int,required=True);ap.add_argument("--gpu",type=int,required=True)
    a=ap.parse_args();run_group(a.teacher,a.dataset,a.subject,a.seed,a.gpu)
