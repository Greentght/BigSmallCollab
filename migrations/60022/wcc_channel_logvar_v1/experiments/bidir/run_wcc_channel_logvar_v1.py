"""WCC-Final window-weight controls, sharing exact teacher trajectories."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,hashlib,json,math,random,time,uuid
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import config
from collab.all45_nocam_vs_kd import classifier,ensemble_scores,take
from collab.direct_fc_kd import effective_kd_weight,gradient_probe,student_objective
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import fixed_fewshot as f,wcc_final_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_wcc_final import receiver,fold,apply_cosine_lr,_run_teacher_trajectory,_setup_device
from experiments.bidir.wcc_final_preprocessing import prepare_input,numeric_backend
from experiments.storage import RESULTS_ROOT,require_external_output
ROOT=require_external_output(RESULTS_ROOT/"bidir/wcc_channel_logvar_v1")
CSP=Path("/data1/llx/BigSmallcollab/cache/wcc_channel_logvar_v1/features")
REF=RESULTS_ROOT/"bidir/wcc_final_window_shuffle_all45_v1/reference_index.json"
ARMS=("S",)
STRENGTH={"S":2}
TEACHER_AUDIT=None
def folder(spec,arm):
    return ROOT/"runs"/spec["pair"]/spec["dataset"]/("s%d_seed%d"%(spec["subject"],spec["seed"]))/arm
def valid(spec,arm):
    d=folder(spec,arm);m=d/"completion.json"
    if not m.exists():return False
    v=p.read(m)
    expected={k:f.sha(d/k) for k in ("evaluation.json","predictions.npz","resolved_identity.json","training.json")}
    if v["files"]!=expected or v["job"]!=spec or v["arm"]!=arm or v["runner_sha256"] != f.sha(__file__):
        raise ValueError("Completion identity mismatch "+str(d))
    return True
GUARD=4e-6
stats={}
def reset_stats():
    stats.clear()
    stats.update(batches=0,hits=0,max_total_error=0.,max_correct_error=0.,max_incorrect_error=0.,
                 max_float64_mass_error=0.,max_float32_reference_error=0.,first_hits=[])
reset_stats()
def weighted_loss(crit,tm,sm,y,prob,arm,win_perm,trial_perm,compute_diagnostics=False):
    s4=F.adaptive_avg_pool1d(sm,crit.target_steps)
    t4=F.adaptive_avg_pool1d(tm.detach(),crit.target_steps)
    p1=F.softmax(t4,1)
    ent=-(p1*p1.clamp_min(1e-12).log()).sum(1)
    g=(1-ent/math.log(s4.shape[1])).clamp(0,1)
    a=(t4.argmax(1)==y[:,None]).to(g.dtype)
    chance=1/s4.shape[1]
    r=((prob-chance).clamp_min(0)/(1-chance)).clamp(0,1)
    if arm=="R": r=r.gather(1,win_perm)
    alpha=STRENGTH[arm]
    c=g*(1+a)
    csum=c.sum(1,keepdim=True)
    gs=g.sum(1,keepdim=True)
    c=torch.where(csum>0,c/csum.clamp_min(1e-30)*gs,torch.zeros_like(c))
    if arm=="N":
        h=g*(1+alpha*a*r)
        hs=h.sum(1,keepdim=True)
        new=torch.where(hs>0,h/hs.clamp_min(1e-30)*gs,torch.zeros_like(h))
    elif arm in ("S",):
        h=g*(1+alpha*r)*a
        hs=h.sum(1,keepdim=True)
        cm=(c*a).sum(1,keepdim=True)
        correct=torch.where(hs>0,h/hs.clamp_min(1e-30)*cm,torch.zeros_like(h))
        new=correct+c*(1-a)
    else: raise ValueError(arm)
    total_err=(new.sum(1,keepdim=True)-gs).abs().max()
    correct_err=((new*a).sum(1)-(c*a).sum(1)).abs().max()
    incorrect_err=((new*(1-a)).sum(1)-(c*(1-a)).sum(1)).abs().max()
    if not torch.isfinite(new).all() or (new<0).any():
        raise ValueError("Nonfinite or negative weight")
    te,ce,ie=map(float,(total_err,correct_err,incorrect_err))
    stats["batches"]+=1
    stats["max_total_error"]=max(stats["max_total_error"],te)
    stats["max_correct_error"]=max(stats["max_correct_error"],ce)
    stats["max_incorrect_error"]=max(stats["max_incorrect_error"],ie)
    if te>1e-6 or (arm!="N" and max(ce,ie)>1e-6):
        # Independent float64 reference from the same detached g, a and r.
        gd,ad,rd=g.double(),a.double(),r.double()
        gd_sum=gd.sum(1,keepdim=True)
        cd=gd*(1+ad)
        cd=torch.where(cd.sum(1,keepdim=True)>0,cd/cd.sum(1,keepdim=True).clamp_min(1e-30)*gd_sum,torch.zeros_like(cd))
        if arm=="N":
            hd=gd*(1+alpha*ad*rd)
            nd=torch.where(hd.sum(1,keepdim=True)>0,hd/hd.sum(1,keepdim=True).clamp_min(1e-30)*gd_sum,torch.zeros_like(hd))
        else:
            hd=gd*(1+alpha*rd)*ad
            nd=torch.where(hd.sum(1,keepdim=True)>0,hd/hd.sum(1,keepdim=True).clamp_min(1e-30)*(cd*ad).sum(1,keepdim=True),torch.zeros_like(hd))+cd*(1-ad)
        ref_mass=float((nd.sum(1,keepdim=True)-gd_sum).abs().max())
        if arm!="N":
            ref_mass=max(ref_mass,float(((nd*ad).sum(1)-(cd*ad).sum(1)).abs().max()),float(((nd*(1-ad)).sum(1)-(cd*(1-ad)).sum(1)).abs().max()))
        ref_diff=float((new.double()-nd).abs().max())
        if not torch.isfinite(nd).all() or (nd<0).any() or ref_mass>1e-12 or ref_diff>GUARD or te>GUARD or (arm!="N" and max(ce,ie)>GUARD):
            raise ValueError(f"Weight precision check failed: {te=} {ce=} {ie=} {ref_mass=} {ref_diff=}")
        stats["hits"]+=1
        stats["max_float64_mass_error"]=max(stats["max_float64_mass_error"],ref_mass)
        stats["max_float32_reference_error"]=max(stats["max_float32_reference_error"],ref_diff)
        if len(stats["first_hits"])<5: stats["first_hits"].append(dict(total=te,correct=ce,incorrect=ie,float64_mass=ref_mass,reference_diff=ref_diff))
    temp=crit.temperature
    bins=F.kl_div(F.log_softmax(s4/temp,1),F.softmax(t4/temp,1),reduction="none").sum(1)*temp**2
    loss=(new*bins).sum()/(g.sum()+1e-8)
    if not compute_diagnostics:return loss,{}
    return loss,dict(original_weight_sum=float(g.sum()),new_weight_sum=float(new.sum()),
        total_mass_max_abs_error=te,correct_mass_max_abs_error=ce,incorrect_mass_max_abs_error=ie,
        changed_fraction=float(((new-c).abs().sum(1)>1e-7).float().mean()),
        zero_total_trials=int((gs==0).sum()),source_g_hash=f.array_sha(g.detach().cpu().numpy()))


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
    arm, csp, win_perm, trial_perm, csp_identity, target_hashes,
) -> dict:
    out = folder(spec,arm)
    out.mkdir(parents=True, exist_ok=True)
    if valid(spec,arm):
        return p.read(out / "evaluation.json")

    reset_stats()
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

    if arm == 'E': csp=csp.gather(1,win_perm)
    elif arm == 'F': csp=csp[trial_perm]
    s_adapter, s_model, s_stream, s_trace = build_ce_replay(
        student_name, dataset, split, classes, seed, device, ref_student, protocol
    )
    evidence=reference_evidence(frozen,spec,s_trace,t_trace)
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
        experiment_arm=arm, strength_alpha=STRENGTH[arm], strength_recipe="C_mass_fixed_correct_redistribution", csp_identity=csp_identity, reference=evidence, teacher_target_sha256=target_hashes, teacher_replay_audit=TEACHER_AUDIT,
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
    old_d=Path(RESULTS_ROOT)/"bidir/wcc_csp_strength_v1/runs"/spec["pair"]/spec["dataset"]/("s%d_seed%d"%(spec["subject"],spec["seed"]))/"P"/"resolved_identity.json"
    old=p.read(old_d)
    for key in ("initial","parameters","preprocessing","protocol","epochs","train_uid_sha256","test_uid_sha256","source_manifest_sha256","teacher_target_sha256"):
        if identity.get(key)!=old.get(key):raise ValueError("P identity/teacher mismatch: "+key)
    if old["csp_identity"]["raw_sha256"]!=csp_identity["raw_sha256"]:raise ValueError("P raw source mismatch")
    identity.update(feature_kind="physical_channel_logvar",matched_P_identity_path=str(old_d),
        matched_P_identity_sha256=f.sha(old_d),weight_recipe="P",precision_guard=GUARD)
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
            if arm == 'B':
                kd, diag = crit(ep_maps[rows], s_maps, compute_diagnostics=sample)
            else:
                kd, diag = weighted_loss(crit,ep_maps[rows],s_maps,y_b,csp[rows],arm,win_perm[rows],trial_perm,compute_diagnostics=sample)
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
    weight_audit=dict(passed=True,checked_all_batches=True,diagnostic_batches=len(diagnostics),
        max_total_mass_error=max(d["total_mass_max_abs_error"] for d in diagnostics),
        max_correct_mass_error=max(d["correct_mass_max_abs_error"] for d in diagnostics),
        max_incorrect_mass_error=max(d["incorrect_mass_max_abs_error"] for d in diagnostics),
        strength_alpha=STRENGTH[arm],correct_mass_fixed=arm!="N")
    weight_audit.update(max_total_mass_error=stats["max_total_error"],max_correct_mass_error=stats["max_correct_error"],max_incorrect_mass_error=stats["max_incorrect_error"])
    f.write_json(out / "training.json", dict(history=history,weight_audit=weight_audit,diagnostics=diagnostics,guard_precision_audit=dict(stats,guard=GUARD)))
    if arm == "B":
        original=Path(evidence["origin_path"]).with_name("predictions.npz")
        comparison={}
        with np.load(original,allow_pickle=False) as old:
            for key,arr in dict(uids=np.asarray(test_uids,dtype=str),y=split["y_test"],**predictions).items():
                if old[key].shape!=arr.shape:raise ValueError("Historical prediction shape mismatch "+key)
                count=int(np.count_nonzero(old[key]!=arr))
                comparison[key]=count
                if key in ("uids","y") and count:raise ValueError("Historical input mismatch "+key)
                if key==teacher_name:
                    if TEACHER_AUDIT is None or count!=TEACHER_AUDIT["disagreement_n"]:
                        raise ValueError("Teacher replay audit mismatch")
                    audit=p.read(TEACHER_AUDIT["path"])
                    if f.sha(TEACHER_AUDIT["path"])!=TEACHER_AUDIT["sha256"] or f.array_sha(arr)!=audit["current_prediction_sha256"] or f.array_sha(old[key])!=audit["historical_prediction_sha256"]:
                        raise ValueError("Teacher replay prediction identity mismatch")
        f.write_json(out/"baseline_comparison.json",dict(origin=str(original),origin_sha256=f.sha(original),
            differing_predictions=comparison,interpretation="Historical and same-source B retained separately"))
    f.write_json(out/"completion.json",dict(job=spec,arm=arm,runner_sha256=f.sha(__file__),
        files={k:f.sha(out/k) for k in ("evaluation.json","predictions.npz","resolved_identity.json","training.json")}))
    return result



def reference_evidence(frozen,spec,s_trace,t_trace):
    idx=p.read(REF)
    rec=idx[f'{spec["pair"]}/{spec["dataset"]}/s{spec["subject"]}_seed{spec["seed"]}']
    original=Path(rec["origin_path"])
    if f.sha(original)!=rec["evaluation_sha256"]:raise ValueError("Historical evaluation hash")
    doc=p.read(original)
    rates=p.learning_rates(frozen,spec)
    for k in ("effective_head_lr","effective_probe_lr"):
        if abs(rec["actual_"+k]-rates[k])>1e-12:raise ValueError("Historical LR "+k)
    for n,tr in zip(spec["pair"].split("_"),(t_trace,s_trace)):
        old=doc["identity"]["initial"][n]
        p.validate_initial_trace(old,n,frozen["references"][p.ref_key(spec["pair"],spec["dataset"],spec["subject"],spec["seed"])]["ce"][n])
        if old.get("initial_model_sha256")!=tr.get("initial_model_sha256"):raise ValueError("Initial mismatch "+n)
    return rec

def selftest():
    torch.manual_seed(777)
    tm=torch.randn(8,3,4); sm=torch.randn(8,3,9,requires_grad=True)
    y=torch.arange(8)%3; prob=torch.rand(8,4)
    crit=WindowClassCAMKDLoss(temperature=4.,target_steps=4,use_entropy_gate=True)
    for arm in ARMS:
        wp=torch.tensor([[1,2,3,0]]*len(y))
        loss,diag=weighted_loss(crit,tm,sm,y,prob,arm,wp,None,compute_diagnostics=True)
        assert torch.isfinite(loss) and abs(diag["original_weight_sum"]-diag["new_weight_sum"])<1e-5
        if arm!="N": assert diag["correct_mass_max_abs_error"]<1e-6 and diag["incorrect_mass_max_abs_error"]<1e-6
        assert torch.isfinite(torch.autograd.grad(loss,sm,retain_graph=True)[0]).all()
    print("WEIGHT_SELFTEST_PASS",flush=True)

def run_group(teacher,dataset,subject,seed,gpu,pilot=False):
    frozen=p.read(p.ROOT/"frozen.json")
    specs=[p.job(teacher+"_"+s,dataset,subject=subject,seed=seed) for s in p.STUDENTS]
    arms=ARMS
    if all(valid(sp,arm) for sp in specs for arm in arms):return
    device=_setup_device(gpu)
    if torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1 or os.getpriority(os.PRIO_PROCESS,0)<10:
        raise ValueError("Thread/nice policy")
    if torch.__version__!="2.1.0+cu118":raise ValueError("Torch version")
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    protocol=frozen["protocol"];random.seed(seed);np.random.seed(seed)
    source,split,cal_uids,test_uids=f.data_for(dataset,subject,seed,protocol)
    classes=int(config.load_dataset_config(dataset)["num_classes"])
    path=CSP/dataset/f"s{subject}_z{seed}.npz"
    meta=p.read(path.with_suffix(".json"))
    if meta["sha256"]!=f.sha(path):raise ValueError("CSP NPZ hash mismatch")
    with np.load(path,allow_pickle=False) as z:
        uid=z["uid"]; y=z["y"]; prob=z["p_true"]; folds=z["fold"]
        wp=z["window_perm"]; tp=z["trial_perm"]
    n=len(cal_uids)
    if not np.array_equal(uid,np.asarray(cal_uids,dtype=str)) or not np.array_equal(y,split["y_cal"]):
        raise ValueError("CSP UID or label mismatch")
    if prob.shape!=(n,4) or wp.shape!=(n,4) or tp.shape!=(n,) or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):
        raise ValueError("CSP shape or probability")
    if not np.all(np.sort(wp,axis=1)==np.arange(4)) or not np.array_equal(np.sort(tp),np.arange(n)) or not np.array_equal(y[tp],y) or not np.array_equal(folds[tp],folds):
        raise ValueError("Invalid CSP permutations")
    csp=torch.as_tensor(prob,device=device,dtype=torch.float32)
    wp=torch.as_tensor(wp,device=device,dtype=torch.long);tp=torch.as_tensor(tp,device=device,dtype=torch.long)
    if np.any(wp.cpu().numpy()==np.arange(4)) or np.any(tp.cpu().numpy()==np.arange(n)):raise ValueError("CSP permutation fixed point")
    csp_identity=dict(path=str(path),sha256=f.sha(path),metadata_sha256=f.sha(path.with_suffix(".json")),raw_sha256=meta["raw_sha256"])
    generator=torch.Generator().manual_seed(seed+int(protocol["shuffle_seed_offset"]))
    orders=[torch.randperm(n,generator=generator) for _ in range(100)]
    ref=frozen["references"][p.ref_key(teacher+"_"+p.STUDENTS[0],dataset,subject,seed)]["ce"][teacher]
    module=p.expected_module(frozen,specs[0])
    print("TEACHER_REPLAY",teacher,dataset,subject,seed,flush=True)
    t0=time.monotonic()
    maps,t_pred,t_trace,t_prep=_run_teacher_trajectory(teacher,dataset,split,classes,seed,device,ref,protocol,module,orders)
    share=(time.monotonic()-t0)/(len(specs)*len(arms))
    global TEACHER_AUDIT
    historical=p.prediction(ref["path"],teacher)[2]
    if t_pred.shape!=historical.shape:raise ValueError("Teacher prediction shape mismatch")
    audit=dict(teacher=teacher,dataset=dataset,subject=subject,seed=seed,
        train_uid_sha256=f.uid_hash(cal_uids),test_uid_sha256=f.uid_hash(test_uids),
        source_manifest_sha256=source.source_manifest_sha256,reference_path=ref["path"],
        historical_prediction_sha256=f.array_sha(historical),current_prediction_sha256=f.array_sha(t_pred),
        n_test=len(t_pred),disagreement_n=int(np.count_nonzero(t_pred!=historical)),
        initial=t_trace,preprocessing=t_prep,runner_sha256=f.sha(__file__))
    ap=ROOT/"teacher_replay_v1"/dataset/teacher/("s%d_seed%d_%s.json"%(subject,seed,uuid.uuid4().hex))
    if ap.exists():raise ValueError("Teacher audit already exists; preserve prior trajectory")
    f.write_json(ap,audit)
    TEACHER_AUDIT=dict(path=str(ap),sha256=f.sha(ap),disagreement_n=audit["disagreement_n"])
    print("TEACHER_AUDIT",TEACHER_AUDIT,flush=True)
    if len(maps)!=100 or any(x.shape!=(n,classes,4) or not torch.isfinite(x).all() for x in maps):
        raise ValueError("Teacher target shape/finite mismatch")
    hashes=[f.array_sha(x.detach().cpu().numpy()) for x in maps]
    for sp in specs:
        for arm in arms:
            if valid(sp,arm):
                old=p.read(folder(sp,arm)/"resolved_identity.json")
                if old["teacher_target_sha256"]!=hashes:
                    raise ValueError("Partial group teacher trajectory differs; preserve records for review")

    for arm in arms:
        for sp in specs:
            if valid(sp,arm):continue
            out=folder(sp,arm);out.mkdir(parents=True,exist_ok=True)
            with (out/"run.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                _run_student_for_spec(frozen,sp,device,source.source_manifest_sha256,split,cal_uids,test_uids,classes,
                    orders,maps,t_pred,t_trace,t_prep,share,arm,csp,wp,tp,csp_identity,hashes)
            if not valid(sp,arm):raise ValueError("Output validation failed")
            print("PASS_JOB",sp,arm,flush=True)
    print("PASS_GROUP",teacher,dataset,subject,seed,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--selftest",action="store_true")
    ap.add_argument("--teacher");ap.add_argument("--dataset");ap.add_argument("--subject",type=int)
    ap.add_argument("--seed",type=int);ap.add_argument("--gpu",type=int)
    ap.add_argument("--folder",type=Path,default=ROOT);ap.add_argument("--pilot",action="store_true")
    a=ap.parse_args()
    if a.selftest:selftest()
    else:run_group(a.teacher,a.dataset,a.subject,a.seed,a.gpu,a.pilot)
