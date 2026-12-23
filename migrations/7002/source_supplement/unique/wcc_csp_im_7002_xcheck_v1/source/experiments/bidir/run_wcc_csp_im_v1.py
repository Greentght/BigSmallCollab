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
from collab.all45_nocam_vs_kd import classifier
from collab.direct_fc_kd import effective_kd_weight,gradient_probe,student_objective
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import fixed_fewshot as f,wcc_final_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_wcc_final import apply_cosine_lr,_setup_device
from experiments.bidir.wcc_final_preprocessing import prepare_input,numeric_backend
from experiments.storage import RESULTS_ROOT,require_external_output
ROOT=require_external_output(Path(os.environ.get("WCC_CSP_IM_ROOT", str(RESULTS_ROOT/"bidir/wcc_csp_im_v1"))))
CSP=require_external_output(RESULTS_ROOT/"bidir/wcc_csp_windows_v1")/"csp"
REF=RESULTS_ROOT/"bidir/wcc_final_window_shuffle_all45_v1/reference_index.json"
ARMS=("I","J","K","L","M")
TEACHER_AUDIT=None
def folder(spec,arm):
    return ROOT/"runs"/spec["pair"]/spec["dataset"]/("s%d_seed%d"%(spec["subject"],spec["seed"]))/arm
def valid(spec,arm):
    d=folder(spec,arm);m=d/"completion.json"
    if not m.exists():return False
    v=p.read(m)
    expected={k:f.sha(d/k) for k in ("evaluation.json","predictions.npz","resolved_identity.json","training.json")}
    if v["files"]!=expected or v["job"]!=spec or v["arm"]!=arm or v["runner_sha256"]!=f.sha(__file__):
        raise ValueError("Completion identity mismatch "+str(d))
    return True

def _run_teacher_targets(teacher_name, dataset, split, classes, seed, device, ref_teacher, protocol, module, orders):
    """Replay frozen-CE teacher and train-only four-window probe, retaining aligned pre-update logits."""
    t_adapter, t_model, t_stream, t_trace = build_ce_replay(teacher_name, dataset, split, classes, seed, device, ref_teacher, protocol)
    t_x_cal, t_x_test, t_prep = prepare_input(teacher_name, dataset, split, t_adapter)
    if teacher_name == "mirepnet":
        original_ea = p.read(ref_teacher["path"])["identity"]["mirepnet_ea_sha256"]
        if t_prep["ea_sha256"] != original_ea:
            raise ValueError("Retained MIRepNet calibration EA differs from original CE")
    t_native = ref_teacher["parameters"]
    t_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t_native["optimizer_type"]]
    t_lr = float(t_native["lr"])
    t_opt = t_cls(t_model.parameters(), lr=t_lr, weight_decay=float(t_native["weight_decay"]),
                  eps=float(t_native["optimizer_eps"]), betas=tuple(t_native["optimizer_betas"]))
    for group in t_opt.param_groups:
        group["base_lr"] = t_lr
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    probe = UnifiedPack4TeacherProbe(t_model, teacher_name, classes, int(split["x_cal_raw"].shape[1]),
        seed + int(module["probe_head_seed_offset"]) + int(protocol["model_seed_offsets"][teacher_name]),
        target_steps=int(module["target_steps"])).to(device)
    n_cal = len(split["y_cal"])
    lr_scale = max(1.0, float(module["low_shot_lr_ref_trials"]) / float(n_cal))
    probe_lr = float(module["probe_lr"]) * lr_scale
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=probe_lr, weight_decay=float(module["probe_wd"]))
    for group in probe_opt.param_groups:
        group["base_lr"] = probe_lr
    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Teacher probe initialization changed native RNG")
    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    t_batch = int(t_native["batch_size"])
    target_steps = int(module["target_steps"])
    native_series, window_series = [], []
    for ep in range(100):
        t_model.train()
        ep_native = torch.empty(len(labels), classes, device=device)
        ep_windows = torch.empty(len(labels), classes, target_steps, device=device)
        for rows in orders[ep].split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]
            probe_logits, maps = probe.take(len(rows))
            ep_native[rows] = z_t.detach()
            ep_windows[rows] = F.adaptive_avg_pool1d(maps.detach(), target_steps)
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
        native_series.append(ep_native.detach())
        window_series.append(ep_windows.detach())
    t_model.eval()
    t_parts = []
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            t_parts.append(t_adapter.forward(t_model, chunk.to(device))[1].argmax(-1).cpu())
    t_pred = torch.cat(t_parts).numpy()
    probe.close()
    del t_model, t_opt, probe, probe_opt
    return native_series, window_series, t_pred, t_trace, t_prep

def _entropy_g(t4):
    p1 = F.softmax(t4.detach(), dim=1)
    ent = -(p1 * p1.clamp_min(1e-12).log()).sum(1)
    return (1.0 - ent / math.log(t4.shape[1])).clamp(0.0, 1.0)

def _g_series_hash(window_series):
    values = [_entropy_g(F.adaptive_avg_pool1d(tm.detach(), 4)).cpu().numpy().astype(np.float32, copy=False)
              for tm in window_series]
    return f.array_sha(np.stack(values, axis=0))

def single_head_kd(native_teacher, window_teacher, student_logits, labels, csp_prob, arm, temperature):
    """Collapse teacher windows after temperature softmax and compute one-head trial-weighted KL."""
    temp = float(temperature)
    student_logp = F.log_softmax(student_logits / temp, dim=-1)
    weights = None
    old_g = None
    if arm == "I":
        target = F.softmax(native_teacher.detach() / temp, dim=-1)
        trial_weight = torch.ones(len(labels), device=student_logits.device, dtype=student_logits.dtype)
    else:
        t4 = F.adaptive_avg_pool1d(window_teacher.detach(), 4)
        window_prob = F.softmax(t4 / temp, dim=1)
        old_g = _entropy_g(t4)
        chance = 1.0 / float(t4.shape[1])
        r = ((csp_prob - chance).clamp_min(0.0) / (1.0 - chance)).clamp(0.0, 1.0)
        correct = (t4.argmax(1) == labels[:, None]).to(old_g.dtype)
        if arm == "J":
            weights = torch.full_like(old_g, 0.25)
            trial_weight = torch.ones(len(labels), device=student_logits.device, dtype=student_logits.dtype)
        elif arm == "K":
            weights = old_g
            trial_weight = old_g.sum(1)
        elif arm == "L":
            raw = old_g * (1.0 + correct)
            old_sum = old_g.sum(1, keepdim=True)
            raw_sum = raw.sum(1, keepdim=True)
            weights = torch.where(raw_sum > 0, raw / raw_sum.clamp_min(1e-30) * old_sum, torch.zeros_like(raw))
            trial_weight = old_g.sum(1)
        elif arm == "M":
            raw = old_g * (1.0 + correct * r)
            old_sum = old_g.sum(1, keepdim=True)
            raw_sum = raw.sum(1, keepdim=True)
            weights = torch.where(raw_sum > 0, raw / raw_sum.clamp_min(1e-30) * old_sum, torch.zeros_like(raw))
            trial_weight = old_g.sum(1)
        else:
            raise ValueError("Unknown arm " + str(arm))
        if arm == "J":
            target = (window_prob * weights[:, None, :]).sum(-1)
        else:
            total = weights.sum(1, keepdim=True)
            target = (window_prob * weights[:, None, :]).sum(-1) / total.clamp_min(1e-30)
            target = torch.where(total > 0, target, torch.full_like(target, 1.0 / t4.shape[1]))
    denom = trial_weight.sum()
    per_trial = F.kl_div(student_logp, target, reduction="none").sum(-1) * (temp * temp)
    loss = (per_trial * trial_weight).sum() / denom.clamp_min(1e-8)
    diag = {"denom": float(denom.detach()), "trial_weight_sum": float(trial_weight.sum().detach())}
    if arm == "J":
        diag["j_window_equal_max_abs_error"] = float((weights - 0.25).abs().max().detach())
        diag["j_trial_weight_cv"] = float((trial_weight.std(unbiased=False) / trial_weight.mean().clamp_min(1e-30)).detach())
    if arm in ("K", "L", "M"):
        got = weights.sum(1)
        delta = (got.double() - old_g.sum(1).double()).abs()
        rel = delta / old_g.sum(1).double().abs().clamp_min(1e-12)
        diag["klm_trial_sum_max_abs_error"] = float(delta.max().detach())
        diag["klm_trial_sum_max_rel_error"] = float(rel.max().detach())
    return loss, diag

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
    epoch_native_series: list[torch.Tensor],
    t_pred: np.ndarray,
    t_trace: dict,
    t_prep: dict,
    teacher_wall_share: float,
    arm, csp, win_perm, trial_perm, csp_identity, target_hashes, source_g_hash,
) -> dict:
    out = folder(spec,arm)
    out.mkdir(parents=True, exist_ok=True)
    if valid(spec,arm):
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

    n_cal = len(split["y_cal"])
    architecture = dict(
        student_parameters=sum(v.numel() for v in s_model.parameters()),
        auxiliary_parameters=0,
        student_aux_head=False,
        teacher_probe=True,
        native_classifier=type(classifier(s_model, student_name)).__name__,
        prediction_readout="native_classifier_only",
        adfcnn_native_logsoftmax=(student_name == "adfcnn"),
    )
    if n_cal != p.learning_rates(frozen, spec)["n_cal"]:
        raise ValueError("Actual calibration count differs from frozen split")
    identity = dict(
        **p.learning_rates(frozen, spec),
        experiment_arm=arm, csp_identity=csp_identity, reference=evidence,
        teacher_target_sha256=(target_hashes["native_fc_sha256"] if arm == "I" else target_hashes["window_probe_sha256"]),
        teacher_target_series_sha256=target_hashes, teacher_replay_audit=TEACHER_AUDIT,
        teacher_target_head=("native_fc" if arm == "I" else "window_probe"),
        teacher_target_split="calibration_train", teacher_target_uid_sha256=f.uid_hash(cal_uids),
        probe_source_split="calibration_train", student_aux_head=False,
        student_head_name=type(classifier(s_model, student_name)).__name__, prediction_readout="native_classifier_only",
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
        target_timing="teacher native FC and train-only window-probe logits captured on aligned calibration rows before same-epoch optimizer updates",
    )
    f.write_json(out / "resolved_identity.json", identity)

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    s_batch = int(s_native["batch_size"])
    history, diagnostics = [], []
    weight_audit = dict(j_window_equal_max_abs_error=None, j_trial_weight_cv=None,
        klm_trial_sum_max_abs_error=None, klm_trial_sum_max_rel_error=None,
        source_g_hash=source_g_hash, n_trials_checked=0, passed=True)

    for ep in range(100):
        s_model.train()
        order = orders[ep]
        ep_maps = epoch_maps_series[ep]
        ep_native = epoch_native_series[ep]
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
            sample = bi == 0 and (ep + 1) in p.DIAGNOSTIC_EPOCHS
            kd, diag = single_head_kd(ep_native[rows], ep_maps[rows], z_s, y_b, csp[rows], arm,
                float(module["temperature"]))
            weight_audit["n_trials_checked"] += int(len(rows))
            if arm == "J":
                weight_audit["j_window_equal_max_abs_error"] = max(weight_audit["j_window_equal_max_abs_error"] or 0.0, diag["j_window_equal_max_abs_error"])
                weight_audit["j_trial_weight_cv"] = max(weight_audit["j_trial_weight_cv"] or 0.0, diag["j_trial_weight_cv"])
            if arm in ("K", "L", "M"):
                weight_audit["klm_trial_sum_max_abs_error"] = max(weight_audit["klm_trial_sum_max_abs_error"] or 0.0, diag["klm_trial_sum_max_abs_error"])
                weight_audit["klm_trial_sum_max_rel_error"] = max(weight_audit["klm_trial_sum_max_rel_error"] or 0.0, diag["klm_trial_sum_max_rel_error"])
                if diag["klm_trial_sum_max_abs_error"] > 2e-6 or diag["klm_trial_sum_max_rel_error"] > 2e-5:
                    weight_audit["passed"] = False
                    raise ValueError("K/L/M per-trial g-mass conservation failed")
            if arm == "J" and (diag["j_window_equal_max_abs_error"] > 1e-7 or diag["j_trial_weight_cv"] > 1e-7):
                weight_audit["passed"] = False
                raise ValueError("J equal-window or equal-trial weight check failed")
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

    # Test inference reads only the native student classifier. Teacher/CSP targets stay in calibration training.
    s_model.eval()
    parts, logits_parts = [], []
    with torch.no_grad():
        for chunk in s_x_test.split(s_batch):
            z = s_adapter.forward(s_model, chunk.to(device))[1]
            logits_parts.append(z.detach().cpu().numpy())
            parts.append(z.argmax(-1).cpu())
    s_pred = torch.cat(parts).numpy()
    s_logits = np.concatenate(logits_parts, axis=0)
    predictions = {teacher_name: t_pred, student_name: s_pred}
    measured = {
        teacher_name: p.metrics(split["y_test"], t_pred),
        student_name: p.metrics(split["y_test"], s_pred),
    }
    architecture["test_heads_used"] = ["native_classifier_only"]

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
        student_aux_head=False,
        prediction_readout="native_classifier_only",
        verification=verification,
        wall_seconds=(time.monotonic() - started) + teacher_wall_share,
    )
    np.savez_compressed(out / "predictions.npz", uids=np.asarray(test_uids, dtype=str), y=split["y_test"],
        student_logits=s_logits, **predictions)
    f.write_json(out / "evaluation.json", result)
    f.write_json(out / "training.json", dict(history=history, diagnostics=diagnostics, weight_audit=weight_audit))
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
    n,c=8,3; temp=4.0
    native=torch.randn(n,c); windows=torch.randn(n,c,4); logits=torch.randn(n,c,requires_grad=True)
    labels=torch.arange(n)%c; prob=torch.rand(n,4)
    for arm in ARMS:
        loss,diag=single_head_kd(native,windows,logits,labels,prob,arm,temp)
        assert torch.isfinite(loss)
        grad=torch.autograd.grad(loss,logits,retain_graph=True)[0]
        assert torch.isfinite(grad).all() and float(grad.abs().sum())>0
        if arm=="J": assert diag["j_window_equal_max_abs_error"]==0 and diag["j_trial_weight_cv"]==0
        if arm in ("K","L","M"): assert diag["klm_trial_sum_max_abs_error"]<2e-6
    print("SINGLE_HEAD_KD_SELFTEST_PASS",flush=True)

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
    csp_identity=dict(path=str(path).replace("/data/llx/", "/data1/llx/"),sha256=f.sha(path),metadata_sha256=f.sha(path.with_suffix(".json")),raw_sha256=meta["raw_sha256"])
    generator=torch.Generator().manual_seed(seed+int(protocol["shuffle_seed_offset"]))
    orders=[torch.randperm(n,generator=generator) for _ in range(100)]
    ref=frozen["references"][p.ref_key(teacher+"_"+p.STUDENTS[0],dataset,subject,seed)]["ce"][teacher]
    module=p.expected_module(frozen,specs[0])
    print("TEACHER_REPLAY",teacher,dataset,subject,seed,flush=True)
    t0=time.monotonic()
    native_maps, maps, t_pred, t_trace, t_prep=_run_teacher_targets(teacher,dataset,split,classes,seed,device,ref,protocol,module,orders)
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
    ap=ROOT/"teacher_replay_v4"/dataset/teacher/("s%d_seed%d_%s.json"%(subject,seed,uuid.uuid4().hex))
    if ap.exists():raise ValueError("Teacher audit already exists; preserve prior trajectory")
    f.write_json(ap,audit)
    TEACHER_AUDIT=dict(path=str(ap),sha256=f.sha(ap),disagreement_n=audit["disagreement_n"])
    print("TEACHER_AUDIT",TEACHER_AUDIT,flush=True)
    if len(maps)!=100 or len(native_maps)!=100 or any(x.shape!=(n,classes,4) or not torch.isfinite(x).all() for x in maps) or any(x.shape!=(n,classes) or not torch.isfinite(x).all() for x in native_maps):
        raise ValueError("Teacher target shape/finite mismatch")
    hashes={
        "native_fc_sha256":hashlib.sha256(json.dumps([f.array_sha(x.detach().cpu().numpy()) for x in native_maps],separators=(",",":")).encode()).hexdigest(),
        "window_probe_sha256":hashlib.sha256(json.dumps([f.array_sha(x.detach().cpu().numpy()) for x in maps],separators=(",",":")).encode()).hexdigest(),
    }
    ghash=_g_series_hash(maps)
    for sp in specs:
        for arm in arms:
            if valid(sp,arm):
                old=p.read(folder(sp,arm)/"resolved_identity.json")
                if old.get("teacher_target_series_sha256")!=hashes:
                    raise ValueError("Partial group teacher trajectory differs; preserve records for review")

    for arm in arms:
        for sp in specs:
            if valid(sp,arm):continue
            out=folder(sp,arm);out.mkdir(parents=True,exist_ok=True)
            with (out/"run.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                _run_student_for_spec(frozen,sp,device,source.source_manifest_sha256,split,cal_uids,test_uids,classes,
                    orders,maps,native_maps,t_pred,t_trace,t_prep,share,arm,csp,wp,tp,csp_identity,hashes,ghash)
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
