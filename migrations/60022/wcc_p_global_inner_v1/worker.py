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
STRENGTH={"N":2,"O":1,"P":2,"Q":4,"R":2}
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import run_wcc_csp_strength_resume_v2 as guard
from prep import K,W,check,writejson
import sys,scipy,sklearn
weighted_loss=guard.checked_loss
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

    probe.close()
    return torch.stack(epoch_maps_series),t_trace,t_prep,probe_lr
def fit(frozen,spec,device,split,classes,orders,epoch_maps_series,csp,cal_uids,out,tau,lam,ident):
    arm="P"
    guard.stats.clear()
    guard.stats.update(batches=0,hits=0,max_total_error=0.,max_correct_error=0.,max_incorrect_error=0.,max_float64_mass_error=0.,max_float32_reference_error=0.,first_hits=[])
    win_perm=torch.arange(4,device=device).expand(len(cal_uids),4)
    trial_perm=None
    started = time.monotonic()
    module = p.expected_module(frozen, spec)
    if float(module["aux_ce_weight"]) != 0.0:
        raise ValueError("aux_ce_weight (cam_weight) must be strictly 0.0")

    protocol = frozen["protocol"]
    pair, dataset, subject, seed = (spec[k] for k in ("pair", "dataset", "subject", "seed"))
    teacher_name, student_name = pair.split("_")
    refs_map = frozen["references"][p.ref_key(pair, dataset, subject, seed)]["ce"]
    ref_teacher, ref_student = refs_map[teacher_name], refs_map[student_name]
    module.update(temperature=tau,kd_weight=lam)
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
    with torch.no_grad():
        def read(model,x,original):
            vals=[]; aux=[]
            hook=classifier(model,student_name).register_forward_hook(lambda m,i,z: vals.append(z.detach().flatten(1).clone()))
            for chunk in x.split(s_batch):
                v=chunk.to(device)
                if original:
                    s_adapter.forward(model,v)
                    aux.append(take(head,len(v))[0])
                else:model(v)
            hook.remove()
            return (torch.cat(vals),torch.cat(aux)) if original else torch.cat(vals)
        a,b=read(s_model,s_x_cal,True)
        u,v=read(s_model,s_x_test,True)
        std=[float(i.double().std(unbiased=False)) for i in (a,b)]
        check(all(math.isfinite(i) and i>=1e-8 for i in std),'invalid training std')
        scale=std[0]/std[1]
        orig={k:t.clone() for k,t in head.readout.state_dict().items()}
        acc=[];ba=[];errors=[]
        y=torch.tensor(split['y_test'],device=device)
        for mult in (1.,scale):
            head.readout.load_state_dict({k:t*mult for k,t in orig.items()})
            for beta in (.3,.4,.5,.6,.7):
                native=fold(s_model,head,student_name,'cam',alpha=beta)
                check(sum(t.numel() for t in native.parameters())==architecture['student_parameters'],'fold size')
                folded=read(native,s_x_test,False)
                linear=(1-beta)*u+beta*mult*v
                diff=float((folded-linear).abs().max())
                check(diff<1e-4 and torch.equal(folded.argmax(1),linear.argmax(1)),f'fold {mult} {beta} {diff}')
                errors.append(diff)
                hit=folded.argmax(1)==y
                acc.append(100*int(hit.sum())/len(y))
                ba.append(float(np.mean([100*int(hit[y==c].sum())/int((y==c).sum()) for c in range(classes)])))
                del native
        head.close()
        out.mkdir(parents=True,exist_ok=True)
        np.savez(out/'scores.tmp.npz',main_train=a.cpu().numpy(),aux_train=b.cpu().numpy(),main_val=u.cpu().numpy(),aux_val=v.cpu().numpy(),
            y_train=split['y_cal'],y_val=split['y_test'],train=cal_uids,val=split['val'])
        (out/'scores.tmp.npz').replace(out/'scores.npz')
        f.write_json(out/'train.json',dict(history=history,diagnostics=diagnostics,guard=guard.stats,model=s_trace,
            prep=s_prep,params=s_native,module=module,head_lr=head_lr,protocol=protocol,architecture=architecture,
            environment=dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,python=sys.version)))
        writejson(out/'done.json',dict(identity=ident,student=student_name,tau=tau,lam=lam,scale=scale,error=max(errors),
            acc=acc,ba=ba,main=100*int((u.argmax(1)==y).sum())/len(y),aux=100*int((v.argmax(1)==y).sum())/len(y),
            scores=f.sha(out/'scores.npz'),train_sha=f.sha(out/'train.json'),seconds=time.monotonic()-started))
        print('PASS',out,'max_err',max(errors),flush=True)

def run(t,ds,s,z,gpu,configs):
    device=_setup_device(gpu)
    fr=p.read(p.ROOT/'frozen.json')
    protocol=fr['protocol']
    random.seed(z);np.random.seed(z)
    path=K/ds/f'{s}_{z}'
    info=p.read(path/'split.json')
    check(info['sha']==f.sha(path/'input.npz') and info['builder']==f.sha(Path(__file__).with_name('prep.py')),'input hash')
    check(info['calibration_uids']==fr['splits'][f'{ds}:{s}:{z}']['train_uid_sha256'],'calibration anchor')
    with np.load(path/'input.npz',allow_pickle=False) as a:
        x,y,tr,va,prob=[a[k] for k in ('x','y','tr','va','prob')]
    split=dict(x_cal_raw=x[tr],x_test_raw=x[va],y_cal=y[tr],y_test=y[va],val=info['val'])
    check(len(set(info['train'])&set(info['val']))==0 and len(tr)==len(info['train']),'overlap')
    n=len(tr);classes=len(np.unique(y))
    g=torch.Generator().manual_seed(z+int(protocol['shuffle_seed_offset']))
    orders=[torch.randperm(n,generator=g) for _ in range(100)]
    specs=[p.job(t+'_'+a,ds,subject=s,seed=z) for a in p.STUDENTS]
    ref=fr['references'][p.ref_key(specs[0]['pair'],ds,s,z)]['ce'][t]
    module=p.expected_module(fr,specs[0])
    key=dict(ds=ds,s=s,z=z,t=t,split=f.sha(path/'split.json'),recipe=f.sha(p.ROOT/'frozen.json'),
        worker=f.sha(__file__),orders=f.array_sha(torch.stack(orders).numpy()),torch=str(torch.__version__),
        source={r:f.sha(Path(os.environ['SRC'])/'experiments/bidir'/r) for r in
        ['run_wcc_csp_strength_resume_v2.py','run_wcc_final.py','wcc_final_preprocessing.py','ce_rng_replay.py']})
    cache=path/t
    cache.mkdir(exist_ok=True)
    target=cache/'maps.npy'
    if not (cache/'teacher.json').exists():
        print('TEACHER',t,ds,s,z,flush=True)
        maps,trace,prep,lr=_run_teacher_trajectory(t,ds,split,classes,z,device,ref,protocol,module,orders)
        np.save(target,maps.cpu().numpy())
        f.write_json(cache/'teacher.json',dict(key=key,sha=f.sha(target),trace=trace,prep=prep,params=ref['parameters'],lr=lr))
    meta=p.read(cache/'teacher.json')
    check(meta['key']==key and meta['sha']==f.sha(target),'teacher key')
    maps=torch.as_tensor(np.load(target,allow_pickle=False),device=device)
    check(maps.shape==(100,n,classes,4) and torch.isfinite(maps).all(),'teacher targets')
    csp=torch.as_tensor(prob,device=device,dtype=torch.float32)
    ident=dict(key=key,teacher=meta['sha'],csp=f.array_sha(prob))
    print('TARGET_OK',t,tuple(maps.shape),flush=True)

    for tau,l in configs:
        for sp in specs:
            stu=sp['pair'].split('_')[1]
            out=W/'runs'/ds/f'{s}_{z}'/t/stu/f'{tau}_{l}'
            if (out/'done.json').exists():
                d=p.read(out/'done.json')
                check(d['identity']==ident and d['scores']==f.sha(out/'scores.npz') and d['train_sha']==f.sha(out/'train.json'),'student identity')
                continue
            fit(fr,sp,device,split,classes,orders,maps,csp,info['train'],out,tau,l/100,ident)
if __name__=='__main__':
    _,t,ds,s,z,configs,_,gpu=sys.argv
    with (W/'logs'/f'{ds}_{s}_{z}_{t}.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(t,ds,int(s),int(z),int(gpu),json.loads(configs))

