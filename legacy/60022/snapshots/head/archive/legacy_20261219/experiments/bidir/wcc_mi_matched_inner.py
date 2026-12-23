"""Matched WCC-Final / temporal-CE inner calibration tuning for five MI tasks."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F
from data.preproc import bandpass
from experiments.bidir import fixed_fewshot as f, ce_rng_replay as replay
from experiments.bidir import wcc_final_protocol as p, wcc_final_preprocessing as prep
from experiments.bidir import run_wcc_final as wcc
from experiments.bidir.wcc_head_controls import holdout, optimizer
from experiments.bidir.wcc_temporal_ce_all15_protocol import temporal_ce_loss
from experiments.bidir.mirepnet_preprocessing import prepare_teacher
from experiments.distill.run_fewshot_structure_kd import split_utils
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from collab.all45_nocam_vs_kd import ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from experiments.storage import RESULTS_ROOT, DATA_CACHE_ROOT, REPORTS_ROOT, require_external_output, require_report_output

NAME = "wcc_mi_matched_inner_v1"
ROOT = require_external_output(RESULTS_ROOT / "bidir" / NAME)
CACHE = require_external_output(DATA_CACHE_ROOT / NAME)
REPORT = require_report_output(REPORTS_ROOT / NAME / "report.md").parent
TEACHERS = ("cbramod","mirepnet","neurogpt")
STUDENTS = tuple(p.STUDENTS)
CANDIDATES = ((.5,1.),(.25,1.),(1.,1.),(.5,.5),(.5,2.))
ALPHAS = (0.,.25,.5,.75,1.)
N_CANDIDATES = 7
FILES = ("experiments/bidir/wcc_mi_matched_inner.py","experiments/bidir/run_wcc_final.py",
         "experiments/bidir/wcc_final_preprocessing.py","experiments/bidir/ce_rng_replay.py",
         "experiments/bidir/fixed_fewshot.py","experiments/bidir/wcc_final_protocol.py",
         "experiments/bidir/wcc_temporal_ce_all15_protocol.py","collab/temporal_cam.py",
         "collab/wcc_final_adfcnn.py","collab/unified_pack4_probe.py","collab/window_class_cam_kd.py")

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def jobs():
    return [(ds,s,z) for ds,n in p.DATASETS.items() for s in range(n) for z in p.SEEDS]

def folder(job):
    ds,s,z = job
    return ROOT / "runs" / ds / ("s%d_seed%d" % (s,z))

def manifest():
    frozen = p.read(p.ROOT / "frozen.json")
    check(frozen["parameters"] == f.parameter_yaml(p.PARAMETERS), "WCC recipe changed")
    check(frozen["protocol"] == f.load_protocol(), "Fixed protocol changed")
    cfg = dict(name=NAME, candidates=[list(v) for v in CANDIDATES], alphas=list(ALPHAS),
        teachers=list(TEACHERS), students=list(STUDENTS), datasets=dict(p.DATASETS),
        seeds=list(p.SEEDS), epochs=100, extra_candidates=dict(wcc=[[.5,1.,1.],[.5,1.,2.]],ce=[[.25,2.,1.],[1.,.5,1.]]), split="per_class_last_floor_n_over_3",
        selection="accuracy_percent; seed mean within subject, equal subjects and teachers; ties default then candidate order then alpha closest to 0.5",
        scope="calibration_inner_only", wcc_temperature=4., ce_temperature=1.,
        frozen_sha=f.sha(p.ROOT / "frozen.json"), parameters_sha=f.sha(p.PARAMETERS),
        code={n:f.sha(f.ROOT/n) for n in FILES}, torch=str(torch.__version__), numpy=str(np.__version__))
    return frozen, cfg

def initialize():
    _, cfg = manifest()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists():
        check(p.read(path) == cfg, "Manifest changed")
    else:
        f.write_json(path,cfg)
    print("prepared", len(jobs()), f.digest(cfg), flush=True)

def calibration(job, frozen):
    ds,s,z = job
    source = f.load_dataset_subjects(ds,[s])
    indices = np.flatnonzero(np.asarray(source.subjects,dtype=np.int64) == s)
    labels = np.asarray(source.y[indices],dtype=np.int64)
    local, _ = split_utils.split_indices_with_val_ratio(np.arange(len(indices)), labels, .7, z)
    selected = indices[np.asarray(local,dtype=np.int64)]
    ids = np.asarray(source.trial_uid[selected]).astype(str).tolist()
    rec = frozen["splits"][f"{ds}:{s}:{z}"]
    check(ids == rec["calibration_uids"] and f.uid_hash(ids) == rec["train_uid_sha256"]
          and source.source_manifest_sha256 == rec["source_manifest_sha256"], "Calibration identity mismatch")
    y = np.asarray(source.y[selected],dtype=np.int64)
    x = np.asarray(source.x[selected],dtype=np.float32)
    it,iv = holdout(y)
    return dict(x_cal_raw=x[it],x_test_raw=x[iv],y_cal=y[it],y_test=y[iv],
                train=[ids[i] for i in it], val=[ids[i] for i in iv],
                source=source.source_manifest_sha256)

def inputs(name, ds, split, adapter):
    # The test slot contains only the internal validation subset.
    if name == "mirepnet":
        directory = require_external_output(CACHE / "mirepnet_inputs" / f.digest(prep._mirepnet_request(ds,split,adapter)))
        directory.mkdir(parents=True,exist_ok=True)
        request = prep._mirepnet_request(ds,split,adapter)
        with (directory/"cache.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (directory/"manifest.json").exists():
                f.write_json(directory/"request.json",request)
                np.savez(directory/"raw.npz",cal=split["x_cal_raw"],test=split["x_test_raw"])
                subprocess.run([prep.MIREPNET_PYTHON,"-B","-m","experiments.bidir.wcc_final_preprocessing",
                                "--build-mirepnet-inputs",str(directory)],check=True)
            meta = p.read(directory/"manifest.json")
            check(meta["request"] == request and f.sha(directory/"model_inputs.npz") == meta["input_file_sha256"],
                  "MIRepNet input identity mismatch")
            with np.load(directory/"model_inputs.npz",allow_pickle=False) as data:
                a,b = data["cal"].copy(),data["test"].copy()
            check(f.array_sha(a) == meta["cal_input_sha256"] and f.array_sha(b) == meta["test_input_sha256"],
                  "MIRepNet input digest mismatch")
            return torch.from_numpy(a),torch.from_numpy(b),dict(ea_sha256=meta["ea_sha256"])
    a,b,trace = prep.prepare_input(name,ds,split,adapter)
    return a,b,trace

def build(name, teacher, job, split, frozen, device):
    ds,s,z = job
    pair = teacher + "_" + (STUDENTS[0] if name in TEACHERS else name)
    ref = frozen["references"][p.ref_key(pair,ds,s,z)]["ce"][name]
    adapter,net,rng,trace = replay.build(name,ds,split,len(np.unique(split["y_cal"])),z,device,ref,frozen["protocol"])
    p.validate_initial_trace(trace,name,ref)
    train,val,pt = inputs(name,ds,split,adapter)
    trace.update(preprocessing=pt,train_sha=f.array_sha(train.numpy()),val_sha=f.array_sha(val.numpy()))
    def forward(net, batch):
        return adapter.forward(net,batch)[1]
    return net,forward,rng,train.to(device),val.to(device),trace,ref["parameters"]

def train_teacher(name, job, split, frozen, device, orders, y):
    ds,s,z = job
    net,forward,rng,train,val,trace,cfg = build(name,name,job,split,frozen,device)
    mod = frozen["parameters"][ds][name+"_"+STUDENTS[0]][p.ARM]["module"]
    seed = z + mod["probe_head_seed_offset"] + frozen["protocol"]["model_seed_offsets"][name]
    probe = UnifiedPack4TeacherProbe(net,name,len(np.unique(split["y_cal"])),train.shape[1],seed,target_steps=4).to(device)
    opt = optimizer(net,dict(optimizer=cfg["optimizer_type"],**{k:cfg[k] for k in
                    ("lr","weight_decay","optimizer_eps","optimizer_betas","clip_grad_norm","batch_size","label_smoothing")}))
    lr = mod["probe_lr"] * max(1.,40/len(y))
    popt = torch.optim.AdamW(probe.parameters(),lr=lr,weight_decay=mod["probe_wd"])
    popt.param_groups[0]["base_lr"] = lr
    targets = torch.empty((100,len(y),len(np.unique(split["y_cal"])),4),device=device)
    for ep,order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                logits = forward(net,train[idx])
            pooled,maps = probe.take(len(idx))
            targets[ep,idx] = maps.detach()
            F.cross_entropy(logits,y[idx],label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            popt.zero_grad(set_to_none=True)
            F.cross_entropy(pooled,y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(),mod["probe_clip"],error_if_nonfinite=True)
            popt.step()
        wcc.apply_cosine_lr(opt,ep+1,100)
        wcc.apply_cosine_lr(popt,ep+1,100)
    probe.close()
    check(torch.isfinite(targets).all().item(),"Nonfinite teacher targets")
    trace.update(probe_lr=lr,target_sha=f.array_sha(targets.cpu().numpy()))
    return targets,trace

def student_run(name, teacher, method, ci, job, split, frozen, device, orders, y, targets):
    ds,s,z = job
    net,forward,rng,train,val,trace,cfg = build(name,teacher,job,split,frozen,device)
    mod = frozen["parameters"][ds][teacher+"_"+name][p.ARM]["module"]
    weight,mult,temp = ( (*CANDIDATES[ci],4. if method=="wcc" else 1.) if ci < 5 else
        ( ((.5,1.,1.),(.5,1.,2.)) if method=="wcc" else ((.25,2.,1.),(1.,.5,1.)) )[ci-5] )
    head_seed = z + mod["head_seed_offset"] + frozen["protocol"]["model_seed_offsets"][name]
    before_cpu = torch.get_rng_state().clone()
    before_gpu = torch.cuda.get_rng_state(device).clone()
    head = wcc.receiver(net,name,"cam",int(np.unique(split["y_cal"]).size),head_seed,train.shape[-1],4).to(device)
    check(torch.equal(before_cpu,torch.get_rng_state()) and torch.equal(before_gpu,torch.cuda.get_rng_state(device)),
          "Head changed native RNG")
    head_hash = f.state_hash(head)
    opt = optimizer(net,dict(optimizer=cfg["optimizer_type"],**{k:cfg[k] for k in
                    ("lr","weight_decay","optimizer_eps","optimizer_betas","clip_grad_norm","batch_size","label_smoothing")}))
    hlr = cfg["lr"] * mod["student_head_lr_mult"][name] * max(1.,40/len(y)) * mult
    opt.add_param_group(dict(params=head.parameters(),lr=hlr,base_lr=hlr))
    params = list(net.parameters()) + list(head.parameters())
    crit = WindowClassCAMKDLoss(temperature=temp,target_steps=4,use_entropy_gate=True)
    for ep,order in enumerate(orders):
        net.train()
        lam = effective_kd_weight(ep+1,weight,5,5)
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)):
                main = forward(net,train[idx])
            _,maps = take(head,len(idx))
            loss = F.cross_entropy(main,y[idx],label_smoothing=cfg["label_smoothing"])
            if lam:
                if method == "wcc":
                    aux,_ = crit(targets[ep,idx],maps,compute_diagnostics=False)
                else:
                    aux = temporal_ce_loss(F.adaptive_avg_pool1d(maps,4),y[idx])
                loss = loss + lam*aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
        wcc.apply_cosine_lr(opt,ep+1,100)
    net.eval()
    head.eval()
    native,aux = [],[]
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            n = forward(net,chunk)
            a,_ = take(head,len(chunk))
            native.append(n.cpu())
            aux.append(a.cpu())
    native,aux = torch.cat(native),torch.cat(aux)
    check(torch.isfinite(native).all().item() and torch.isfinite(aux).all().item(),"Nonfinite validation")
    head.close()
    trace.update(head_init=head_hash,head_lr=hlr,weight=weight,lr_multiplier=mult,
                 method=method,candidate=ci,temperature=temp,teacher=teacher if method=="wcc" else None)
    return native,aux,trace

def save_candidate(path, native, aux, trace, split, identity):
    path.mkdir(parents=True,exist_ok=True)
    tmp = path / "scores.tmp.npz"
    np.savez_compressed(tmp,native=native.numpy(),aux=aux.numpy(),y=split["y_test"],uids=np.array(split["val"]))
    tmp.replace(path/"scores.npz")
    f.write_json(path/"done.json",dict(identity=identity,trace=trace,scores_sha=f.sha(path/"scores.npz")))

def valid(path, identity):
    if not (path/"done.json").exists():
        return False
    rec = p.read(path/"done.json")
    check(rec["identity"] == identity and rec["scores_sha"] == f.sha(path/"scores.npz"),"Changed completed candidate")
    return True

def run(job, device, frozen, identity):
    ds,s,z = job
    split = calibration(job,frozen)
    y = torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    gen = torch.Generator().manual_seed(z+frozen["protocol"]["shuffle_seed_offset"])
    orders = [torch.randperm(len(y),generator=gen).to(device) for _ in range(100)]
    root = folder(job)
    root.mkdir(parents=True,exist_ok=True)
    for teacher in TEACHERS:
        work = [(name,ci,root/teacher/name/str(ci)) for name in STUDENTS for ci in range(N_CANDIDATES)]
        ce = [(name,ci,root/"ce"/name/str(ci)) for name in STUDENTS for ci in range(N_CANDIDATES)] if teacher==TEACHERS[0] else []
        if all(valid(path,identity) for _,_,path in work+ce):
            continue
        cache = require_external_output(CACHE / "teacher_targets" / ds / ("s%d_seed%d" % (s,z)) / teacher)
        cache.mkdir(parents=True,exist_ok=True)
        meta_path, target_path = cache/"manifest.json",cache/"targets.pt"
        split_id = f.digest(dict(train=split["train"],source=split["source"],identity=identity,teacher=teacher))
        if meta_path.exists():
            tm = p.read(meta_path)
            check(tm["split_id"] == split_id and tm["file_sha"] == f.sha(target_path),"Teacher cache identity changed")
            targets = torch.load(target_path,map_location=device,weights_only=True)
            teacher_trace = tm["trace"]
            check(f.array_sha(targets.cpu().numpy()) == teacher_trace["target_sha"],"Teacher target hash mismatch")
        else:
            targets,teacher_trace = train_teacher(teacher,job,split,frozen,device,orders,y)
            tmp=cache/"targets.tmp.pt"
            torch.save(targets.cpu(),tmp)
            tmp.replace(target_path)
            f.write_json(meta_path,dict(split_id=split_id,train_uids=split["train"],source=split["source"],
                                       trace=teacher_trace,file_sha=f.sha(target_path)))
        f.write_json(root/(teacher+"_trace.json"),dict(teacher_trace,cache=str(cache)))
        for method, items in (("wcc",work),("ce",ce)):
            for name,ci,path in items:
                if valid(path,identity):
                    continue
                native,aux,trace = student_run(name,teacher,method,ci,job,split,frozen,device,orders,y,targets)
                save_candidate(path,native,aux,trace,split,identity)
                print("candidate",job,teacher,method,name,ci,flush=True)
        del targets
    f.write_json(root/"complete.json",dict(identity=identity,job=list(job)))

def complete(job,identity):
    root=folder(job)
    if not (root/"complete.json").exists():
        return False
    check(p.read(root/"complete.json")==dict(identity=identity,job=list(job)),"Changed group identity")
    return all(valid(root/t/n/str(c),identity) for t in (*TEACHERS,"ce") for n in STUDENTS for c in range(N_CANDIDATES))

def worker(gpu, index):
    frozen,cfg=manifest()
    check(p.read(ROOT/"manifest.json")==cfg,"Manifest drift")
    identity=f.digest(cfg)
    device=wcc._setup_device(gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    job=jobs()[index]
    root=folder(job)
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not complete(job,identity):
            run(job,device,frozen,identity)
        check(complete(job,identity),"Incomplete group")
    print("complete",job,flush=True)

def report():
    _,cfg=manifest()
    check(p.read(ROOT/"manifest.json")==cfg,"Manifest drift")
    identity=f.digest(cfg)
    done=[j for j in jobs() if complete(j,identity)]
    status=dict(expected=len(jobs()),complete=len(done),remaining=len(jobs())-len(done),
                candidate_results=sum(1 for _ in (ROOT/"runs").glob("*/*/*/*/*/done.json")))
    if len(done)!=len(jobs()):
        f.write_json(ROOT/"report_status.json",status)
        return
    rows={}
    for ds,s,z in done:
        root=folder((ds,s,z))
        ref=None
        for method in ("wcc","ce"):
            for teacher in TEACHERS if method=="wcc" else ("ce",):
                for name in STUDENTS:
                    for ci in range(N_CANDIDATES):
                        path=root/teacher/name/str(ci)
                        check(valid(path,identity),"Incomplete reporting input")
                        with np.load(path/"scores.npz",allow_pickle=False) as data:
                            y,uids,native,aux=(data[k].copy() for k in ("y","uids","native","aux"))
                        if ref is None:
                            ref=(y,uids)
                        check(np.array_equal(ref[0],y) and np.array_equal(ref[1],uids),"Validation identity mismatch")
                        for alpha in ALPHAS:
                            scores=(1-alpha)*native+alpha*aux
                            pred=scores.argmax(1)
                            acc=float((pred==y).mean()*100)
                            ba=float(np.mean([(pred[y==k]==k).mean() for k in np.unique(y)])*100)
                            rows.setdefault((ds,name,method,ci,alpha),[]).append((s,z,teacher,acc,ba))
    import csv
    REPORT.mkdir(parents=True,exist_ok=True)
    def choose(ds,name,method,limit=7,exclude=None):
        options=[]
        for ci in range(limit):
            for a in ALPHAS:
                vals=[v for v in rows[ds,name,method,ci,a] if v[0]!=exclude]
                subjects=sorted({v[0] for v in vals})
                acc=np.mean([np.mean([v[3] for v in vals if v[0]==s]) for s in subjects])
                ba=np.mean([np.mean([v[4] for v in vals if v[0]==s]) for s in subjects])
                options.append((float(acc),float(ba),ci,a))
        return min(options,key=lambda v:(-round(v[0],10),v[2]!=0,abs(v[3]-.5),v[2],v[3]))
    result=[]
    for ds in p.DATASETS:
        for name in STUDENTS:
            for method in ("wcc","ce"):
                acc,ba,ci,a=choose(ds,name,method)
                loo=[]
                for sub in range(p.DATASETS[ds]):
                    _,_,c2,a2=choose(ds,name,method,exclude=sub)
                    loo.append(np.mean([v[3] for v in rows[ds,name,method,c2,a2] if v[0]==sub]))
                shared=choose(ds,name,method,limit=5)
                result.append(dict(dataset=ds,student=name,method=method,candidate=ci,alpha=a,
                    accuracy_tuning=acc,balanced_accuracy_tuning=ba,loo_selection_accuracy=float(np.mean(loo)),
                    common5_accuracy=shared[0],common5_candidate=shared[2],common5_alpha=shared[3]))
    def write_csv(path,records):
        with path.open("w",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    write_csv(REPORT/"selected.csv",result)
    all_rows=[]
    for (ds,name,method,ci,a),vals in rows.items():
        all_rows.append(dict(dataset=ds,student=name,method=method,candidate=ci,alpha=a,
            accuracy=float(np.mean([v[3] for v in vals])),balanced_accuracy=float(np.mean([v[4] for v in vals]))))
    write_csv(REPORT/"candidates.csv",all_rows)
    f.write_json(REPORT/"summary.json",dict(identity=identity,configuration=cfg,selected=result,status=status))
    lines=["# MI 校准内 WCC 调参汇总","","Accuracy (%)，每被试先平均种子，WCC 三教师等权。最高分为同一内验证集调参分数。留一被试选参仅作内部检查。","",
           "|任务|学生|方法|候选|α|调参准确率|留一被试选参准确率|","|---|---|---|---:|---:|---:|---:|"]
    for r in result:
        lines.append("|{dataset}|{student}|{method}|{candidate}|{alpha}|{accuracy_tuning:.2f}|{loo_selection_accuracy:.2f}|".format(**r))
    (REPORT/"report.md").write_text("\n".join(lines)+"\n")
    f.write_json(ROOT/"report_status.json",status)
    print("report complete",REPORT,flush=True)

def dispatch():
    from experiments.bidir.queue_wcc_final import RESOURCE_LOCK, shared_workers, settings, snapshot, eligible_gpus
    _,cfg=manifest()
    check(p.read(ROOT/"manifest.json")==cfg,"Manifest drift")
    identity=f.digest(cfg)
    tasks=jobs()
    pending=[i for i,j in enumerate(tasks) if not complete(j,identity)]
    logs=ROOT/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    active={}
    failures=[]
    retries={}
    policy=settings()
    check(os.getpriority(os.PRIO_PROCESS,0)>=10,"Launch with nice -n 10")
    with (ROOT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or active:
            for pid,(proc,i,log) in list(active.items()):
                code=proc.poll()
                if code is None:
                    continue
                del active[pid]
                if code or not complete(tasks[i],identity):
                    tail=log.read_text(errors="replace")[-4000:]
                    if "out of memory" in tail.lower() and retries.get(i,0)<2:
                        retries[i]=retries.get(i,0)+1
                        pending.append(i)
                    else:
                        failures.append(dict(job=i,code=code,log=str(log),tail=tail))
            ncomplete=sum(1 for j in tasks if (folder(j)/"complete.json").exists())
            f.write_json(ROOT/"queue.json",dict(complete=ncomplete,expected=len(tasks),pending=len(pending),
                         active=list(active),failures=failures,updated=time.time()))
            if failures and not active:
                raise RuntimeError("Worker failure; see queue.json")
            if pending and not failures:
                with RESOURCE_LOCK.open("a") as rl:
                    fcntl.flock(rl,fcntl.LOCK_EX)
                    workers=shared_workers()
                    stats=snapshot()
                    choices=eligible_gpus(stats,workers,policy)
                    # Include newly launched processes before CUDA registration.
                    total=len(set(workers)|set(active))
                    if total<policy["shared_workers_limit"] and choices and (ncomplete>0 or not active):
                        gpu=choices[0]["gpu"]
                        i=pending.pop(0)
                        log=logs/("job_%04d_%d.log"%(i,time.time_ns()))
                        import sys
                        with log.open("x") as out:
                            proc=subprocess.Popen([sys.executable,"-B","-u","-m",
                              "experiments.bidir.wcc_mi_matched_inner","--worker",str(i),"--gpu",str(gpu),
                              "--folder",str(ROOT)],stdout=out,stderr=subprocess.STDOUT)
                        active[proc.pid]=(proc,i,log)
                        f.write_json(log.with_suffix(".json"),dict(job=list(tasks[i]),gpu=gpu,policy=policy,
                                     snapshot=stats,identity=identity,pid=proc.pid))
                        time.sleep(2)
                        continue
            time.sleep(10)
    report()

def preflight():
    _,cfg=manifest()
    check(len(jobs())==len(set(jobs())),"Duplicate jobs")
    check(len(CANDIDATES)==5 and N_CANDIDATES==7 and len(ALPHAS)==5,"Invalid grid")
    y=np.array([0,0,0,1,1,1,1,1,1])
    tr,va=holdout(y)
    check(len(tr)+len(va)==len(y) and not set(tr)&set(va),"Invalid holdout")
    z=torch.randn(2,3,4,requires_grad=True)
    temporal_ce_loss(z,torch.tensor([0,1])).backward()
    check(torch.isfinite(z.grad).all().item(),"Invalid CE gradient")
    initialize()
    print("preflight OK",flush=True)

if __name__=="__main__":
    import sys
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--queue",action="store_true")
    parser.add_argument("--report",action="store_true")
    parser.add_argument("--worker",type=int)
    parser.add_argument("--gpu",type=int)
    parser.add_argument("--folder")
    args=parser.parse_args()
    if args.prepare:
        preflight()
    elif args.queue:
        dispatch()
    elif args.report:
        report()
    elif args.worker is not None:
        check(args.folder and Path(args.folder).resolve()==ROOT,"Invalid worker root")
        worker(args.gpu,args.worker)
    else:
        parser.error("Specify an action")

