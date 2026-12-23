"""Four-window linear aggregation controls with frozen offline teacher targets."""
from experiments.bidir import wcc_head_controls as b
import argparse, fcntl, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from copy import deepcopy
from experiments.storage import RESULTS_ROOT, require_external_output
from collab.all45_nocam_vs_kd import take
from collab.direct_fc_kd import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss

ROOT = require_external_output(RESULTS_ROOT / "bidir" / "wcc_linear_aggregate_inner_v1")
read, f = b.read, b.f
STUDENTS = ("ifnet",)
ARMS = ("learned", "frozen", "mean")
def jobs():
    return [(d,s,z) for s in range(1,max(b.COUNTS[d] for d in ("BNCI2014001","BNCI2014008","Nakanishi2015"))+1)
            for z in b.SEEDS for d in ("BNCI2014001","BNCI2014008","Nakanishi2015") if s<=b.COUNTS[d]]
def directory(job):
    d,s,z=job
    return ROOT/"runs"/d/f"s{s}_seed{z}"
def check(ok,msg):
    if not ok: raise ValueError(msg)
def context():
    m=b.read(b.mi.ROOT/"frozen.json")
    x=b.read(b.erp.ROOT/"frozen.json")
    c=b.f.parameter_yaml(b.CONFIG)
    check(m["parameters"]==b.f.parameter_yaml(b.mi.PARAMETERS) and m["protocol"]==b.f.load_protocol(),"MI source drift")
    b.mi.validate_parameter_rules(m["parameters"])
    check(x["parameters"]==b.erp.settings() and c==b.recipes(m,x["parameters"]),"recipe drift")
    for name in (b.TEACHER,"cbramod"):
        w=m["weights"][name]
        check(b.mi.content_sha(w["path"])==w["sha256"]==x["weights"][name]["sha256"],"weight drift")
    files=set(m["code_sha256"])|set(x["code"])|{
        "experiments/bidir/wcc_head_controls.py","experiments/bidir/wcc_linear_aggregate.py",
        "experiments/bidir/queue_wcc_linear_aggregate.py"}
    code={}
    for name in sorted(files):
        path=b.f.ROOT/name
        archived=b.f.ROOT/"archive/bidir_dml_hfd_cam"/name
        if path.exists(): code[name]=b.f.sha(path)
        elif archived.exists(): code[name]="archived:"+b.f.sha(archived)
        else: code[name]="absent_historical"
    doc=dict(parameters=c,config_sha256=b.f.sha(b.CONFIG),
             source_frozen_sha256=[b.f.sha(p.ROOT/"frozen.json") for p in (b.mi,b.erp)],
             code=code,torch=str(torch.__version__),numpy=str(np.__version__),
             jobs=[list(j) for j in jobs()],arms=list(ARMS),scope="inner_validation",
             design="native CE + auxiliary CE + shared window KL; final teacher offline targets")
    return m,x,c,doc
def initialize():
    ROOT.mkdir(parents=True,exist_ok=True)
    *_,doc=context()
    path=ROOT/"manifest.json"
    if path.exists(): check(read(path)==doc,"manifest changed")
    else: f.write_json(path,doc)
    print(ROOT,f.digest(doc),len(jobs()),flush=True)
class Aggregate(nn.Linear):
    def __init__(self,k):
        super().__init__(4*k,k)
        with torch.no_grad():
            self.weight.copy_(torch.eye(k).repeat(1,4)/4)
            self.bias.zero_()
    def forward(self,maps):
        check(maps.ndim==3 and maps.shape[-1]==4,"expected [B,K,4]")
        maps=maps-maps.mean(1,keepdim=True)
        return super().forward(maps.transpose(1,2).reshape(len(maps),-1))

def teacher(job,m,x,split,device,entry,orders,y,k,weight):
    ds,sub,z=job
    cfg,mod=entry["teacher"],entry["module"]
    net,forward,rng,train,val,trace=b.build(job,m,x,split,b.TEACHER,k,device)
    if ds in b.mi.DATASETS:
        probe=b.UnifiedPack4TeacherProbe(net,b.TEACHER,k,train.shape[1],
            z+mod["probe_head_seed_offset"]+m["protocol"]["model_seed_offsets"][b.TEACHER],target_steps=4)
    else:
        probe=b.cross.make_probe(net,b.TEACHER,dict(dataset=ds,subject=sub,seed=z),x["parameters"])
    probe.to(device)
    with torch.random.fork_rng(devices=[]):
        agg=Aggregate(k).to(device)
    opt=b.optimizer(net,cfg)
    lr=mod["probe_lr"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    po=torch.optim.AdamW(list(probe.parameters())+list(agg.parameters()),lr=lr,weight_decay=mod["probe_wd"])
    po.param_groups[0]["base_lr"]=lr
    for ep,order in enumerate(orders):
        net.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train[idx])
            _,maps=probe.take(len(idx))
            check(maps.shape[-1]==4,"teacher must have four windows")
            aux=agg(maps)
            F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            po.zero_grad(set_to_none=True)
            F.cross_entropy(aux,y[idx],weight=weight).backward()
            torch.nn.utils.clip_grad_norm_(list(probe.parameters())+list(agg.parameters()),mod["probe_clip"],error_if_nonfinite=True)
            po.step()
        b.cross.cosine(opt,ep+1,100)
        b.cross.cosine(po,ep+1,100)
    net.eval(); probe.eval(); agg.eval()
    with torch.no_grad():
        targets=[]
        for chunk in train.split(cfg["batch_size"]):
            forward(net,chunk)
            _,maps=probe.take(len(chunk))
            targets.append(maps)
        targets=torch.cat(targets).detach()
        scores=torch.cat([forward(net,c) for c in val.split(cfg["batch_size"])])
    probe.close()
    trace.update(aggregate_sha=f.state_hash(agg),targets_sha=f.array_sha(targets.cpu().numpy()),
                 aggregate_weight=agg.weight.detach().cpu().tolist(),aggregate_bias=agg.bias.detach().cpu().tolist())
    return targets,scores,deepcopy(agg).requires_grad_(False),trace

def student(arm,entry,start,device,seed,orders,y,weight,targets,teacher_agg):
    cfg,mod=entry["student"],entry["module"]
    original,forward,original_rng,train,val,_=start
    net,rng=deepcopy(original),deepcopy(original_rng)
    k=targets.shape[1]
    head=b.wcc.receiver(net,"ifnet","cam",k,seed,train.shape[-1],4).to(device)
    if arm=="frozen": agg=deepcopy(teacher_agg).requires_grad_(False)
    else:
        with torch.random.fork_rng(devices=[]): agg=Aggregate(k).to(device)
        if arm=="mean": agg.requires_grad_(False)
    opt=b.optimizer(net,cfg)
    lr=cfg["lr"]*mod["head_lr_mult"]*max(1.,mod["low_shot_lr_ref_trials"]/len(y))
    params=list(head.parameters())+[p for p in agg.parameters() if p.requires_grad]
    opt.add_param_group(dict(params=params,lr=lr,base_lr=lr))
    clip=list(net.parameters())+params
    crit=WindowClassCAMKDLoss(mod["temperature"],4,mod["use_entropy_gate"])
    trace=dict(initial_aggregate_sha=f.state_hash(agg), aggregate_trainable=arm=="learned",updates=0)
    t=time.monotonic()
    for ep,order in enumerate(orders):
        net.train()
        w=effective_kd_weight(ep+1,mod["kd_weight"],mod["warmup_epochs"],mod["ramp_epochs"])
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use(len(idx)): native=forward(net,train[idx])
            _,maps=take(head,len(idx))
            maps=F.adaptive_avg_pool1d(maps,4)
            aux=agg(maps)
            loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg["label_smoothing"])
            loss=loss+F.cross_entropy(aux,y[idx],weight=weight)
            if w:
                kd,_=crit(targets[idx],maps,compute_diagnostics=False)
                loss=loss+w*kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip,cfg["clip_grad_norm"],error_if_nonfinite=True)
            opt.step()
            trace["updates"]+=1
        b.cross.cosine(opt,ep+1,100)
    torch.cuda.synchronize(device)
    trace.update(train_seconds=time.monotonic()-t,final_aggregate_sha=f.state_hash(agg),
                 active_parameters=sum(p.numel() for p in clip if p.requires_grad))
    net.eval(); head.eval(); agg.eval()
    parts={s:[] for s in ("main","aux","fusion")}
    with torch.no_grad():
        for chunk in val.split(cfg["batch_size"]):
            native=forward(net,chunk)
            _,maps=take(head,len(chunk))
            aux=agg(F.adaptive_avg_pool1d(maps,4))
            for key,v in dict(main=native,aux=aux,fusion=(native+aux)*.5).items():
                parts[key].append(v)
    head.close()
    return {k:torch.cat(v) for k,v in parts.items()},trace

def run(job,ctx,device):
    ds,sub,z=job
    m,x,c,doc=ctx
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    split=b.inputs(job,m,x)
    k=len(np.unique(split["y_cal"]))
    y=torch.tensor(split["y_cal"],dtype=torch.long,device=device)
    w=b.erp.class_weights(split["y_cal"],k,ds=="BNCI2014008")
    weight=None if w is None else torch.tensor(w,device=device,dtype=torch.float)
    protocol=m["protocol"] if ds in b.mi.DATASETS else x["parameters"]
    g=torch.Generator().manual_seed(z+protocol["shuffle_seed_offset"])
    orders=[torch.randperm(len(y),generator=g).to(device) for _ in range(100)]
    entry=c["tasks"][ds]["ifnet"]["dual"]
    targets,pred,agg,tr=teacher(job,m,x,split,device,entry,orders,y,k,weight)
    arrays=dict(y=split["y_test"],uids=np.array(split["val"]),teacher=pred.cpu().numpy())
    result=dict(job=list(job),manifest=f.digest(doc),source=split["source"],train=split["train"],
                val=split["val"],class_weights=None if w is None else w.tolist(),teacher=tr,students={})
    start=b.build(job,m,x,split,"ifnet",k,device)
    seed=z+protocol["model_seed_offsets"]["ifnet"]+entry["module"]["head_seed_offset"]
    traces={}
    for arm in ARMS:
        scores,traces[arm]=student(arm,entry,start,device,seed,orders,y,weight,targets,agg)
        for key,v in scores.items(): arrays["ifnet_"+arm+"_"+key]=v.cpu().numpy()
    result["students"]["ifnet"]=dict(trace=start[-1],arms=traces)
    check(traces["frozen"]["initial_aggregate_sha"]==tr["aggregate_sha"]==
          traces["frozen"]["final_aggregate_sha"],"frozen aggregate changed")
    out=directory(job)
    np.savez_compressed(out/"predictions.npz",**arrays)
    f.write_json(out/"evaluation.json",result)
    f.write_json(out/"completion.json",{key:f.sha(out/key) for key in ("evaluation.json","predictions.npz")})
def valid(job,identity):
    out=directory(job)
    if not (out/"completion.json").exists():
        check(not (out/"evaluation.json").exists(),"Missing completion record")
        return False
    check(read(out/"completion.json")=={key:f.sha(out/key) for key in ("evaluation.json","predictions.npz")},"Corrupt completion")
    rec=read(out/"evaluation.json")
    check(rec["job"]==list(job) and rec["manifest"]==identity,"Changed job")
    return True
def worker(gpu,subset):
    device=b.wcc._setup_device(gpu)
    torch.empty(1,device=device)
    ctx=context()
    check(ctx[-1]==read(ROOT/"manifest.json"),"worker context changed")
    identity=f.digest(ctx[-1])
    for job in subset:
        out=directory(job); out.mkdir(exist_ok=True,parents=True)
        with (out/"run.lock").open("a") as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            if not valid(job,identity):
                print("start",job,flush=True)
                run(job,ctx,device)
                check(valid(job,identity),"missing completion")
                print("done",job,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--folder")
    p.add_argument("--gpu",type=int)
    p.add_argument("--jobs",type=int,nargs="+")
    a=p.parse_args()
    if a.prepare: initialize()
    else:
        check(str(ROOT)==a.folder,"invalid folder")
        worker(a.gpu,[jobs()[i] for i in a.jobs] if a.jobs else jobs())

