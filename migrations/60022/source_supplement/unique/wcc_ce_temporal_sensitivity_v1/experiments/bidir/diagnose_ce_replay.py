"""Compare original joint independent CE loop and isolated historical RNG replay."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,fcntl,json,random,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import fixed_fewshot as f,wcc_final_protocol as p
from experiments.bidir.ce_rng_replay import build,adapter
from experiments.bidir.run_wcc_final import _setup_device
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir.queue_utils import RESOURCE_LOCK
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_ce_temporal_sensitivity_v1")
def run(gpu):
    device=_setup_device(gpu)
    frozen=p.read(p.ROOT/"frozen.json")
    results=[]
    for subj,seed in ((1,666),(1,667),(0,666)):
        ref=frozen["references"][p.ref_key("cbramod_ifnet","BNCI2014001",subj,seed)]["ce"]["ifnet"]
        source,split,uid,test_uid=f.data_for("BNCI2014001",subj,seed,frozen["protocol"])
        a,isolated,stream,trace=build("ifnet","BNCI2014001",split,2,seed,device,ref,frozen["protocol"])
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        ta=adapter("cbramod","BNCI2014001",22,device)
        sa=adapter("ifnet","BNCI2014001",22,device)
        tm=ta.build(2);sm=sa.build(2)
        initial_equal=f.state_hash(sm)==f.state_hash(isolated)
        assert initial_equal
        ident=p.read(ref["path"])["identity"]
        tc=ident["big_training"];sc=ident["small_training"]
        opts=[torch.optim.AdamW(m.parameters(),lr=float(c["lr"]),weight_decay=float(c["weight_decay"]))
              for m,c in ((tm,tc),(sm,sc),(isolated,sc))]
        tx=ta.preprocess(split["x_cal_raw"]);sx=sa.preprocess(split["x_cal_raw"])
        labels=torch.as_tensor(split["y_cal"],dtype=torch.long)
        gen=torch.Generator().manual_seed(seed+100003)
        first=None;maxlog=0.
        for ep in range(100):
            tm.train();sm.train();isolated.train()
            for bi,rows in enumerate(torch.randperm(len(labels),generator=gen).split(tc["batch_size"])):
                y=labels[rows].to(device)
                for o in opts:o.zero_grad(set_to_none=True)
                zt=ta.forward(tm,tx[rows].to(device))[1]
                zs=sa.forward(sm,sx[rows].to(device))[1]
                with stream.use(len(rows)):
                    zi=a.forward(isolated,sx[rows].to(device))[1]
                delta=float((zs-zi).abs().max())
                maxlog=max(maxlog,delta)
                if delta and first is None:first=[ep+1,bi,delta]
                (F.cross_entropy(zt,y)+F.cross_entropy(zs,y)).backward()
                F.cross_entropy(zi,y,label_smoothing=float(ref["parameters"]["label_smoothing"])).backward()
                for o in opts:
                    torch.nn.utils.clip_grad_norm_(o.param_groups[0]["params"],1.0);o.step()
            fac=0.5*(1+np.cos(np.pi*(ep+1)/100))
            for o,c in zip(opts,(tc,sc,sc)):o.param_groups[0]["lr"]=float(c["lr"])*fac
        sm.eval();isolated.eval()
        test=sa.preprocess(split["x_test_raw"])
        with torch.no_grad():
            pred=torch.cat([sa.forward(sm,x.to(device))[1].argmax(-1).cpu() for x in test.split(tc["batch_size"])]).numpy()
            ipred=torch.cat([a.forward(isolated,x.to(device))[1].argmax(-1).cpu() for x in test.split(tc["batch_size"])]).numpy()
        with np.load(Path(ref["path"]).with_name("predictions.npz"),allow_pickle=False) as z: hist=z["small"]
        results.append(dict(subject=subj,seed=seed,initial_equal=initial_equal,
            first_logit_difference=first,max_logit_difference=maxlog,
            original_vs_history=int(np.count_nonzero(pred!=hist)),
            isolated_vs_history=int(np.count_nonzero(ipred!=hist)),
            original_vs_isolated=int(np.count_nonzero(pred!=ipred)),
            student_parameters=ref["parameters"],original_student_parameters=sc,
            original_teacher_parameters=tc))
        (OUT/"diagnostic.json").write_text(json.dumps(results,indent=2))
        print("DIAGNOSTIC",subj,seed,results[-1]["original_vs_history"],results[-1]["isolated_vs_history"],first,flush=True)
        del tm,sm,isolated,opts,ta,sa,a,tx,sx
        torch.cuda.empty_cache()
def dispatch():
    policy=settings()
    while True:
        with RESOURCE_LOCK.open("a") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            active=active_workers()
            choices=eligible_gpus(snapshot(),active,policy) if len(active)<policy["shared_workers_limit"] else []
            if choices:
                gpu=choices[0]["gpu"]
                proc=subprocess.Popen(["nice","-n","10",sys.executable,"-B","-u","-m",
                    "experiments.bidir.diagnose_ce_replay","--gpu",str(gpu)])
                break
        time.sleep(10)
    return proc.wait()
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--gpu",type=int);a=ap.parse_args()
    if a.gpu is None:sys.exit(dispatch())
    run(a.gpu)
