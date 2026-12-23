"""Replay historical P, capturing final temporal sensitivity."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, inspect, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import run_wcc_csp_strength_v1 as w
from experiments.bidir import run_wcc_final as final
from experiments.bidir.temporal_sensitivity_inputs import variants, VARIANT_NAMES
from experiments.bidir.wcc_final_preprocessing import prepare_input
from experiments.bidir import fixed_fewshot as f, wcc_final_protocol as p
from collab.all45_nocam_vs_kd import take
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1")
WEIGHTS=Path("/data1/llx/BigSmallcollab/weights/wcc_temporal_sensitivity_v1")
ctx={}

def checkpoint(path, model, readout):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise ValueError("Checkpoint already exists: "+str(path))
    torch.save({"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                "readout":{k:v.detach().cpu() for k,v in readout.state_dict().items()}},path)

def margins(name, adapter, model, readout, clean, split, dataset, device, teacher):
    model.eval()
    readout.eval()
    raw=split["x_cal_raw"]
    vv=variants(raw)
    assert len(vv)==9 and np.array_equal(np.asarray(vv[0]),raw)
    outputs=[]
    with torch.no_grad():
        for i,v in enumerate(vv):
            x=clean if i==0 else prepare_input(name,dataset,dict(split,x_test_raw=v),adapter)[1]
            chunks=[]
            for chunk in x.split(32):
                adapter.forward(model,chunk.to(device))
                _,m=readout.take(len(chunk)) if teacher else take(readout,len(chunk))
                m=F.adaptive_avg_pool1d(m,4)
                chunks.append((m[:,0,:]-m[:,1,:]).cpu())
            outputs.append(torch.cat(chunks).numpy())
    result=np.stack(outputs).astype(np.float32)
    assert result.shape==(9,43,4) and np.isfinite(result).all()
    return result

def capture_teacher(local):
    name=local["teacher_name"]
    ctx["teacher_margin"]=margins(name,local["t_adapter"],local["t_model"],local["probe"],
        local["t_x_cal"],local["split"],local["dataset"],local["device"],True)
    group=f"{name}/s{ctx['subject']}_seed{ctx['seed']}"
    checkpoint(WEIGHTS/"teacher"/(group+".pt"),local["t_model"],local["probe"])

src=inspect.getsource(final._run_teacher_trajectory)
assert src.count("    probe.close()")==1
src=src.replace("    probe.close()","    capture_teacher(locals())\n    probe.close()")
scope=dict(final.__dict__,capture_teacher=capture_teacher)
exec(compile(src,"<teacher_capture>","exec"),scope)
w._run_teacher_trajectory=scope["_run_teacher_trajectory"]

def capture_student(local):
    name=local["student_name"]; teacher=local["teacher_name"]
    subject=local["subject"]; seed=local["seed"]
    model=local["s_model"]; head=local["head"]; adapter=local["s_adapter"]; device=local["device"]
    split=local["split"]; dataset=local["dataset"]
    old=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1/runs")/local["pair"]/dataset/f"s{subject}_seed{seed}"/"P"
    old_id=p.read(old/"resolved_identity.json")
    assert old_id["teacher_target_sha256"]==local["target_hashes"], "teacher trajectory changed"
    assert old_id["initial"]==local["identity"]["initial"], "initial identity changed"
    assert old_id["train_uid_sha256"]==local["identity"]["train_uid_sha256"]
    model.eval(); head.eval()
    pred=[]; aux=[]
    with torch.no_grad():
        for chunk in local["s_x_test"].split(local["s_batch"]):
            z=adapter.forward(model,chunk.to(device))[1]
            az,_=take(head,len(chunk))
            pred.append(z.argmax(-1).cpu()); aux.append(az.argmax(-1).cpu())
    with np.load(old/"predictions.npz",allow_pickle=False) as old_pred:
        assert np.array_equal(torch.cat(pred).numpy(),old_pred[name]), "student native prediction mismatch"
        assert np.array_equal(torch.cat(aux).numpy(),old_pred[name+"_aux"]), "student auxiliary prediction mismatch"
        assert np.array_equal(local["t_pred"],old_pred[teacher]), "teacher native prediction mismatch"
    sm=margins(name,adapter,model,head,local["s_x_cal"],split,dataset,device,False)
    key=f"{teacher}_{name}/s{subject}_seed{seed}"
    checkpoint(WEIGHTS/"student"/(key+".pt"),model,head)
    target=OUT/"folds"/(key+".npz")
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists(): raise ValueError("Existing output "+str(target))
    np.savez_compressed(target,teacher=ctx["teacher_margin"],student=sm,
        uids=np.asarray(local["cal_uids"],dtype=str),y=np.asarray(split["y_cal"],dtype=np.int64),
        variant_names=np.asarray(VARIANT_NAMES,dtype=str),subject=np.array(subject),seed=np.array(seed),
        teacher_name=np.array(teacher),student_name=np.array(name))
    f.write_json(target.with_suffix(".json"),dict(status="PASS",historical=str(old),
        historical_prediction_sha256=f.sha(old/"predictions.npz"),output_sha256=f.sha(target),
        identity=local["identity"],teacher_target_sha256=local["target_hashes"],
        calibration_uid_sha256=f.uid_hash(local["cal_uids"]),
        verification="exact native teacher, student and auxiliary prediction parity; all epoch teacher targets identical",
        weights=str(WEIGHTS)))

src=inspect.getsource(w._run_student_for_spec)
marker="    # Evaluate & verify exact zero-overhead folding"
assert marker in src
src=src.split(marker)[0]+"    capture_student(locals())\n    return {}\n"
scope2=dict(w.__dict__,capture_student=capture_student)
exec(compile(src,"<student_capture>","exec"),scope2)
train_student=scope2["_run_student_for_spec"]
scope2["folder"]=lambda sp,arm: OUT/"work"/sp["pair"]/sp["dataset"]/f"s{sp['subject']}_seed{sp['seed']}"/arm
scope2["valid"]=lambda sp,arm:False

def run(teacher,subject,seed,gpu):
    dataset="BNCI2014001"
    device=w._setup_device(gpu)
    assert torch.__version__=="2.1.0+cu118"
    assert torch.get_num_threads()==1 and torch.get_num_interop_threads()==1
    assert os.getpriority(os.PRIO_PROCESS,0)>=10
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    frozen=p.read(p.ROOT/"frozen.json")
    specs=[p.job(teacher+"_"+s,dataset,subject=subject,seed=seed) for s in p.STUDENTS]
    if all((OUT/"folds"/(f"{sp['pair']}/s{subject}_seed{seed}.npz")).exists() for sp in specs):
        print("ALREADY_DONE",teacher,subject,seed,flush=True);return
    ctx.update(subject=subject,seed=seed)
    protocol=frozen["protocol"];random.seed(seed);np.random.seed(seed)
    source,split,cal_uids,test_uids=f.data_for(dataset,subject,seed,protocol)
    assert len(cal_uids)==43 and len(test_uids)==101
    path=w.CSP/dataset/f"s{subject}_z{seed}.npz"
    meta=p.read(path.with_suffix(".json"))
    assert meta["sha256"]==f.sha(path)
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z["uid"],np.asarray(cal_uids,dtype=str))
        assert np.array_equal(z["y"],split["y_cal"])
        csp=torch.as_tensor(z["p_true"],device=device,dtype=torch.float32)
        wp=torch.as_tensor(z["window_perm"],device=device,dtype=torch.long)
        tp=torch.as_tensor(z["trial_perm"],device=device,dtype=torch.long)
    csp_id=dict(path=str(path),sha256=f.sha(path),metadata_sha256=f.sha(path.with_suffix(".json")),raw_sha256=meta["raw_sha256"])
    gen=torch.Generator().manual_seed(seed+int(protocol["shuffle_seed_offset"]))
    orders=[torch.randperm(43,generator=gen) for _ in range(100)]
    ref=frozen["references"][p.ref_key(teacher+"_"+p.STUDENTS[0],dataset,subject,seed)]["ce"][teacher]
    module=p.expected_module(frozen,specs[0])
    print("TEACHER",teacher,subject,seed,flush=True)
    maps,t_pred,t_trace,t_prep=w._run_teacher_trajectory(teacher,dataset,split,2,seed,device,ref,protocol,module,orders)
    hashes=[f.array_sha(x.detach().cpu().numpy()) for x in maps]
    w.TEACHER_AUDIT=dict(mode="historical_P_exact_target_hash_check")
    scope2["TEACHER_AUDIT"]=w.TEACHER_AUDIT
    for sp in specs:
        target=OUT/"folds"/(f"{sp['pair']}/s{subject}_seed{seed}.npz")
        if target.exists(): continue
        old=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1/runs")/sp["pair"]/dataset/f"s{subject}_seed{seed}"/"P"/"resolved_identity.json"
        assert p.read(old)["teacher_target_sha256"]==hashes, "teacher trajectory differs"
        print("STUDENT",sp,flush=True)
        train_student(frozen,sp,device,source.source_manifest_sha256,split,cal_uids,test_uids,2,
            orders,maps,t_pred,t_trace,t_prep,0.,"P",csp,wp,tp,csp_id,hashes)
    print("PASS_GROUP",teacher,subject,seed,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--teacher",required=True);a.add_argument("--subject",type=int,required=True)
    a.add_argument("--seed",type=int,required=True);a.add_argument("--gpu",type=int,required=True)
    x=a.parse_args()
    run(x.teacher,x.subject,x.seed,x.gpu)
