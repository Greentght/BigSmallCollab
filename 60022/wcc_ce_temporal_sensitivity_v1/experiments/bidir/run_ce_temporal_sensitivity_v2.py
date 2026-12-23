"""Replay native CE only; collect student responses before pairing saved teachers."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import fixed_fewshot as f, wcc_final_protocol as p
from experiments.bidir.ce_rng_replay import build
from experiments.bidir.run_wcc_final import _setup_device, apply_cosine_lr
from experiments.bidir.wcc_final_preprocessing import prepare_input
from experiments.bidir.temporal_sensitivity_inputs import variants, VARIANT_NAMES
from experiments.bidir.ce_temporal_readouts import (native_contributions,shared_features,
    fit_shared_projection,shared_projection,check_native)
from collab.all45_nocam_vs_kd import classifier
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_ce_temporal_sensitivity_v2")
WEIGHTS=Path("/data1/llx/BigSmallcollab/weights/wcc_ce_temporal_sensitivity_v2")
PRIOR=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1/folds")
TEACHERS=("cbramod","mirepnet","neurogpt")

def run(student,subject,seed,gpu):
    dataset="BNCI2014001"
    device=_setup_device(gpu)
    assert torch.get_num_threads()==1 and torch.get_num_interop_threads()==1
    frozen=p.read(p.ROOT/"frozen.json")
    refs=[frozen["references"][p.ref_key(t+"_"+student,dataset,subject,seed)]["ce"][student] for t in TEACHERS]
    assert all(r==refs[0] for r in refs), "CE references differ across teachers"
    ref=refs[0]; protocol=frozen["protocol"]
    random.seed(seed);np.random.seed(seed)
    source,split,uids,test_uids=f.data_for(dataset,subject,seed,protocol)
    assert len(uids)==43 and len(test_uids)==101
    for k,v in (("source_manifest_sha256",source.source_manifest_sha256),
                ("train_uid_sha256",f.uid_hash(uids)),("test_uid_sha256",f.uid_hash(test_uids))):
        assert ref["identity"][k]==v
    adapter,model,stream,trace=build(student,dataset,split,2,seed,device,ref,protocol)
    cal,test,prep=prepare_input(student,dataset,split,adapter)
    cfg=ref["parameters"]
    cls={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW}[cfg["optimizer_type"]]
    opt=cls(model.parameters(),lr=float(cfg["lr"]),weight_decay=float(cfg["weight_decay"]),
            eps=float(cfg["optimizer_eps"]),betas=tuple(cfg["optimizer_betas"]))
    opt.param_groups[0]["base_lr"]=float(cfg["lr"])
    gen=torch.Generator().manual_seed(seed+int(protocol["shuffle_seed_offset"]))
    orders=[torch.randperm(43,generator=gen) for _ in range(100)]
    labels=torch.as_tensor(split["y_cal"],dtype=torch.long)
    batch=int(cfg["batch_size"])
    print("TRAIN_CE",student,subject,seed,flush=True)
    for ep,order in enumerate(orders):
        model.train()
        for rows in order.split(batch):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                z=adapter.forward(model,cal[rows].to(device))[1]
            loss=F.cross_entropy(z,labels[rows].to(device),label_smoothing=float(cfg["label_smoothing"]))
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip_grad_norm"])
            if not torch.isfinite(norm): raise FloatingPointError("nonfinite gradient")
            opt.step()
        apply_cosine_lr(opt,ep+1,100)
    model.eval()
    with torch.no_grad():
        pred=torch.cat([adapter.forward(model,x.to(device))[1].argmax(-1).cpu() for x in test.split(batch)]).numpy()
    with np.load(Path(ref["path"]).with_name("predictions.npz"),allow_pickle=False) as z:
        key=student if student in z.files else "small"
        assert np.array_equal(z["uids"].astype(str),np.asarray(test_uids,dtype=str))
        history_differences=int(np.count_nonzero(pred!=z[key]))
    assert f.sha(Path(ref["path"]))==ref["evaluation_sha256"]
    layer=classifier(model,student)
    cache={}
    def before(_module,inputs):cache["input"]=inputs[0].detach()
    def after(_module,_inputs,output):cache["raw"]=output.detach()
    h1=layer.register_forward_pre_hook(before)
    h2=layer.register_forward_hook(after)
    native=[];features=[];max_error=0.
    try:
        with torch.no_grad():
            for i,v in enumerate(variants(split["x_cal_raw"])):
                x=cal if i==0 else prepare_input(student,dataset,dict(split,x_test_raw=v),adapter)[1]
                n_parts=[];f_parts=[]
                for chunk in x.split(batch):
                    cache.clear()
                    adapter.forward(model,chunk.to(device))
                    h=cache["input"];raw=cache["raw"]
                    nc=native_contributions(student,model,h)
                    max_error=max(max_error,check_native(nc,raw))
                    n_parts.append((nc[:,0]-nc[:,1]).cpu())
                    f_parts.append(shared_features(student,model,h).cpu())
                native.append(torch.cat(n_parts))
                features.append(torch.cat(f_parts))
    finally:
        h1.remove();h2.remove()
    assert len(native)==9 and len(features)==9
    fit=fit_shared_projection(features[0],split["y_cal"])
    shared=[]
    for feat in features:
        score=shared_projection(fit,feat)
        shared.append(score[:,0]-score[:,1])
    native=torch.stack(native).numpy().astype(np.float32)
    shared=torch.stack(shared).numpy().astype(np.float32)
    assert native.shape==shared.shape==(9,43,4)
    assert np.isfinite(native).all() and np.isfinite(shared).all()
    # Student responses are complete before opening any saved teacher responses.
    print("STUDENT_RESPONSES_READY",student,subject,seed,flush=True)
    base=OUT/"students"/student/f"s{subject}_seed{seed}"
    base.parent.mkdir(parents=True,exist_ok=True)
    assert not base.with_suffix(".npz").exists()
    scaler,probe=fit
    np.savez_compressed(base.with_suffix(".npz"),student_native=native,student_shared=shared,
        uids=np.asarray(uids,dtype=str),y=np.asarray(split["y_cal"],dtype=np.int64),
        variant_names=np.asarray(VARIANT_NAMES,dtype=str),scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,probe_coef=probe.coef_,probe_intercept=probe.intercept_)
    wp=WEIGHTS/student/f"s{subject}_seed{seed}.pt"
    wp.parent.mkdir(parents=True,exist_ok=True)
    assert not wp.exists()
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},wp)
    f.write_json(base.with_suffix(".json"),dict(status="PASS",student=student,subject=subject,seed=seed,
        reference_path=ref["path"],reference_sha256=ref["evaluation_sha256"],
        source_manifest_sha256=source.source_manifest_sha256,train_uid_sha256=f.uid_hash(uids),
        test_uid_sha256=f.uid_hash(test_uids),initial=trace,preprocessing=prep,
        native_max_margin_error=max_error,history_prediction_exact=(history_differences==0),
        history_prediction_differences=history_differences,history_test_count=len(pred),
        output_sha256=f.sha(base.with_suffix(".npz")),weights=str(wp)))
    for teacher in TEACHERS:
        old=PRIOR/f"{teacher}_{student}"/f"s{subject}_seed{seed}.npz"
        old_identity=__import__("json").loads(old.with_suffix(".json").read_text())["identity"]
        assert old_identity["initial"][student]["initial_model_sha256"]==trace["initial_model_sha256"]
        assert old_identity["preprocessing"][student]==prep
        with np.load(old,allow_pickle=False) as z:
            assert np.array_equal(z["uids"],np.asarray(uids,dtype=str))
            assert np.array_equal(z["y"],split["y_cal"])
            assert np.array_equal(z["variant_names"],np.asarray(VARIANT_NAMES,dtype=str))
            teacher_response=z["teacher"]
        target=OUT/"folds"/f"{teacher}_{student}"/f"s{subject}_seed{seed}.npz"
        target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists()
        np.savez_compressed(target,teacher=teacher_response,student_native=native,student_shared=shared,
            uids=np.asarray(uids,dtype=str),y=np.asarray(split["y_cal"],dtype=np.int64),
            variant_names=np.asarray(VARIANT_NAMES,dtype=str),subject=np.array(subject),seed=np.array(seed),
            teacher_name=np.array(teacher),student_name=np.array(student))
        f.write_json(target.with_suffix(".json"),dict(status="PASS",student_identity=str(base.with_suffix(".json")),
            student_sha256=f.sha(base.with_suffix(".npz")),teacher_source=str(old),teacher_source_sha256=f.sha(old),
            output_sha256=f.sha(target)))
    print("PASS_CE",student,subject,seed,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--student",required=True);a.add_argument("--subject",type=int,required=True)
    a.add_argument("--seed",type=int,required=True);a.add_argument("--gpu",type=int,required=True)
    x=a.parse_args()
    run(x.student,x.subject,x.seed,x.gpu)
