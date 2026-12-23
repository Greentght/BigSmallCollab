"""Reconstruct one frozen MIRepNet fold and process in its retained numerical environment."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import sys, json, tempfile, subprocess
from pathlib import Path
import numpy as np
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/mi_evidence_interventions_001_3seed_v1/inputs")
DEST=ROOT.parent/"input_revisions"/"s2_seed666_mirepnet_native_v1"
NATIVE="/home/lixinli/anaconda3/envs/mirepnet/bin/python"

def native(tmp):
    import scipy
    from data.preproc import bandpass
    from experiments.distill.run_fewshot_structure_kd import _fit_ea,_apply_ea
    from models.mirepnet.adapter import MIRepNetAdapter
    with np.load(tmp/"raw.npz",allow_pickle=False) as z:
        train=z["train"];val=z["val"];main=z["main"];matched=z["matched"]
    a=MIRepNetAdapter(device="cpu",dataset_name="BNCI2014001",in_channels=45,samples=1000,skip_preprocess=True)
    def filt(x):return bandpass(x.astype(np.float64),250,8,30).astype(np.float32)
    ft=filt(train);ea=_fit_ea(ft)
    def trans(x):
        zz=_apply_ea(filt(x),ea)
        return a._pad(zz,a._template,a._src_channels["BNCI2014001"]).astype(np.float32)
    tr=a._pad(_apply_ea(ft,ea),a._template,a._src_channels["BNCI2014001"]).astype(np.float32)
    va=trans(val)
    zero=trans(val.copy())
    if not np.array_equal(va,zero):raise ValueError("zero parity")
    def many(x):
        shape=x.shape[:2];flat=x.reshape(-1,22,1000)
        out=np.concatenate([trans(flat[i:i+32]) for i in range(0,len(flat),32)],axis=0)
        return out.reshape(shape+out.shape[1:])
    ma=many(main);mt=many(matched)
    if not np.array_equal(ma[:,0],va):raise ValueError("main clean parity")
    np.savez(tmp/"processed.npz",train=tr,val=va,zero=zero,main=ma,matched=mt,ea=ea)
    (tmp/"native_versions.json").write_text(json.dumps(dict(numpy=np.__version__,scipy=scipy.__version__)))
    print("NATIVE_DONE",tr.shape,va.shape,ma.shape,mt.shape,flush=True)

if len(sys.argv)>1 and sys.argv[1]=="--native":
    native(Path(sys.argv[2]));sys.exit()

from experiments.bidir import prepare_mi_evidence_interventions_001 as g
subject=2;seed=666;model="mirepnet"
old=ROOT/"folds"/"s2_seed666"
with np.load(old/(model+".npz"),allow_pickle=False) as z:
    prior={k:z[k].copy() for k in z.files}
main_rows=[r for r in g.read_csv(old/"dose_meta.csv") if r["model"]==model]
match_rows=[r for r in g.read_csv(old/"matched_dose_meta.csv") if r["model"]==model]
zero_rows=[r for r in g.read_csv(old/"zero_path_audit.csv") if r["model"]==model]
assert (len(main_rows),len(match_rows),len(zero_rows))==(784,392,392)
audit=json.loads((g.INDEX/"direct_index_audit.json").read_text())
assert g.sha_file(g.INDEX/"calibration_whitelist.csv")==audit["whitelist_sha256"]
white={r["uid"]:r for r in g.read_csv(g.INDEX/"calibration_whitelist.csv")}
tu=prior["train_uids"].astype(str).tolist();vu=prior["val_uids"].astype(str).tolist()
assert len(tu)==29 and len(vu)==14 and len(set(tu+vu))==43 and all(u in white for u in tu+vu)
xmap=np.load(g.SOURCE,mmap_mode="r",allow_pickle=False)
train=np.stack([g.load_raw(xmap,white,u)[0] for u in tu])
val=np.stack([g.load_raw(xmap,white,u)[0] for u in vu])
byuid={g.uid_sha(u):i for i,u in enumerate(vu)}
main=np.empty((14,57,22,1000),dtype=np.float64);main[:,0]=val
matched=np.empty((14,28,22,1000),dtype=np.float64)
def key(r):
    i=byuid[r["uid_sha256"]];op=r["operator"];v=int(r["repeat"]);side=r["side"]
    a,b,info=g.ops.make_pair(val[i],op,vu[i],v,g.DOSE_STRONG)
    return i,op,v,side,a if side=="A" else b
for r in main_rows:
    i,op,v,side,base=key(r);x=val[i];dose=float(r["dose"])
    if op=="S":
        wave=x+float(r["S_shared_k"])*(base-x)
    else:wave=base
    if dose==g.DOSE_WEAK:
        if op=="P":
            wa,wb,_=g.ops.make_pair(x,op,vu[i],v,g.source_r(x,wave)*.5)
            wave=wa if side=="A" else wb
        else:wave=x+.5*(wave-x)
    j=int(r["main_array_index"])
    assert g.arr_sha(wave)==r["source_wave_sha256"],f"main source mismatch {i} {op} {v} {side} {dose}"
    main[i,j]=wave
for r in match_rows:
    i,op,v,side,base=key(r);x=val[i]
    if op=="P":wave=g.phase_candidate(x,vu[i],v,float(r["phase_angle"]),side)
    else:wave=x+float(r["applied_scale"])*(base-x)
    j=int(r["matched_array_index"])
    assert g.arr_sha(wave)==r["source_wave_sha256"],f"matched source mismatch {i} {op} {v} {side}"
    matched[i,j]=wave
print("SOURCE_HASHES_PASS",len(main_rows),len(match_rows),flush=True)
DEST.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix="native_tmp_",dir=DEST) as t:
    tmp=Path(t)
    np.savez(tmp/"raw.npz",train=train,val=val,main=main,matched=matched)
    subprocess.run([NATIVE,"-B",str(Path(__file__).resolve()),"--native",str(tmp)],check=True)
    with np.load(tmp/"processed.npz",allow_pickle=False) as z:
        tr=z["train"];va=z["val"];zero=z["zero"];ma=z["main"];mt=z["matched"];ea=z["ea"]
    versions=json.loads((tmp/"native_versions.json").read_text())
    assert versions=={"numpy":"1.24.4","scipy":"1.11.4"},versions
    assert np.array_equal(va,zero) and np.array_equal(ma[:,0],va)
    mr=np.asarray([[g.effective_r(va[i],v) for v in ma[i]] for i in range(14)])
    tratio=np.asarray([[g.effective_r(va[i],v) for v in mt[i]] for i in range(14)])
    for r in main_rows:
        i=byuid[r["uid_sha256"]];j=int(r["main_array_index"])
        r["effective_input_r"]=float(mr[i,j]);r["processed_input_sha256"]=g.arr_sha(ma[i,j])
    paired={(r["uid_sha256"],r["operator"],r["config_id"],r["side"],r["dose"]):r for r in main_rows}
    for r in main_rows:
        other=paired[(r["uid_sha256"],r["operator"],r["config_id"],"B" if r["side"]=="A" else "A",r["dose"])]
        flags,flag=g.risk_flags(float(r["effective_input_r"]),float(other["effective_input_r"]))
        r["risk_reason"]=flags;r["dose_risk"]=flag
    maxerr=0.
    for r in match_rows:
        i=byuid[r["uid_sha256"]];j=int(r["matched_array_index"])
        e=float(tratio[i,j]);target=float(r["common_target"]);err=abs(e/target-1)
        maxerr=max(maxerr,err);assert err<=.05
        r["effective_input_r"]=e;r["match_error"]=err;r["processed_input_sha256"]=g.arr_sha(mt[i,j])
    pairmatch={(r["uid_sha256"],r["operator"],r["config_id"],r["side"]):r for r in match_rows}
    for r in match_rows:
        other=pairmatch[(r["uid_sha256"],r["operator"],r["config_id"],"B" if r["side"]=="A" else "A")]
        flags,flag=g.risk_flags(float(r["effective_input_r"]),float(other["effective_input_r"]))
        r["risk_reason"]=flags;r["dose_risk"]=flag
    for r in zero_rows:
        i=byuid[r["uid_sha256"]];r["processed_input_sha256"]=g.arr_sha(zero[i])
    prior.update(train_clean=tr,val_clean=va,val_zero=zero,val_main_inputs=ma,
       val_input_matched_inputs=mt,val_main_effective_ratio=mr,val_input_matched_effective_ratio=tratio,
       train_clean_sha256=np.asarray([g.arr_sha(v) for v in tr],dtype="U64"),
       val_clean_sha256=np.asarray([g.arr_sha(v) for v in va],dtype="U64"),
       val_zero_sha256=np.asarray([g.arr_sha(v) for v in zero],dtype="U64"),
       val_main_processed_input_sha256=np.asarray([[g.arr_sha(v) for v in row] for row in ma],dtype="U64"),
       val_input_matched_processed_input_sha256=np.asarray([[g.arr_sha(v) for v in row] for row in mt],dtype="U64"))
    outfile=DEST/"mirepnet.npz"
    assert not outfile.exists(),"refuse overwrite"
    np.savez_compressed(outfile,**prior)
    for name,rows in (("dose_meta.csv",main_rows),("matched_dose_meta.csv",match_rows),("zero_path_audit.csv",zero_rows)):
        g.write_csv(DEST/name,rows)
    report=dict(status="PASS",subject=subject,seed=seed,model=model,scope="inner_only",
      source_hashes_unchanged=True,zero_exact=True,main_clean_exact=True,
      native_versions=versions,native_ea_sha256=g.arr_sha(ea),max_matched_relative_error=maxerr,
      original_input_sha256=g.sha_file(old/"mirepnet.npz"),input_sha256=g.sha_file(outfile),
      metadata_sha256={n:g.sha_file(DEST/n) for n in ("dose_meta.csv","matched_dose_meta.csv","zero_path_audit.csv")},
      no_outer_test=True,no_model_forward=True,no_training=True)
    g.dump_json(DEST/"revision_manifest.json",report)
    print("REPAIR_PASS",json.dumps(report),flush=True)
