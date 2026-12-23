"""Independent preprocessing audit for temporal sensitivity, calibration only."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse
from pathlib import Path
import numpy as np
import torch
from experiments.bidir import fixed_fewshot as f, wcc_final_protocol as p
from experiments.bidir.ce_rng_replay import adapter as make_adapter
from experiments.bidir.wcc_final_preprocessing import prepare_input
from experiments.bidir.temporal_sensitivity_inputs import variants, VARIANT_NAMES

OUT = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1")
HISTORY = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1/runs")

def comparable(details):
    # Test data and cache manifest identify the substituted test input, so these
    # fields legitimately change when calibration is passed as the test input.
    return {k:v for k,v in details.items() if not k.startswith("test_")
            and k not in ("cache_manifest", "cache_manifest_sha256")}

def audit(subject, seed):
    protocol = p.read(p.ROOT / "frozen.json")["protocol"]
    _, split, uid, _ = f.data_for("BNCI2014001",subject,seed,protocol)
    raw = split["x_cal_raw"]
    assert raw.shape[-1] == 1000 and len(uid) == len(raw) == 43
    vv = variants(raw)
    assert np.array_equal(vv[0],raw)
    split0 = dict(split,x_test_raw=raw)
    results = []
    for name in (*p.TEACHERS,*p.STUDENTS):
        a = make_adapter(name,"BNCI2014001",raw.shape[1],torch.device("cpu"))
        cal, test, info = prepare_input(name,"BNCI2014001",split0,a)
        assert torch.equal(cal,test), (name,"clean-as-test differs")
        pair = name+"_ifnet" if name in p.TEACHERS else "mirepnet_"+name
        old = p.read(HISTORY / pair / "BNCI2014001" / f"s{subject}_seed{seed}" / "P" / "resolved_identity.json")
        old_info = old["preprocessing"][name]
        assert comparable(info) == comparable(old_info), (name,comparable(info),comparable(old_info))
        del test
        deviations = []
        for variant, raw_v in zip(VARIANT_NAMES[1:],vv[1:]):
            cal_v, test_v, info_v = prepare_input(name,"BNCI2014001",dict(split0,x_test_raw=raw_v),a)
            assert torch.equal(cal,cal_v), (name,variant,"calibration changed")
            assert info_v.get("ea_sha256") == info.get("ea_sha256"), (name,variant,"EA changed")
            assert torch.isfinite(test_v).all(), (name,variant,"nonfinite")
            assert not torch.equal(test_v,cal), (name,variant,"perturbation vanished")
            deviations.append(dict(variant=variant,
                relative_rms=float((test_v-cal).double().square().mean().sqrt() /
                    cal.double().square().mean().sqrt().clamp_min(1e-15)),
                input_sha256=f.array_sha(test_v.numpy())))
        results.append(dict(model=name,clean_sha256=f.array_sha(cal.numpy()),
            historical_preprocessing_equal=True,ea_sha256=info.get("ea_sha256"),
            shape=list(cal.shape),deviations=deviations))
        print("PASS",subject,seed,name,flush=True)
    return dict(subject=subject,seed=seed,uid_sha256=f.uid_hash(uid),models=results)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--all",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    assert os.getpriority(os.PRIO_PROCESS,0)>=10
    groups=[(s,z) for s in range(9) for z in (666,667,668)] if args.all else [(0,666)]
    out=[]
    dest=OUT/("input_audit_all.json" if args.all else "input_audit_pilot.json")
    assert not dest.exists()
    for subject,seed in groups:
        out.append(audit(subject,seed))
        f.write_json(dest,dict(status="running" if len(out)<len(groups) else "PASS",folds=out))
    print("AUDIT_PASS",len(out),flush=True)

if __name__=="__main__":
    main()
