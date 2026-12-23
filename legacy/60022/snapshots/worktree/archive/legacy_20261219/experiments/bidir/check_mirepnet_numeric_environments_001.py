import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import sys, subprocess, json
from pathlib import Path
import numpy as np
import scipy
from data.preproc import bandpass
from experiments.distill.run_fewshot_structure_kd import _fit_ea,_apply_ea
from models.mirepnet.adapter import MIRepNetAdapter
out=Path("/data1/llx/BigSmallcollab/results/bidir/mi_evidence_interventions_001_3seed_v1/inputs/numeric_synthetic")
out.mkdir(parents=True,exist_ok=True)
def run(label):
    rng=np.random.default_rng(72819)
    mix=rng.normal(size=(22,22))/np.sqrt(22)
    x=np.einsum("ij,njt->nit",mix,rng.normal(size=(43,22,1000))).astype(np.float64)
    filt=bandpass(x,250,8,30)
    f=filt.astype(np.float32)
    ea=_fit_ea(f[:29])
    whiten=_apply_ea(f,ea)
    a=MIRepNetAdapter(device="cpu",dataset_name="BNCI2014001",in_channels=45,samples=1000,skip_preprocess=True)
    padded=a._pad(whiten,a._template,a._src_channels["BNCI2014001"]).astype(np.float32)
    np.savez(out/(label+".npz"),filter64=filt,filter32=f,ea=ea,whiten=whiten,padded=padded)
    print(label, np.__version__,scipy.__version__,flush=True)
if len(sys.argv)>1:
    run(sys.argv[1])
else:
    run("labram")
    subprocess.run(["/home/lixinli/anaconda3/envs/mirepnet/bin/python","-B",__file__,"mirepnet"],check=True)
    with np.load(out/"labram.npz") as a,np.load(out/"mirepnet.npz") as b:
        for k in a.files:
            x,y=a[k],b[k]
            print(k,"maxabs",float(np.max(np.abs(x-y))),"relative_rms",float(np.linalg.norm(x-y)/np.linalg.norm(y)),flush=True)
