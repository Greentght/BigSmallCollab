"""Compare IFNet preprocessing under two installed scientific Python environments."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):os.environ[k]="1"
import io,json,subprocess
from pathlib import Path
import numpy as np
import scipy
from models.ifnet.ifnet import apply_filter_bank
from experiments.bidir import fixed_fewshot as f
OUT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_ce_temporal_sensitivity_v2")
ALT="/home/lixinli/anaconda3/envs/mirepnet/bin/python"
CODE="""import sys,io,numpy as np,scipy
from scipy.signal import butter,filtfilt
x=np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False).astype(np.float64)
out=[]
for low,high in ((4,16),(16,40)):
    b,a=butter(5,[low/125.,high/125.],btype='band')
    out.append(filtfilt(b,a,x,axis=2).astype(np.float32))
buf=io.BytesIO();np.save(buf,np.concatenate(out,axis=1),allow_pickle=False);sys.stdout.buffer.write(buf.getvalue())
"""
result=[]
for subject,seed in ((0,666),(1,666),(1,667),(2,666)):
    _,split,uid,_=f.data_for("BNCI2014001",subject,seed,f.load_protocol())
    raw=split["x_cal_raw"]
    buf=io.BytesIO();np.save(buf,raw,allow_pickle=False)
    proc=subprocess.run([ALT,"-B","-c",CODE],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if proc.returncode: raise RuntimeError(proc.stderr.decode(errors="replace"))
    other=np.load(io.BytesIO(proc.stdout),allow_pickle=False)
    current=apply_filter_bank(np.asarray(raw,dtype=np.float64),fs=250)
    delta=np.abs(current.astype(np.float64)-other)
    result.append(dict(subject=subject,seed=seed,max_abs=float(delta.max()),mean_abs=float(delta.mean()),
        rms=float(np.sqrt(np.mean(delta**2))),relative_rms=float(np.sqrt(np.mean(delta**2))/np.sqrt(np.mean(current.astype(np.float64)**2)))))
versions=subprocess.check_output([ALT,"-B","-c","import numpy,scipy;print(numpy.__version__,scipy.__version__)"],text=True).strip()
(OUT/"ifnet_filter_runtime_audit.json").write_text(json.dumps(dict(
    current_versions=[np.__version__,scipy.__version__],alternate_versions=versions,results=result,
    limitation="Historical runtime versions and filtered arrays not retained; comparison does not identify the historical runtime."),indent=2))
print("FILTER_RUNTIME_AUDIT_PASS",flush=True)
