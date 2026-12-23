"""Calibration-only logit scaling for use at a model's final evaluation."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def as_numpy(value):
    if hasattr(value,"detach"):value=value.detach().cpu().numpy()
    return np.asarray(value,dtype=np.float64)

def array_sha(value):
    value=np.ascontiguousarray(value)
    h=hashlib.sha256()
    h.update(str(value.dtype).encode());h.update(str(value.shape).encode());h.update(value.tobytes())
    return h.hexdigest()

def fit_scale(main_cal,aux_cal):
    main=as_numpy(main_cal);aux=as_numpy(aux_cal)
    if main.ndim!=2 or main.shape!=aux.shape or not main.size:
        raise ValueError("Expected matching nonempty [trials, classes] calibration logits")
    if not np.isfinite(main).all() or not np.isfinite(aux).all():
        raise ValueError("Nonfinite calibration logits")
    sm=float(main.std(dtype=np.float64));sa=float(aux.std(dtype=np.float64))
    if not np.isfinite(sm) or not np.isfinite(sa) or sm<=1e-12 or sa<=1e-12:
        raise ValueError("Degenerate calibration scale")
    scale=sm/sa
    if not np.isfinite(scale) or scale<=0:raise ValueError("Invalid scale direction")
    return dict(main_std=sm,aux_std=sa,scale=scale,ddof=0,axis="all calibration trials and classes",
        n_trials=len(main),n_classes=main.shape[1],main_sha=array_sha(main),aux_sha=array_sha(aux))

def fuse(main,aux,statistics,alpha=.5):
    if not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError("Invalid alpha")
    main=as_numpy(main);aux=as_numpy(aux);scale=float(statistics["scale"])
    if main.ndim!=2 or main.shape!=aux.shape or main.shape[1]!=statistics["n_classes"]:
        raise ValueError("Invalid evaluation logits shape")
    if not np.isfinite(main).all() or not np.isfinite(aux).all() or not np.isfinite(scale) or scale<=0:
        raise ValueError("Invalid evaluation logits or scale")
    return (1-alpha)*main+alpha*scale*aux

def evaluate(predict,calibration_inputs,evaluation_inputs,alpha=.5):
    """Call with a deterministic eval-mode predictor returning (main, aux)."""
    main_cal,aux_cal=predict(calibration_inputs)
    statistics=fit_scale(main_cal,aux_cal)
    main,aux=predict(evaluation_inputs)
    return fuse(main,aux,statistics,alpha),statistics

def main():
    from experiments.storage import require_external_output
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--alpha",type=float,default=.5)
    args=p.parse_args()
    dest=require_external_output(args.output)
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(args.input,allow_pickle=False) as data:
        stats=fit_scale(data["main_cal"],data["aux_cal"])
        logits=fuse(data["main_test"],data["aux_test"],stats,args.alpha)
    np.savez_compressed(dest/"fusion.npz",logits=logits)
    (dest/"scale.json").write_text(json.dumps(dict(alpha=args.alpha,**stats),indent=2)+"\n")

if __name__=="__main__":main()

