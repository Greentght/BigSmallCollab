"""Resume WCC strength runs with independently checked fp32 guard exceptions."""
import sys
from pathlib import Path
from experiments.bidir import run_wcc_csp_strength_v1 as base
import torch
from torch.nn import functional as F
import math

GUARD = 4e-6
stats = {}
original_write = base.f.write_json
original_run = base._run_student_for_spec


def checked_loss(crit,tm,sm,y,prob,arm,win_perm,trial_perm,compute_diagnostics=False):
    s4=F.adaptive_avg_pool1d(sm,crit.target_steps)
    t4=F.adaptive_avg_pool1d(tm.detach(),crit.target_steps)
    p1=F.softmax(t4,1)
    ent=-(p1*p1.clamp_min(1e-12).log()).sum(1)
    g=(1-ent/math.log(s4.shape[1])).clamp(0,1)
    a=(t4.argmax(1)==y[:,None]).to(g.dtype)
    chance=1/s4.shape[1]
    r=((prob-chance).clamp_min(0)/(1-chance)).clamp(0,1)
    if arm=="R": r=r.gather(1,win_perm)
    alpha=base.STRENGTH[arm]
    c=g*(1+a)
    csum=c.sum(1,keepdim=True)
    gs=g.sum(1,keepdim=True)
    c=torch.where(csum>0,c/csum.clamp_min(1e-30)*gs,torch.zeros_like(c))
    if arm=="N":
        h=g*(1+alpha*a*r)
        hs=h.sum(1,keepdim=True)
        new=torch.where(hs>0,h/hs.clamp_min(1e-30)*gs,torch.zeros_like(h))
    elif arm in ("O","P","Q","R"):
        h=g*(1+alpha*r)*a
        hs=h.sum(1,keepdim=True)
        cm=(c*a).sum(1,keepdim=True)
        correct=torch.where(hs>0,h/hs.clamp_min(1e-30)*cm,torch.zeros_like(h))
        new=correct+c*(1-a)
    else: raise ValueError(arm)
    total_err=(new.sum(1,keepdim=True)-gs).abs().max()
    correct_err=((new*a).sum(1)-(c*a).sum(1)).abs().max()
    incorrect_err=((new*(1-a)).sum(1)-(c*(1-a)).sum(1)).abs().max()
    if not torch.isfinite(new).all() or (new<0).any():
        raise ValueError("Nonfinite or negative weight")
    te,ce,ie=map(float,(total_err,correct_err,incorrect_err))
    stats["batches"]+=1
    stats["max_total_error"]=max(stats["max_total_error"],te)
    stats["max_correct_error"]=max(stats["max_correct_error"],ce)
    stats["max_incorrect_error"]=max(stats["max_incorrect_error"],ie)
    if te>1e-6 or (arm!="N" and max(ce,ie)>1e-6):
        # Independent float64 reference from the same detached g, a and r.
        gd,ad,rd=g.double(),a.double(),r.double()
        gd_sum=gd.sum(1,keepdim=True)
        cd=gd*(1+ad)
        cd=torch.where(cd.sum(1,keepdim=True)>0,cd/cd.sum(1,keepdim=True).clamp_min(1e-30)*gd_sum,torch.zeros_like(cd))
        if arm=="N":
            hd=gd*(1+alpha*ad*rd)
            nd=torch.where(hd.sum(1,keepdim=True)>0,hd/hd.sum(1,keepdim=True).clamp_min(1e-30)*gd_sum,torch.zeros_like(hd))
        else:
            hd=gd*(1+alpha*rd)*ad
            nd=torch.where(hd.sum(1,keepdim=True)>0,hd/hd.sum(1,keepdim=True).clamp_min(1e-30)*(cd*ad).sum(1,keepdim=True),torch.zeros_like(hd))+cd*(1-ad)
        ref_mass=float((nd.sum(1,keepdim=True)-gd_sum).abs().max())
        if arm!="N":
            ref_mass=max(ref_mass,float(((nd*ad).sum(1)-(cd*ad).sum(1)).abs().max()),float(((nd*(1-ad)).sum(1)-(cd*(1-ad)).sum(1)).abs().max()))
        ref_diff=float((new.double()-nd).abs().max())
        if not torch.isfinite(nd).all() or (nd<0).any() or ref_mass>1e-12 or ref_diff>GUARD or te>GUARD or (arm!="N" and max(ce,ie)>GUARD):
            raise ValueError(f"Weight precision check failed: {te=} {ce=} {ie=} {ref_mass=} {ref_diff=}")
        stats["hits"]+=1
        stats["max_float64_mass_error"]=max(stats["max_float64_mass_error"],ref_mass)
        stats["max_float32_reference_error"]=max(stats["max_float32_reference_error"],ref_diff)
        if len(stats["first_hits"])<5: stats["first_hits"].append(dict(total=te,correct=ce,incorrect=ie,float64_mass=ref_mass,reference_diff=ref_diff))
    temp=crit.temperature
    bins=F.kl_div(F.log_softmax(s4/temp,1),F.softmax(t4/temp,1),reduction="none").sum(1)*temp**2
    loss=(new*bins).sum()/(g.sum()+1e-8)
    if not compute_diagnostics:return loss,{}
    return loss,dict(original_weight_sum=float(g.sum()),new_weight_sum=float(new.sum()),
        total_mass_max_abs_error=te,correct_mass_max_abs_error=ce,incorrect_mass_max_abs_error=ie,
        changed_fraction=float(((new-c).abs().sum(1)>1e-7).float().mean()),
        zero_total_trials=int((gs==0).sum()),source_g_hash=base.f.array_sha(g.detach().cpu().numpy()))


def run_with_stats(*args,**kwargs):
    stats.clear()
    stats.update(batches=0,hits=0,max_total_error=0.,max_correct_error=0.,max_incorrect_error=0.,
                 max_float64_mass_error=0.,max_float32_reference_error=0.,first_hits=[])
    return original_run(*args,**kwargs)


def write_with_provenance(path,obj):
    if Path(path).name=="resolved_identity.json":
        obj["numerical_guard_patch"]=dict(path=str(Path(__file__).resolve()),sha256=base.f.sha(__file__),guard=GUARD)
    if Path(path).name=="training.json":
        obj["guard_precision_audit"]=dict(stats,guard=GUARD)
        w=obj["weight_audit"]
        w["max_total_mass_error"]=stats["max_total_error"]
        w["max_correct_mass_error"]=stats["max_correct_error"]
        w["max_incorrect_mass_error"]=stats["max_incorrect_error"]
    return original_write(path,obj)


if __name__=="__main__":
    import argparse
    if sys.argv[1:]==["--selftest"]:
        from collab.window_class_cam_kd import WindowClassCAMKDLoss
        torch.manual_seed(777)
        tm=torch.randn(128,3,4); sm=torch.randn(128,3,9,requires_grad=True)
        y=torch.arange(128)%3; prob=torch.rand(128,4)
        wp=torch.tensor([[1,2,3,0]]*len(y))
        crit=WindowClassCAMKDLoss(temperature=4.,target_steps=4,use_entropy_gate=True)
        for arm in base.ARMS:
            stats.clear()
            stats.update(batches=0,hits=0,max_total_error=0.,max_correct_error=0.,max_incorrect_error=0.,max_float64_mass_error=0.,max_float32_reference_error=0.,first_hits=[])
            loss,_=checked_loss(crit,tm,sm,y,prob,arm,wp,None)
            ref,_=base.weighted_loss(crit,tm,sm,y,prob,arm,wp,None)
            assert torch.equal(loss,ref)
            assert torch.equal(torch.autograd.grad(loss,sm,retain_graph=True)[0],torch.autograd.grad(ref,sm,retain_graph=True)[0])
        print("RESUME_PRECISION_SELFTEST_PASS",flush=True)
        sys.exit(0)
    ap=argparse.ArgumentParser()
    for k in ("teacher","dataset"):ap.add_argument("--"+k)
    for k in ("subject","seed","gpu"):ap.add_argument("--"+k,type=int)
    ap.add_argument("--pilot",action="store_true")
    args=ap.parse_args()
    base.weighted_loss=checked_loss
    base._run_student_for_spec=run_with_stats
    base.f.write_json=write_with_provenance
    base.run_group(args.teacher,args.dataset,args.subject,args.seed,args.gpu,args.pilot)
