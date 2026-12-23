"""Summarize native-head two-head experiments with subject-paired intervals."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.bidir.run_mi_two_head_backbone_20261217 import ROOT,GROUPS,SEEDS,phys,old,glob,target
OUT=Path("results/mi_two_head_backbone_20261217")
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(x):
    a=np.asarray(x,dtype=float);assert len(a)==9
    mu=float(a.mean());h=float(t.ppf(.975,8)*a.std(ddof=1)/3)
    loo=(a.sum()-a)/8
    return dict(mean=mu,lo=mu-h,hi=mu+h,pos=int((a>1e-9).sum()),flat=int((abs(a)<=1e-9).sum()),neg=int((a< -1e-9).sum()),loo_min=float(loo.min()),loo_max=float(loo.max()))
def main():
    import torch
    torch.set_num_threads(1)
    frozen=glob.load_frozen()
    OUT.mkdir(parents=True,exist_ok=True);rows=[];grads=[];secs=[]
    for sub in range(1,10):
      for seed in SEEDS:
        folder=ROOT/f"s{sub}_seed{seed}"
        complete=json.loads((folder/"complete.json").read_text())
        assert all(phys.sha(folder/n)==h for n,h in complete.items())
        rec=json.loads((folder/"audit.json").read_text())
        inp=old.inner_split(frozen,sub,seed)
        tt,tv,jv,source=target(sub,seed,inp,torch.device("cpu"))
        assert source["target_sha256"]==rec["source"]["target_sha256"]
        teacher_den=float(np.sum((tv-tt.numpy().mean(0))**2))
        with np.load(folder/"predictions.npz",allow_pickle=False) as z:
          y=z["y"];assert len(y)==14
          for s in old.STUDENTS:
            base=z[s+"_A_logits"].argmax(1)
            for g in GROUPS:
                a=rec["groups"][s][g];pred=z[s+"_"+g+"_logits"].argmax(1)
                ba=old.metric(y,z[s+"_"+g+"_logits"])["balanced_accuracy_percent"]
                assert abs(ba-a["BA"])<1e-9
                if g!="A":
                    sig=z[s+"_"+g+"_signal"].astype(np.float64)
                    ts=phys.scores(y,tv,sig);js=phys.scores(y,jv,sig)
                    a.update(teacher_Q=ts["Q"],teacher_R2=1-float(np.sum((sig-tv)**2))/teacher_den,
                             true_Q=js["Q"],true_R2=js["R2"],teacher_MSE=float(np.mean((sig-tv)**2)))
                tr=a["trace"]
                assert tr["warm_state_sha256"]==rec["groups"][s]["A"]["trace"]["warm_state_sha256"]
                assert tr["stream_end"]==rec["groups"][s]["A"]["trace"]["stream_end"]
                rows.append(dict(subject=sub,seed=seed,student=s,group=g,BA=ba,
                    flips=int((pred!=base).sum()),corrected=int(((pred==y)&(base!=y)).sum()),
                    worsened=int(((pred!=y)&(base==y)).sum()),
                    teacher_Q=a["teacher_Q"] if g!="A" else np.nan,teacher_R2=a["teacher_R2"] if g!="A" else np.nan,
                    true_Q=a["true_Q"] if g!="A" else np.nan,true_R2=a["true_R2"] if g!="A" else np.nan,
                    teacher_MSE=a["teacher_MSE"] if g!="A" else np.nan,seconds=tr["train_seconds"]))
                secs.append(tr["train_seconds"])
                if tr["gradient"] is not None:grads.append(dict(subject=sub,seed=seed,student=s,group=g,**tr["gradient"]))
    assert len(rows)==324
    write("folds.csv",rows)
    if grads:write("gradient_audit.csv",grads)
    metrics=("BA","flips","corrected","worsened","teacher_Q","teacher_R2","true_Q","true_R2","teacher_MSE","seconds")
    subj=[]
    for s in old.STUDENTS:
      for g in GROUPS:
       for sub in range(1,10):
        r=[x for x in rows if x["student"]==s and x["group"]==g and x["subject"]==sub];assert len(r)==3
        subj.append(dict(student=s,group=g,subject=sub,**{k:float(np.mean([x[k] for x in r])) for k in metrics}))
    write("subject_values.csv",subj)
    def vals(s,g,k):
        return np.array([np.mean([x[k] for x in subj if x["subject"]==sub and x["group"]==g and (s=="all_students" or x["student"]==s)]) for sub in range(1,10)])
    summary=[]
    for s in old.STUDENTS+("all_students",):
      for g in GROUPS:
        summary.append(dict(student=s,group=g,**{k:float(vals(s,g,k).mean()) for k in metrics}))
    write("summary.csv",summary)
    pairs=[];seeds=[]
    for s in old.STUDENTS+("all_students",):
      for a,b in (("T","A"),("T_CE","A"),("T_CE","T"),("T_CE","Y"),("Y","A"),("T","Y")):
        pairs.append(dict(student=s,contrast=a+"-"+b,**stat(vals(s,a,"BA")-vals(s,b,"BA"))))
        for seed in SEEDS:
            def seedmean(g):
                return np.array([np.mean([r["BA"] for r in rows if r["subject"]==sub and r["seed"]==seed and r["group"]==g and (s=="all_students" or r["student"]==s)]) for sub in range(1,10)])
            seeds.append(dict(student=s,contrast=a+"-"+b,seed=seed,**stat(seedmean(a)-seedmean(b))))
    write("paired_contrasts.csv",pairs);write("seed_contrasts.csv",seeds)
    audit=dict(scope="BNCI2014001 calibration 29/14, 9 subjects × 3 seeds × 3 students × 4 groups",
               completed=324,checks="All fold completion hashes, native A logits and RNG parity, shared first 5 epochs state hashes, remove-head output parity checked in workers",
               inference="native student classifier only",gradient_audits=len(grads),signal_metrics="All trained signal outputs recomputed in float64 from saved predictions; original 1e-10 pairwise/centering identity retained",
               losses="A native CE; T CE + .1*ramp*MSE; T_CE CE + .1*ramp*(MSE + .1*signal CE); Y CE + .1*ramp*.1*signal CE",
               interval="paired t interval across 9 subject means, seeds averaged within subject; overall also averages 3 students",
               seconds_total=sum(secs),external_artifacts=str(ROOT))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    lines=["# Two-head backbone experiment","","BNCI2014001 calibration only. Nine subjects, three seeds, 29 training and 14 validation trials. Native classifier logits alone determine balanced accuracy. Frozen MIRepNet supplies training-only leave-one-out J targets. The signal head updates the shared backbone. No outer test is used.","","| Student | A BA | T BA | T+CE BA | Y BA |","|---|---:|---:|---:|---:|"]
    for s in old.STUDENTS+("all_students",):
        lines.append("| "+s+" | "+" | ".join(f'{vals(s,g,"BA").mean():.2f}' for g in GROUPS)+" |")
    lines+=["","## Paired differences","","Differences are percentage points. Intervals are descriptive paired 95% t intervals across nine subjects after averaging seeds. Direction counts are positive / flat / negative.","","| Student | Contrast | Difference [95% CI] | +/0/− | Leave-one-subject-out mean range |","|---|---|---:|---:|---:|"]
    for r in pairs:
        lines.append(f'| {r["student"]} | {r["contrast"]} | {r["mean"]:+.2f} [{r["lo"]:+.2f}, {r["hi"]:+.2f}] | {r["pos"]}/{r["flat"]}/{r["neg"]} | [{r["loo_min"]:+.2f}, {r["loo_max"]:+.2f}] |')
    lines+=["","## Training and checks","","A uses native CE. T adds teacher J MSE. T+CE adds 0.1 times the signal-head class CE to the same MSE. Y uses signal-head class CE alone with the same 0.1 coefficient. Each auxiliary term is multiplied by 0.1 and a ramp of zero in epochs 1–5, increasing to one in epoch 10. The native optimizer and cosine schedule are unchanged. The signal and auxiliary class layers use a separate AdamW optimizer at 0.001. Original classification heads are retained.","","All A logits reproduce retained native results to 1e-5. Each group has the same first-five-epoch state and final random stream. Removing the signal hook preserves native outputs. Gradient routing and norms are audited in the pilot. Signal metrics for A are undefined because its signal head is untrained. Signal metrics are uniformly recomputed in float64 from saved outputs; changed predictions are descriptive validation diagnostics. See CSV files for subject and seed differences."]
    replay=ROOT/"gradient_replay"
    if (replay/"audit.json").exists():
        import shutil
        rr=json.loads((replay/"audit.json").read_text())
        with (replay/"snapshots.csv").open() as f: snapshots=list(csv.DictReader(f))
        assert rr["snapshots"]==len(snapshots)==18
        shutil.copyfile(replay/"snapshots.csv",OUT/"gradient_snapshots.csv")
        audit["gradient_replay"]=rr
        (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
        lines+=["","## Gradient replay","","For subject 1, seed 666, the first minibatch at epochs 10, 50 and 100 was replayed. All six runs reproduced native logits and signal outputs to 1e-5. Ratios are weighted auxiliary to native CE backbone gradient norms before clipping. These are individual snapshots and do not represent all subjects or batches.","","| Student | Group | Epoch | Main norm | Auxiliary norm | Ratio |","|---|---|---:|---:|---:|---:|"]
        for r in snapshots:
            lines.append(f'| {r["student"]} | {r["group"]} | {r["epoch"]} | {float(r["main_backbone_norm"]):.5g} | {float(r["aux_backbone_norm"]):.5g} | {float(r["weighted_aux_to_main_ratio"]):.5g} |')
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("SUMMARY_COMPLETE",len(rows),len(grads),flush=True)
if __name__=="__main__":main()

