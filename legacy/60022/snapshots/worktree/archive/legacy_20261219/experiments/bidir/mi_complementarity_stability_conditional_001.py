"""固定模型对重复分歧的条件比例，重放原置换序列。"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import csv,json,hashlib
from pathlib import Path
import numpy as np
from experiments.bidir import mi_complementarity_stability_001 as m
from experiments.storage import require_external_output,require_report_output,RESULTS_ROOT
OUT=Path("results/mi_complementarity_stability_001_v1")
RAW=require_external_output(RESULTS_ROOT/"bidir/mi_complementarity_stability_001_v1/conditional_permutation_counts.csv")
def main():
    keys,labels,pats,repeated,ri=m.load()
    obs=m.calc(pats[ri[:,0]],pats[ri[:,1]]).sum(axis=0,dtype=np.int32)
    m.ck(tuple(obs[6:11])==(29,22,8,15,179),"观察四格")
    summary=[]
    with RAW.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["control","draw","large_large","small_small","large_small","small_large",
                         "both_disagree","first_disagree","same","reverse","then_tie","then_both_correct","then_both_wrong"])
        for mode,strict in (("strict",True),("relaxed",False)):
            groups=m.strata(keys,labels,pats,strict)
            null=m.run_null(pats,ri,groups,m.SEED if strict else np.random.SeedSequence([m.SEED,1]))
            z=null.sum(axis=1,dtype=np.int32)
            with (OUT/"main_and_directional.csv").open(newline="",encoding="utf-8") as sf:
                saved={(r["control"],r["metric"]):r for r in csv.DictReader(sf)}
            for j,name,denom in ((0,"fixed_H",486),(1,"cross_H",1944)):
                ref=saved[mode,name];summ=m.summary(int(obs[j]),z[:,j],denom)
                for field in ("observed","control_mean","control_q025","control_q975","p_upper","p_lower"):
                    m.ck(abs(float(ref[field])-summ[field])<1e-10,"原主表置换序列不一致 "+name+field)
            counts=z[:,6:10];both=counts.sum(axis=1);same=counts[:,:2].sum(axis=1);reverse=counts[:,2:].sum(axis=1)
            first=z[:,10];tie=z[:,11]+z[:,12]
            m.ck(np.array_equal(first,both+tie),"分母恒等式")
            for i in range(m.N):
                writer.writerow([mode,i+1,*map(int,counts[i]),int(both[i]),int(first[i]),int(same[i]),
                  int(reverse[i]),int(tie[i]),int(z[i,11]),int(z[i,12])])
            oboth=int(obs[6:10].sum());osame=int(obs[6:8].sum());orev=int(obs[8:10].sum())
            ofirst=int(obs[10]);otie=int(obs[11]+obs[12])
            metrics=[("both_disagree",oboth,both,None,None),
                     ("same_given_both_disagree",osame,same,both,oboth),
                     ("reverse_given_both_disagree",orev,reverse,both,oboth),
                     ("same_given_first_disagree",osame,same,first,ofirst),
                     ("reverse_given_first_disagree",orev,reverse,first,ofirst),
                     ("tie_given_first_disagree",otie,tie,first,ofirst)]
            for name,on,vals,den,od in metrics:
                if den is None:
                    x=vals.astype(float);observed=float(on);valid=np.ones(len(vals),dtype=bool)
                    upper=(int(np.sum(vals>=on))+1)/(len(vals)+1)
                else:
                    valid=den>0;x=100.*vals[valid].astype(float)/den[valid]
                    observed=100.*on/od
                    upper=(int(np.sum(vals[valid].astype(np.int64)*od>=on*den[valid].astype(np.int64)))+1)/(int(valid.sum())+1)
                summary.append(dict(control=mode,metric=name,unit="配对键数" if den is None else "百分比",
                  observed_numerator=on,observed_denominator="" if den is None else od,
                  observed=observed,control_mean=float(x.mean()),excess=observed-float(x.mean()),
                  control_q025=float(np.quantile(x,.025)),control_q975=float(np.quantile(x,.975)),
                  valid_draws=int(valid.sum()),p_upper_descriptive=upper))
    m.write_csv("conditional_transition_summary.csv",summary)
    p=require_report_output(OUT/"conditional_transition_provenance.json")
    p.write_text(json.dumps(dict(status="PASS",source_sha256=m.SHA,seed=m.SEED,
       strict="default_rng(20261216)",relaxed="SeedSequence([20261216,1])",draws=m.N,
       script_sha256=m.sha(Path(__file__)),main_script_sha256=m.sha(Path(m.__file__)),
       raw_external=str(RAW),raw_sha256=m.sha(RAW),
       note="条件比例仅描述；先按较小种子排列，同向为大到大或小到小。"),
       indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("CONDITIONAL_PASS",json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=="__main__":main()

