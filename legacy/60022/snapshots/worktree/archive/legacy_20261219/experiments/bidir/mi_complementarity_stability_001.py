"""校准内模型胜负方向稳定性分析。"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import csv,hashlib,itertools,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from experiments.storage import require_report_output

SRC=Path("results/mi_disagreement_eeg_001_3seed_v1/pairs.csv")
SHA="028e22255a7b548fd257936809b2a7b5adf7461d3688f64f78e797cf562d3506"
OUT=Path("results/mi_complementarity_stability_001_v1")
SEEDS=(666,667,668)
T=("cbramod","mirepnet","neurogpt")
S=("ifnet","eegnet","adfcnn")
N=50000
SEED=20261216
BATCH=500
NAMES=("fixed_H","cross_H","fixed_large_repeat","fixed_small_repeat","cross_large_repeat",
       "cross_small_repeat","large_large","small_small","large_small","small_large",
       "first_disagree","then_both_correct","then_both_wrong")
PAIRS=list(itertools.product(range(3),range(3,6)))
ADJ=np.array([[int(t!=u and s!=v) for u,v in PAIRS] for t,s in PAIRS],dtype=np.int16)
def ck(x,msg):
    if not x:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(name,rows):
    p=require_report_output(OUT/name);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load():
    ck(sha(SRC)==SHA,"源 SHA 不匹配")
    records={};seen=set();labels={};groups=Counter()
    with SRC.open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sub,seed,y=int(r["subject"]),int(r["seed"]),int(r["true_label"])
            uid=r["uid"];t=r["teacher"];s=r["student"]
            ck(sub in range(1,10) and seed in SEEDS and y in (0,1) and t in T and s in S and uid,"身份")
            key=(sub,seed,uid);pair=key+(t,s)
            ck(pair not in seen,"重复师生记录");seen.add(pair)
            if key in labels:ck(labels[key]==y,"真值不一致")
            labels[key]=y
            p,q=int(r["teacher_pred"]),int(r["student_pred"])
            ck(p in (0,1) and q in (0,1),"预测类别")
            tc,sc=int(p==y),int(q==y)
            ck(tc==int(r["teacher_correct"]) and sc==int(r["student_correct"]),"正确性")
            g={(1,0):"teacher_only",(0,1):"student_only",(1,1):"both_correct",(0,0):"both_wrong"}[tc,sc]
            ck(g==r["group"],"历史四格");groups[g]+=1
            m=records.setdefault(key,{})
            for model,c in ((t,tc),(s,sc)):
                if model in m:ck(m[model]==c,"同一模型在不同对手下正确性变化")
                m[model]=c
    ck(len(seen)==3402 and groups==Counter(teacher_only=706,student_only=499,both_correct=1835,both_wrong=362),"配对覆盖")
    ck(all(len(m)==6 for m in records.values()),"模型覆盖")
    keys=sorted(records);ix={k:i for i,k in enumerate(keys)}
    pats=np.array([[records[k][m] for m in T+S] for k in keys],dtype=np.int16)
    byuid=defaultdict(list)
    for i,(sub,seed,uid) in enumerate(keys):byuid[sub,uid].append(i)
    ck(all(len({labels[keys[i]] for i in v})==1 for v in byuid.values()),"跨种子真值")
    repeated=sorted(k for k,v in byuid.items() if len(v)==2)
    ck(len(keys)==378 and len(byuid)==324 and len(repeated)==54 and max(map(len,byuid.values()))==2,"UID覆盖")
    ck(all(sum(k[0]==s for k in repeated)==6 for s in range(1,10)),"每人重复数")
    ri=np.array([sorted(byuid[k],key=lambda i:keys[i][1]) for k in repeated],dtype=int)
    ck(all(keys[a][1]<keys[b][1] for a,b in ri),"种子顺序")
    return keys,labels,pats,repeated,ri
def strata(keys,labels,pats,strict):
    g=defaultdict(list)
    for i,k in enumerate(keys):
        sub,seed,uid=k
        g[(sub,seed,labels[k],int(pats[i].sum()) if strict else -1)].append(i)
    return list(g.values())
def calc(a,b):
    # a,b 的末轴为六模型正确性，较小种子在 a。
    v=np.stack([a[...,t]-a[...,s] for t,s in PAIRS],axis=-1)
    w=np.stack([b[...,t]-b[...,s] for t,s in PAIRS],axis=-1)
    vp=(v>0).astype(np.int16);vm=(v<0).astype(np.int16)
    wp=(w>0).astype(np.int16);wm=(w<0).astype(np.int16)
    cross=lambda x,y:np.sum((x@ADJ)*y,axis=-1,dtype=np.int32)
    sumlast=lambda x:np.sum(x,axis=-1,dtype=np.int32)
    pp=sumlast(vp*wp);mm=sumlast(vm*wm);pm=sumlast(vp*wm);mp=sumlast(vm*wp)
    bc=np.stack([(b[...,t]*b[...,s]) for t,s in PAIRS],axis=-1)
    bw=np.stack([((1-b[...,t])*(1-b[...,s])) for t,s in PAIRS],axis=-1)
    return np.stack([pp+mm-pm-mp,cross(v,w),pp,mm,cross(vp,wp),cross(vm,wm),
                     pp,mm,pm,mp,sumlast(vp+vm),sumlast((vp+vm)*bc),sumlast((vp+vm)*bw)],axis=-1)
def identify(keys,pats,ri,groups,repeated):
    choices={}
    for group in groups:
        unique=np.unique(pats[group],axis=0)
        for i in group:choices[i]=unique
    rows=[]
    for uid,(i,j) in zip(repeated,ri):
        a=choices[int(i)];b=choices[int(j)]
        aa=np.repeat(a,len(b),axis=0);bb=np.tile(b,(len(a),1))
        z=calc(aa,bb)
        rows.append(dict(subject=uid[0],uid=uid[1],first_seed=keys[i][1],second_seed=keys[j][1],
             fixed_min=int(z[:,0].min()),fixed_max=int(z[:,0].max()),
             cross_min=int(z[:,1].min()),cross_max=int(z[:,1].max()),
             fixed_variable=int(np.ptp(z[:,0])>0),cross_variable=int(np.ptp(z[:,1])>0)))
    return rows
def run_null(pats,ri,groups,seed):
    rng=np.random.default_rng(seed)
    out=np.empty((N,9,len(NAMES)),dtype=np.int32)
    for start in range(0,N,BATCH):
        size=min(BATCH,N-start)
        idx=np.broadcast_to(np.arange(len(pats)),(size,len(pats))).copy()
        for g in groups:
            if len(g)>1:
                idx[:,g]=rng.permuted(np.broadcast_to(np.array(g),(size,len(g))),axis=1)
        a=pats[idx[:,ri[:,0]]];b=pats[idx[:,ri[:,1]]]
        vals=calc(a,b).reshape(size,9,6,len(NAMES)).sum(axis=2,dtype=np.int32)
        out[start:start+size]=vals
    return out
def pct(x,den):return 100.0*np.asarray(x,dtype=np.float64)/den
def summary(obs,dist,den):
    x=pct(dist,den);o=float(pct(obs,den))
    return dict(observed=o,control_mean=float(x.mean()),excess=o-float(x.mean()),
      control_q025=float(np.quantile(x,.025)),control_q975=float(np.quantile(x,.975)),
      control_min=float(x.min()),control_max=float(x.max()),distinct_integer_scores=int(len(np.unique(dist))),
      p_upper=(int(np.sum(dist>=obs))+1)/(N+1),p_lower=(int(np.sum(dist<=obs))+1)/(N+1))
def holm(ps):
    result=[0.]*len(ps);v=0.
    for rank,i in enumerate(sorted(range(len(ps)),key=lambda j:ps[j])):
        v=max(v,(len(ps)-rank)*ps[i]);result[i]=min(1.,v)
    return result
def self_test():
    a=np.array([[1,1,1,0,0,0]],dtype=np.int16)
    b=np.array([[0,0,0,1,1,1]],dtype=np.int16)
    v=calc(a,a)[0];w=calc(a,b)[0]
    ck(int(v[0])==9 and int(v[1])==36 and int(v[2])==9,"同向合成检查")
    ck(int(w[0])==-9 and int(w[1])==-36 and int(w[8])==9,"反向合成检查")
    ck(np.array_equal(calc(a,a)[:,:6],calc(b,b)[:,:6])==False,
       "方向分解应区分大模型与小模型")
    ck(np.array_equal(calc(a,b)[:,:2],calc(b,a)[:,:2]),"主统计对交换种子应对称")
    ck(int(calc(np.ones_like(a),np.ones_like(a))[0,:6].sum())==0,"全对合成检查")
    ck(int(ADJ.sum())==36 and np.array_equal(ADJ,ADJ.T),"跨架构排除与对称")
    print("SYNTHETIC_PASS",flush=True)
def main():
    self_test()
    keys,labels,pats,repeated,ri=load()
    obs=calc(pats[ri[:,0]],pats[ri[:,1]]).reshape(9,6,len(NAMES)).sum(axis=1,dtype=np.int32)
    ck(int(obs[:,6:10].sum())==74,"固定对重复分歧数")
    all_summary=[];subject_rows=[];leave_rows=[];ident_rows=[];ident_summary=[];trans=[]
    for mode,strict in (("strict",True),("relaxed",False)):
        groups=strata(keys,labels,pats,strict)
        ids=identify(keys,pats,ri,groups,repeated)
        for r in ids:ident_rows.append(dict(control=mode,**r))
        for metric in ("fixed","cross"):
            informative=[r for r in ids if r[metric+"_variable"]]
            ident_summary.append(dict(control=mode,metric=metric,total_uids=54,
              variable_uids=len(informative),variable_subjects=len({r["subject"] for r in informative}),
              strata=len(groups),singleton_strata=sum(len(g)==1 for g in groups),
              identical_strata=sum(len(g)>1 and len(np.unique(pats[g],axis=0))==1 for g in groups)))
        print("START",mode,"strata",len(groups),flush=True)
        null=run_null(pats,ri,groups,SEED if strict else np.random.SeedSequence([SEED,1]))
        print("DONE",mode,flush=True)
        for m,name in enumerate(NAMES):
            total=int(obs[:,m].sum());dist=null[:,:,m].sum(axis=1,dtype=np.int32)
            denom=54*(36 if name.startswith("cross") else 9) if m<6 else 1
            if m in (0,1):
                row=dict(control=mode,metric=name,unit="每100比较机会净同向次数",denominator=denom,
                         observed_integer=total,**summary(total,dist,denom))
                all_summary.append(row)
            elif m in (2,3,4,5):
                row=dict(control=mode,metric=name,unit="每100比较机会同方重复次数",denominator=denom,
                         observed_integer=total,**summary(total,dist,denom))
                all_summary.append(row)
            else:
                row=dict(control=mode,metric=name,unit="配对键计数",observed_integer=total,
                  observed=float(total),control_mean=float(dist.mean()),excess=float(total-dist.mean()),
                  control_q025=float(np.quantile(dist,.025)),control_q975=float(np.quantile(dist,.975)),
                  control_min=int(dist.min()),control_max=int(dist.max()),distinct_integer_scores=len(np.unique(dist)),
                  p_upper=(int(np.sum(dist>=total))+1)/(N+1),p_lower=(int(np.sum(dist<=total))+1)/(N+1))
                trans.append(row)
        first=null[:,:,10].sum(axis=1,dtype=np.int32)
        obs_first=int(obs[:,10].sum())
        for m in (6,7,8,9,11,12):
            num=null[:,:,m].sum(axis=1,dtype=np.int32)
            obs_num=int(obs[:,m].sum())
            valid=first>0
            ck(obs_first>0 and valid.any(),"重复分歧条件比例无分母")
            n64=num[valid].astype(np.int64);d64=first[valid].astype(np.int64)
            rates=100.0*n64/d64;observed=100.0*obs_num/obs_first
            trans.append(dict(control=mode,metric=NAMES[m]+"_given_first_disagree",unit="第一次分歧中的百分比",
              observed_integer=obs_num,observed=observed,control_mean=float(rates.mean()),
              excess=observed-float(rates.mean()),control_q025=float(np.quantile(rates,.025)),
              control_q975=float(np.quantile(rates,.975)),control_min=float(rates.min()),
              control_max=float(rates.max()),distinct_integer_scores=int(len(np.unique(rates))),
              p_upper=(int(np.sum(n64*obs_first>=obs_num*d64))+1)/(int(valid.sum())+1),
              p_lower=(int(np.sum(n64*obs_first<=obs_num*d64))+1)/(int(valid.sum())+1)))
        for sub in range(9):
            for m,name in enumerate(NAMES[:6]):
                den=6*(36 if name.startswith("cross") else 9)
                subject_rows.append(dict(control=mode,subject=sub+1,metric=name,**summary(int(obs[sub,m]),null[:,sub,m],den)))
                den=48*(36 if name.startswith("cross") else 9)
                total=int(obs[:,m].sum()-obs[sub,m]);dist=null[:,:,m].sum(axis=1,dtype=np.int32)-null[:,sub,m]
                leave_rows.append(dict(control=mode,omitted_subject=sub+1,metric=name,**summary(total,dist,den)))
    for r in trans:
        r["observed_denominator"]=int(obs[:,10].sum()) if r["unit"]=="第一次分歧中的百分比" else ""
    for mode in ("strict","relaxed"):
        mainrows=[r for r in all_summary if r["control"]==mode and r["metric"] in ("fixed_H","cross_H")]
        for r,p in zip(mainrows,holm([r["p_upper"] for r in mainrows])):r["holm_upper"]=p
    for r in all_summary:r.setdefault("holm_upper","")
    write_csv("main_and_directional.csv",all_summary)
    write_csv("subject_effects.csv",subject_rows);write_csv("leave_one_subject_out.csv",leave_rows)
    write_csv("fixed_transition_counts.csv",trans);write_csv("identifiability_by_uid.csv",ident_rows)
    write_csv("identifiability_summary.csv",ident_summary)
    cfg=dict(status="PASS",source=str(SRC),source_sha256=SHA,seed=SEED,permutations_per_control=N,
      strict_rng="numpy.default_rng(20261216)",relaxed_rng="numpy.default_rng(SeedSequence([20261216,1]))",
      numpy=np.__version__,code_sha256=sha(Path(__file__)),unique_uids=324,repeated_uids=54,
      subject_weight="equal; six repeated UIDs per subject",fixed_denominator=486,cross_denominator=1944,
      score="correct_large - correct_small; fixed sum products / 9; cross disjoint architectures / 36",
      direction="smaller seed first for transition counts; cross score symmetric across seeds",
      permutation="whole six-model correctness vectors shuffled independently within subject,seed,hand,correct-count; relaxed drops correct-count",
      p="one-sided upper (integer >= observed plus 1)/(50000+1); lower also reported; Holm two tests",
      no_outer_test=True,no_training=True,quantiles="control range, not confidence intervals")
    p=require_report_output(OUT/"run_config.json");p.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+"\n")
    mainrows=[r for r in all_summary if r["control"]=="strict" and r["metric"] in ("fixed_H","cross_H")]
    lines=["# 同一条脑电换一次训练，获胜方还会一样吗？","",
      "仅使用校准内历史配对。324 条物理试次中 54 条进入两次验证，每人 6 条。主检验对全部 54 条等权计分，九人等权。",
      "固定对比较 9 个师生对。跨架构比较每个起始对与排除两边原架构后的 4 对，共 36 个比较。",
      "每个比较的同向连胜计 +1，反向计 −1，任一次双方同对或同错计 0。下表单位为每 100 个比较机会的净同向次数。","",
      "|比较|观察值|严格对照均值|超额|对照 2.5%–97.5%|单侧 p|Holm p|",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for r in mainrows:
        lines.append(f"|{r['metric']}|{r['observed']:.5f}|{r['control_mean']:.5f}|{r['excess']:.5f}|"
                     f"{r['control_q025']:.5f} 至 {r['control_q975']:.5f}|{r['p_upper']:.6f}|{r['holm_upper']:.6f}|")
    lines+=["","## 大小模型分别连胜","",
      "见 main_and_directional.csv 中 fixed_large_repeat、fixed_small_repeat、cross_large_repeat、cross_small_repeat。超额为观察值减对照均值，单位为每 100 个比较机会的同方连胜次数。",
      "","## 可识别性与敏感性","",
      "identifiability_summary.csv 按实际可变得分统计 UID 和人数。若得分无法变化，该项不可检验。对照范围并非置信区间。",
      "strict 保留被试、种子、手别和六模型正确数，relaxed 去掉正确数约束，仅作敏感性分析。",
      "fixed_transition_counts.csv 列按较小种子先发生的四格及第二次双方同对、同错。逐人和删一人结果分别见 subject_effects.csv、leave_one_subject_out.csv。",
      "","训练样本和随机性随种子同时变化，结论限于二者共同变化下的稳定性。没有新的训练或外层测试。"]
    p=require_report_output(OUT/"report.md");p.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("STABILITY_PASS",json.dumps(mainrows,ensure_ascii=False),flush=True)
if __name__=="__main__":main()

