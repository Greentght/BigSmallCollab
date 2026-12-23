"""Report calibration-only tuning of shared W with student-learned linear readout."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from scipy.stats import t
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_report_output

NAME="wcc_linear_pre_sweep_v2"
ROOT=RESULTS_ROOT/"bidir"/NAME
OUT=REPORTS_ROOT/NAME
DS="BNCI2014001"
SEEDS=(666,667,668)
SUBS=tuple(range(1,10))
ALPHAS=tuple(j/20 for j in range(2,21))
HEAD="wcc_neurogpt_head_controls_inner_v1"
LINEAR="wcc_linear_aggregate_inner_v1"
ALIGN="wcc_linear_alignment_inner_v1"

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def ba(y,z):
    require(z.ndim==2 and z.shape==(len(y),2) and np.isfinite(z).all(),"invalid logits")
    require(set(np.asarray(y).tolist())=={0,1},"expected both MI classes")
    p=z.argmax(1)
    return 50.*sum(float(np.mean(p[y==k]==k)) for k in (0,1))

def priority(c):
    i,a=c
    return (i!=0,abs(a-.5),i,a)

def choose(candidates,scores):
    best=max(scores[c] for c in candidates)
    return min((c for c in candidates if best-scores[c]<=1e-10),key=priority)

def select_folds(avg,subjects,candidates):
    return {s:choose(candidates,{c:mean(avg[j][c] for j in subjects if j!=s)
                                for c in candidates}) for s in subjects}

def interval(v):
    m=mean(v)
    d=float(t.ppf(.975,len(v)-1)*stdev(v)/math.sqrt(len(v))) if len(v)>1 else 0.
    return m,m-d,m+d

def verified_folder(folder,identity_key,identity,job):
    hashes={k:sha(folder/k) for k in ("evaluation.json","predictions.npz")}
    require(read(folder/"completion.json")==hashes,f"completion {folder}")
    ev=read(folder/"evaluation.json")
    require(ev[identity_key]==identity and ev["job"]==list(job),f"identity {folder}")
    with np.load(folder/"predictions.npz",allow_pickle=False) as z:
        arrays={k:np.asarray(z[k]) for k in z.files}
    require(arrays["uids"].astype(str).tolist()==ev["val"],f"UID {folder}")
    require(not set(ev["train"]) & set(ev["val"]),f"overlap {folder}")
    return ev,arrays,hashes

def fixed(job,manifest_ids):
    ds,s,z=job
    records={}
    for name,identity_key in ((HEAD,"manifest"),(LINEAR,"manifest"),(ALIGN,"identity")):
        folder=RESULTS_ROOT/"bidir"/name/"runs"/ds/f"s{s}_seed{z}"
        records[name]=verified_folder(folder,identity_key,manifest_ids[name],job)
    e,y,_=records[HEAD]
    for name,(ev,arr,_) in records.items():
        require(ev["source"]==e["source"] and ev["train"]==e["train"] and ev["val"]==e["val"]
                and np.array_equal(arr["y"],y["y"]) and np.array_equal(arr["uids"],y["uids"]),
                f"fixed split {name} {job}")
    refs={"teacher":ba(y["y"],y["teacher"])}
    refs.update({"head/"+k[6:]:ba(y["y"],v) for k,v in y.items() if k.startswith("ifnet_")})
    lin=records[LINEAR][1]
    refs.update({"linear/"+k[6:]:ba(y["y"],v) for k,v in lin.items() if k.startswith("ifnet_")})
    align=records[ALIGN][1]
    refs.update({"alignment/"+k:ba(y["y"],align[k]) for k in
                 (f"{arm}_{part}" for arm in ("ce","pre","post") for part in ("main","aux","fusion"))})
    audit={name:hashes for name,(_,_,hashes) in records.items()}
    return e,y,refs,audit

def load_target(job,identity,grid,source,recipe):
    ds,s,z=job
    folder=ROOT/"runs"/ds/f"s{s}_seed{z}"
    complete=read(folder/"complete.json")
    require(complete["identity"]==identity and complete["job"]==list(job),f"target identity {job}")
    require(complete["source"]==source["source"] and complete["train_uid_sha"]==digest(source["train"])
            and complete["val_uid_sha"]==digest(source["val"]),f"target split {job}")
    align=RESULTS_ROOT/"bidir"/ALIGN/"runs"/ds/f"s{s}_seed{z}"
    original=read(align/"evaluation.json")
    require(complete["source_completion_sha"]==sha(align/"completion.json") and
            complete["orders_sha"]==original["orders_sha"] and complete["student"]==original["student"] and
            complete["teacher"]["trace"]["targets_sha"]==original["teacher"]["targets_sha"] and
            complete["teacher"]["trace"]["aggregate_sha"]==original["teacher"]["aggregate_sha"],
            f"target provenance {job}")
    with np.load(align/"predictions.npz",allow_pickle=False) as previous:
        default={k:previous["pre_"+k].copy() for k in ("main","aux")}
    base_lr=recipe["student"]["lr"]*recipe["module"]["head_lr_mult"]*max(
        1.,recipe["module"]["low_shot_lr_ref_trials"]/len(source["train"]))
    outputs={}; audits=[]; init_hashes=set()
    for i,params in enumerate(grid):
        d=folder/str(i); done=read(d/"done.json")
        require(done["identity"]==identity and done["job"]==list(job) and done["sha"]==sha(d/"scores.npz"),
                f"target candidate checksum {job} {i}")
        tr=done["trace"]
        require(tr["candidate"]==i and tr["parameters"]==params,f"target parameters {job} {i}")
        if i==0:
            require(tr["reused"] and tr["source_completion_sha"]==sha(align/"completion.json") and
                    tr["source_predictions_sha"]==sha(align/"predictions.npz") and
                    tr["original_trace"]==original["arms"]["pre"],f"reused default identity {job}")
            base_updates=tr["original_trace"]["updates"]
        else:
            require(not tr.get("reused",False) and tr["updates"]==base_updates,f"updates {job} {i}")
            require(math.isclose(tr["head_lr"],base_lr*params[3],rel_tol=1e-10) and
                    math.isclose(tr["linear_lr"],base_lr*params[4],rel_tol=1e-10),f"LR {job} {i}")
            init_hashes.add((tr["head_init"],tr["initial_aggregate_sha"]))
            require(tr["initial_aggregate_sha"]==original["arms"]["pre"]["initial_aggregate_sha"],
                    f"aggregate initialization {job} {i}")
        with np.load(d/"scores.npz",allow_pickle=False) as data:
            y,u,m,a=(data[k].copy() for k in ("y","uids","main","aux"))
        require(u.astype(str).tolist()==source["val"],f"target UIDs {job} {i}")
        if i==0:
            require(np.array_equal(m,default["main"]) and np.array_equal(a,default["aux"]),
                    f"default predictions {job}")
        outputs[i]=(y,u,m,a)
        audits.append(dict(subject=s,seed=z,training_index=i,parameters=json.dumps(params),
                           resolved_w_lr=base_lr*params[3],resolved_linear_lr=base_lr*params[4],
                           done_sha=sha(d/"done.json"),scores_sha=done["sha"],trace=json.dumps(tr,sort_keys=True)))
    require(len(init_hashes)==1,f"head initialization {job}")
    return outputs,dict(complete_sha=sha(folder/"complete.json"),candidates=audits)

def dump(name,rows):
    if not rows: return
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def config(row,a,grid):
    kd,ce,temp,wlr,llr=grid[row]
    return dict(training_index=row,kd=kd,aux_ce=ce,temperature=temp,
                w_lr_multiplier=wlr,linear_lr_multiplier=llr,alpha=a)

def main():
    manifest=read(ROOT/"manifest.json")
    grid=manifest["grid"]
    require(len(grid)==15 and len({tuple(r) for r in grid})==15,"expected 15 unique training configurations")
    require(tuple(grid[0])==(.5,1.,4.,1.,1.),"unexpected default training")
    require(all(r[0]>0 and r[1]>0 and r[2]>0 for r in grid),"expected nonzero KD and aux CE")
    require(tuple(manifest["alphas"])==ALPHAS,"alpha grid changed")
    for path,expected in manifest["code"].items():
        require(sha(REPORTS_ROOT.parent/path)==expected,f"training code changed {path}")
    jobs=[[DS,s,z] for s in SUBS for z in SEEDS]
    require(manifest["jobs"]==jobs,"unexpected jobs")
    ids={n:digest(read(RESULTS_ROOT/"bidir"/n/"manifest.json")) for n in (HEAD,LINEAR,ALIGN)}
    identity=digest(manifest)
    recipe=read(RESULTS_ROOT/"bidir"/HEAD/"manifest.json")["parameters"]["tasks"][DS]["ifnet"]["dual"]
    candidates=[(i,a) for i in range(15) for a in ALPHAS]
    vals={}; controls={}; audit=[]; gridrows=[]; candidate_audit=[]
    for job in jobs:
        _,s,z=job
        e,arr,refs,fa=fixed(job,ids)
        outputs,ta=load_target(job,identity,grid,e,recipe)
        candidate_audit.extend(ta["candidates"])
        for i,(y,uids,main,aux) in outputs.items():
            require(np.array_equal(y,arr["y"]) and np.array_equal(uids,arr["uids"]),
                    f"target split {job} {i}")
        v={}
        for i,(y,uids,m,a) in outputs.items():
            for alpha in ALPHAS:
                score=ba(y,(1-alpha)*m+alpha*a)
                v[i,alpha]=score
                gridrows.append(dict(subject=s,seed=z,**config(i,alpha,grid),ba=score))
        require(len(v)==len(candidates),"missing target candidates")
        vals[s,z]=v; controls[s,z]=refs
        audit.append(dict(subject=s,seed=z,target_complete_sha=ta["complete_sha"],fixed_hashes=json.dumps(fa,sort_keys=True)))
    avg={s:{c:mean(vals[s,z][c] for z in SEEDS) for c in candidates} for s in SUBS}
    fixed_avg={s:{k:mean(controls[s,z][k] for z in SEEDS) for k in controls[s,SEEDS[0]]} for s in SUBS}
    fixed_mean={k:mean(fixed_avg[s][k] for s in SUBS) for k in fixed_avg[1]}
    own={"linear/learned_main","linear/learned_aux","linear/learned_fusion",
         "alignment/pre_main","alignment/pre_aux","alignment/pre_fusion"}
    external=[k for k in fixed_mean if k not in own]
    def strongest(keys):
        best=max(fixed_mean[k] for k in keys)
        return sorted(k for k in keys if best-fixed_mean[k]<=1e-10)
    external_ties=strongest(external)
    strict_ties=strongest(fixed_mean)
    strongest_external=external_ties[0]
    strongest_strict=strict_ties[0]
    require(abs(fixed_mean["linear/learned_aux"]-74.338624)<1e-5,"default reference changed")
    full={c:mean(avg[s][c] for s in SUBS) for c in candidates}
    modes={"train_alpha_0p5":[c for c in candidates if c[1]==.5],
           "train_alpha_1":[c for c in candidates if c[1]==1.],
           "default_train_alpha":[c for c in candidates if c[0]==0],
           "joint_train_alpha":candidates}
    summary=[]; finals=[]; folds=[]; freq=[]; contrasts=[]; pairs=[]; seeds=[]; seed_summary=[]
    for mode,cs in modes.items():
        best=choose(cs,full)
        finals.append(dict(mode=mode,**config(*best,grid),fitted_ba=full[best]))
        selected=select_folds(avg,SUBS,cs)
        for s,c in selected.items():
            training=mean(avg[j][c] for j in SUBS if j!=s)
            folds.append(dict(mode=mode,subject=s,**config(*c,grid),selection_ba=training,heldout_ba=avg[s][c]))
        for c in cs:
            n=sum(v==c for v in selected.values())
            if n: freq.append(dict(mode=mode,**config(*c,grid),folds=n))
        for kind in ("static","leave_one_subject"):
            picks={s:best if kind=="static" else selected[s] for s in SUBS}
            scores={s:avg[s][picks[s]] for s in SUBS}
            ext=[scores[s]-fixed_avg[s][strongest_external] for s in SUBS]
            strict=[scores[s]-fixed_avg[s][strongest_strict] for s in SUBS]
            summary.append(dict(mode=mode,estimate=kind,ba=mean(scores.values()),
                strongest_external=strongest_external,external_ba=fixed_mean[strongest_external],
                delta_external=mean(ext),strongest_strict=strongest_strict,strict_ba=fixed_mean[strongest_strict],
                delta_strict=mean(strict)))
            for ref in fixed_mean:
                dif=[scores[s]-fixed_avg[s][ref] for s in SUBS]
                m,lo,hi=interval(dif)
                contrasts.append(dict(mode=mode,estimate=kind,reference=ref,reference_ba=fixed_mean[ref],
                    ba=mean(scores.values()),delta=m,ci_low=lo,ci_high=hi,
                    positive=sum(v>1e-10 for v in dif),flat=sum(abs(v)<=1e-10 for v in dif),
                    negative=sum(v< -1e-10 for v in dif)))
                for s,d in zip(SUBS,dif):
                    pairs.append(dict(mode=mode,estimate=kind,reference=ref,subject=s,delta=d))
                for z in SEEDS:
                    ds=[vals[s,z][picks[s]]-controls[s,z][ref] for s in SUBS]
                    seed_summary.append(dict(mode=mode,estimate=kind,reference=ref,seed=z,delta=mean(ds)))
            for s in SUBS:
                for z in SEEDS:
                    seeds.append(dict(mode=mode,estimate=kind,subject=s,seed=z,**config(*picks[s],grid),
                                      ba=vals[s,z][picks[s]]))
    require_report_output(OUT/"report.md")
    OUT.mkdir(parents=True,exist_ok=True)
    fixed_rows=[dict(reference=k,ba=v,category="target_default" if k in own else "external")
                for k,v in sorted(fixed_mean.items())]
    for name,rows in (("summary.csv",summary),("final_candidates.csv",finals),("selection_folds.csv",folds),
        ("selection_frequencies.csv",freq),("fixed_references.csv",fixed_rows),("paired_contrasts.csv",contrasts),
        ("paired_subjects.csv",pairs),("seed_metrics.csv",seeds),("seed_differences.csv",seed_summary),
        ("grid_seed_metrics.csv",gridrows),("source_audit.csv",audit),("candidate_audit.csv",candidate_audit)):
        dump(name,rows)
    lines=["# MI-001 共享 W 与自学 Linear 校准内调参","",
        "使用 9 位被试的 666、667、668 种子。先在被试内平均 BA，再等权平均被试。每折选参排除该被试全部种子。alpha 是辅助 logits 权重。静态拟合分数存在选择偏差。","",
        "平手优先默认训练、alpha 接近 0.5、训练项序号、较小 alpha，容差 1e-10。区间为被试配对双侧 95% t 区间，未校正多重比较。","",
        "| 方法 | 估计 | BA | 相对最强外部 Δ pp [95%区间] | 相对严格最高 Δ pp [95%区间] |",
        "|---|---|---:|---:|---:|"]
    for r in summary:
        cs={x["reference"]:x for x in contrasts if (x["mode"],x["estimate"])==(r["mode"],r["estimate"])}
        a,b=cs[strongest_external],cs[strongest_strict]
        lines.append(f"| {r['mode']} | {r['estimate']} | {r['ba']:.2f} | {a['delta']:.2f} [{a['ci_low']:.2f}, {a['ci_high']:.2f}] | {b['delta']:.2f} [{b['ci_low']:.2f}, {b['ci_high']:.2f}] |")
    lines+=["",f"最强外部参考 {'、'.join(external_ties)} {fixed_mean[strongest_external]:.4f}%；严格最高 {'、'.join(strict_ties)} {fixed_mean[strongest_strict]:.4f}%。",
             f"同结构无蒸馏 CE 融合 {fixed_mean['alignment/ce_fusion']:.4f}%；整段 KL 融合 {fixed_mean['alignment/post_fusion']:.4f}%。",
             "原目标辅助头、主头及融合归为目标自身默认读出。其余固定参考单列。头与 Linear 倍率基于原头学习率，逐组实际学习率见 candidate_audit.csv。","",
             "## 全体拟合配置","","| 方法 | 训练序号 | 头 LR 倍率 | KD | 辅助 CE | T | Linear LR 倍率 | alpha | BA |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in finals:
        lines.append(f"| {r['mode']} | {r['training_index']} | {r['w_lr_multiplier']:g} | {r['kd']:g} | {r['aux_ce']:g} | {r['temperature']:g} | {r['linear_lr_multiplier']:g} | {r['alpha']:g} | {r['fitted_ba']:.2f} |")
    lines+=["","## 留人选择频数","","| 方法 | 训练序号 | alpha | 折数 |","|---|---:|---:|---:|"]
    for r in freq:
        lines.append(f"| {r['mode']} | {r['training_index']} | {r['alpha']:g} | {r['folds']} |")
    lines+=["","## 来源与限制","",
        f"目标 {NAME}，固定参考 {HEAD}、{LINEAR}、{ALIGN}。逐组核对完成哈希、源、训练验证 UID、标签和顺序。未使用外测。完整固定对照、各折频数、逐被试与种子配对见同目录 CSV。不同控制的训练目标和教师目标生成方式可能不同。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(f"Verified {len(audit)} groups, wrote {OUT}",flush=True)

if __name__=="__main__": main()

