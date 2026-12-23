"""Fixed-split ten-seed stability analysis, calibration-inner only."""
import argparse, csv, hashlib, itertools, json, math, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from experiments.storage import require_report_output

MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
SUBJECTS=tuple(range(1,10))
SEEDS=tuple(range(666,676))
D="mi_fixed_split_stability_001_10seed_v1"
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir")/D
OUT=Path("results")/D/"analysis"
N_PERM=50000
RNG_SEED=20261216
DEN=np.array([45*9,45*36],dtype=float)
BITS=((np.arange(64)[:,None]>>np.arange(6))&1).astype(np.int16)
DIFF=BITS[:,:3,None]-BITS[:,None,3:]
PAIRS=list(itertools.product(range(3),range(3)))
DISJOINT=[(a,b) for a in PAIRS for b in PAIRS if a[0]!=b[0] and a[1]!=b[1]]
K=np.zeros((64,64,2),dtype=np.int32)
for m in range(64):
    for n in range(64):
        K[m,n,0]=sum(DIFF[m][a]*DIFF[n][a] for a in PAIRS)
        K[m,n,1]=sum(DIFF[m][a]*DIFF[n][b] for a,b in DISJOINT)
assert np.array_equal(K,K.transpose(1,0,2))

def fail(s):raise ValueError(s)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def save_json(name,obj):
    p=require_report_output(OUT/name);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def save_csv(name,rows,fields=None):
    p=require_report_output(OUT/name);p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        if not rows:fail("Empty table "+name)
        fields=list(rows[0])
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def load(root):
    marker=root/"completion.json"
    if not marker.is_file():fail("Missing global completion marker")
    meta=json.loads(marker.read_text())
    if meta.get("status")!="PASS" or meta.get("folds")!=90 or meta.get("models")!=540 or meta.get("historical_reuse")!=54 or meta.get("new_training")!=486:
        fail("Global completion identity mismatch")
    if not meta.get("no_outer_test") or not meta.get("no_source_csv"):fail("Unexpected data scope")
    x=np.zeros((9,10,14,6),dtype=np.int16)
    uid_lists=[];labels=[];hashes=[];reuse=0
    fixed_sha={};orders=defaultdict(set)
    for si,sub in enumerate(SUBJECTS):
        base_u=None;base_y=None;base_train=None;base_train_y=None
        for ri,seed in enumerate(SEEDS):
            fold=root/"folds"/("s%d_trainseed%d"%(sub,seed))
            fm=fold/"fold.complete.json"
            if not fm.is_file():fail("Missing sealed fold "+str(fold))
            fmdata=json.loads(fm.read_text())
            if (fmdata.get("status"),fmdata.get("subject"),fmdata.get("training_seed"),fmdata.get("split_seed"))!=("PASS",sub,seed,666):
                fail("Fold identity mismatch")
            if meta["fold_markers"][fold.name]!=digest(fm):fail("Global fold SHA mismatch")
            for mi,model in enumerate(MODELS):
                p=fold/(model+".npz");mark=fold/(model+".complete.json")
                if not p.is_file() or not mark.is_file():fail("Unsealed model "+str(p))
                mm=json.loads(mark.read_text())
                if fmdata["models"][model]!=digest(mark):fail("Fold model SHA mismatch")
                for name in (model+".npz",model+".json"):
                    if mm.get(name)!=digest(fold/name):fail("Model file SHA mismatch "+name)
                jm=json.loads((fold/(model+".json")).read_text())
                if (jm.get("status"),jm.get("subject"),jm.get("training_seed"),jm.get("split_seed"),jm.get("model"))!=("PASS",sub,seed,666,model):
                    fail("Model metadata identity mismatch")
                if bool(jm.get("reused_historical"))!=(seed==666) or not jm.get("no_outer_test") or not jm.get("no_source_csv"):
                    fail("Model reuse or data scope mismatch")
                identity=(sub,model)
                signatures=tuple(jm.get(k) for k in ("train_uid_sha256","val_uid_sha256","train_input_sha256","val_input_sha256"))
                if any(not isinstance(v,str) or len(v)!=64 for v in signatures):fail("Missing fixed input signatures")
                if identity in fixed_sha and fixed_sha[identity]!=signatures:fail("Input signatures changed across seeds")
                fixed_sha[identity]=signatures
                order=jm.get("order_sha256")
                if not isinstance(order,str) or len(order)!=64:fail("Missing training order signature")
                orders[identity].add(order)
                with np.load(p,allow_pickle=False) as z:
                    u=[str(v) for v in z["val_uids"].reshape(-1)]
                    y=np.asarray(z["val_y"],dtype=int).reshape(-1)
                    tu=[str(v) for v in z["train_uids"].reshape(-1)]
                    ty=np.asarray(z["train_y"]).reshape(-1)
                    if len(u)!=14 or len(set(u))!=14 or len(tu)!=29 or len(set(tu))!=29 or set(u)&set(tu):
                        fail("Invalid fixed split")
                    if set(y)!={0,1} or set(ty)!={0,1}:fail("Invalid labels")
                    if base_u is None:
                        base_u=sorted(u);base_y={v:int(w) for v,w in zip(u,y)};base_train=set(tu)
                        base_train_y={v:int(w) for v,w in zip(tu,ty)}
                    if set(u)!=set(base_u) or set(tu)!=base_train or any(base_y[v]!=int(w) for v,w in zip(u,y)):
                        fail("Split or truth changed across models/seeds")
                    if any(base_train_y[v]!=int(w) for v,w in zip(tu,ty)):fail("Training labels changed across seeds")
                    main=np.asarray(z["val_main_logits"],dtype=float)
                    if main.shape!=(14,2) or not np.isfinite(main).all():fail("Invalid main logits")
                    if mi>=3:
                        aux=np.asarray(z["val_aux_logits"],dtype=float);fused=np.asarray(z["val_fused_logits"],dtype=float)
                        if aux.shape!=(14,2) or fused.shape!=(14,2) or not np.isfinite(aux).all() or not np.isfinite(fused).all():
                            fail("Invalid student logits")
                        # ADFCNN applies log_softmax after fusion, which preserves logit differences.
                        margin=fused[:,1]-fused[:,0]
                        expected=((main[:,1]-main[:,0])+(aux[:,1]-aux[:,0]))/2
                        if not np.allclose(margin,expected,rtol=1e-5,atol=2e-6):
                            fail("Student fused margins differ from equal-weight heads")
                        logits=fused
                    else:logits=main
                    ix={v:j for j,v in enumerate(u)}
                    x[si,ri,:,mi]=[int(np.argmax(logits[ix[v]]))==base_y[v] for v in base_u]
                hashes.append((sub,seed,model,digest(p)))
                if seed==666:reuse+=1
        uid_lists.append(base_u);labels.append([base_y[v] for v in base_u])
    if len(orders)!=54 or any(len(v)!=10 for v in orders.values()):fail("Training orders are not distinct across ten seeds")
    return x,uid_lists,np.array(labels,dtype=int),hashes,reuse

def masks(x):
    return np.sum(x*(1<<np.arange(6)),axis=-1).astype(np.int16)

def disjoint(a,b):
    return ((a.sum(axis=(-2,-1))*b.sum(axis=(-2,-1)))
        -(a.sum(axis=-1)*b.sum(axis=-1)).sum(axis=-1)
        -(a.sum(axis=-2)*b.sum(axis=-2)).sum(axis=-1)
        +(a*b).sum(axis=(-2,-1)))

def numerators(d):
    dtype=np.float64 if np.issubdtype(d.dtype,np.floating) else np.int32
    s=d.sum(axis=-4,dtype=dtype)
    fixed=((s*s).sum(axis=(-2,-1),dtype=dtype)
        -(d*d).sum(axis=(-4,-2,-1),dtype=dtype))/2
    cross=(disjoint(s,s)-disjoint(d,d).sum(axis=-2,dtype=dtype))/2
    return np.stack((fixed,cross),axis=-1)

def score_masks(m):
    return numerators(DIFF[m])/DEN*100

def make_groups(mask,y,strict):
    groups=defaultdict(list)
    for s,r,u in itertools.product(range(9),range(10),range(14)):
        m=int(mask[s,r,u]);key=(s,r,int(y[s,u]),int(m).bit_count()) if strict else (s,r,int(y[s,u]))
        groups[key].append((s,r,u))
    return list(groups.values())

def analytic(mask,groups):
    means=np.empty(mask.shape+(3,3),dtype=float)
    pos=np.empty_like(means);neg=np.empty_like(means)
    for ids in groups:
        mm=np.array([mask[i] for i in ids],dtype=int)
        dd=DIFF[mm]
        for i in ids:
            means[i]=dd.mean(axis=0);pos[i]=(dd>0).mean(axis=0);neg[i]=(dd<0).mean(axis=0)
    return numerators(means)/DEN*100,numerators(pos)/DEN*100,numerators(neg)/DEN*100

def variable_coverage(mask,groups):
    choices={}
    for ids in groups:
        vals=sorted({int(mask[i]) for i in ids})
        for i in ids:choices[i]=vals
    out=np.zeros((9,14,2),dtype=bool)
    for s,u in itertools.product(range(9),range(14)):
        orig=[int(v) for v in mask[s,:,u]]
        for i in range(10):
            for m in choices[s,i,u]:
                delta=sum((K[m,orig[j]]-K[orig[i],orig[j]] for j in range(10) if j!=i),np.zeros(2,dtype=int))
                out[s,u]|=delta!=0
        # A quadratic statistic is constant on the Cartesian support iff all
        # single-coordinate and pairwise interaction contrasts vanish.
        for i,j in itertools.combinations(range(10),2):
            for m in choices[s,i,u]:
                for n in choices[s,j,u]:
                    delta=K[m,n]-K[m,orig[j]]-K[orig[i],n]+K[orig[i],orig[j]]
                    out[s,u]|=delta!=0
    return out

def permutation(mask,groups):
    rng=np.random.default_rng(RNG_SEED)
    flat=mask.reshape(-1)
    inds=[]
    for ids in groups:
        ix=np.array([np.ravel_multi_index(i,mask.shape) for i in ids],dtype=int)
        if len(ix)>1 and np.unique(flat[ix]).size>1:inds.append(ix)
    result=np.empty((N_PERM,9,2),dtype=np.float64)
    for start in range(0,N_PERM,128):
        size=min(128,N_PERM-start)
        shuffled=np.broadcast_to(flat,(size,flat.size)).copy()
        for ix in inds:
            order=np.argsort(rng.random((size,len(ix))),axis=1)
            shuffled[:,ix]=flat[ix][order]
        uid=score_masks(shuffled.reshape(size,*mask.shape))
        result[start:start+size]=uid.mean(axis=2)
        if start%10000==0:print("permutations",start,flush=True)
    return result

def holm(p):
    order=np.argsort(p);out=np.zeros(len(p));running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(p)-rank)*p[i]);out[i]=min(1.,running)
    return out

def brute_selfcheck():
    rng=np.random.default_rng(42)
    x=rng.integers(0,2,size=(2,10,4,6),dtype=np.int16)
    d=x[...,:3,None]-x[...,None,3:]
    got=numerators(d)
    ref=np.zeros((2,4,2),dtype=float)
    for i,j in itertools.combinations(range(10),2):
        for p,q in DISJOINT:
            ref[...,1]+=d[:,i,:,p[0],p[1]]*d[:,j,:,q[0],q[1]]
        for p in PAIRS:
            ref[...,0]+=d[:,i,:,p[0],p[1]]*d[:,j,:,p[0],p[1]]
    if not np.array_equal(got,ref):fail("Synthetic pair enumeration failed")
    # Check analytic expectation under independent seed permutations.
    choices=[[0,7],[1,56],[9,36]]
    base=np.array([5]*10,dtype=int)
    expected=DIFF[base].astype(float)[:,None,:,:]
    for i,values in enumerate(choices):expected[i,0]=DIFF[values].mean(axis=0)
    exact=[]
    for vals in itertools.product(*choices):
        m=base.copy();m[:3]=vals
        exact.append(numerators(DIFF[m][:,None,:,:]))
    if not np.allclose(numerators(expected),np.mean(exact,axis=0),atol=1e-10):
        fail("Synthetic analytical expectation failed")
    return True

def threshold_tables(x,uid,labels):
    cnt=x.sum(axis=1)
    urows=[];mrows=[];prows=[];grows=[];part=[]
    for si,sub in enumerate(SUBJECTS):
        local=defaultdict(list)
        for ui,u in enumerate(uid[si]):
            c=cnt[si,ui].astype(int)
            for mi,model in enumerate(MODELS):
                mrows.append(dict(subject=sub,uid=u,true_label=int(labels[si,ui]),model=model,correct_of_10=int(c[mi])))
            flags={}
            for hi,lo in ((7,3),(8,2),(9,1)):
                key=str(hi)+"_"+str(lo)
                a=[(i,j) for i,j in PAIRS if c[i]>=hi and c[j+3]<=lo]
                b=[(i,j) for i,j in PAIRS if c[i]<=lo and c[j+3]>=hi]
                flags[key]=(bool(a),bool(b),len(a),len(b))
                for i,j in PAIRS:
                    prows.append(dict(subject=sub,uid=u,true_label=int(labels[si,ui]),teacher=MODELS[i],student=MODELS[j+3],
                        threshold=key,teacher_correct_of_10=int(c[i]),student_correct_of_10=int(c[j+3]),
                        teacher_direction=int((i,j) in a),student_direction=int((i,j) in b)))
                local["pair_"+key].append(flags[key])
            tc=int(c[:3].sum());sc=int(c[3:].sum())
            strict=(tc>=24 and sc<=6,sc>=24 and tc<=6)
            maj=(sum(c[:3]>=8)>=2 and sum(c[3:]<=2)>=2,
                 sum(c[3:]>=8)>=2 and sum(c[:3]<=2)>=2)
            all3=(sum(c[:3]>=8)==3 and sum(c[3:]<=2)==3,
                  sum(c[3:]>=8)==3 and sum(c[:3]<=2)==3)
            for name,flag in (("group_24_6",strict),("majority_2of3_8_2",maj),("all_3of3_8_2",all3)):
                local[name].append((flag[0],flag[1],int(flag[0]),int(flag[1])))
            grows.append(dict(subject=sub,uid=u,true_label=int(labels[si,ui]),teacher_correct_of_30=tc,student_correct_of_30=sc,
                teacher_ge8=int(sum(c[:3]>=8)),teacher_le2=int(sum(c[:3]<=2)),
                student_ge8=int(sum(c[3:]>=8)),student_le2=int(sum(c[3:]<=2)),
                teacher_group_strict=int(strict[0]),student_group_strict=int(strict[1]),
                teacher_majority=int(maj[0]),student_majority=int(maj[1]),teacher_all3=int(all3[0]),student_all3=int(all3[1])))
            for i,j in PAIRS:
                a=int(c[i]>=8 and c[j+3]<=2);b=int(c[i]<=2 and c[j+3]>=8)
                part.append((sub,MODELS[i],MODELS[j+3],a,b))
            # A fixed pair's direction is defined by its total correct count in each half.
            c1=x[si,:5,ui].sum(axis=0);c2=x[si,5:,ui].sum(axis=0)
            for i,j in PAIRS:
                first=int(np.sign(c1[i]-c1[j+3]));last=int(np.sign(c2[i]-c2[j+3]))
                urows.append(dict(subject=sub,uid=u,teacher=MODELS[i],student=MODELS[j+3],
                    first5_direction=first,last5_direction=last,
                    same=int(first!=0 and first==last),opposite=int(first*last<0),
                    first_tie=int(first==0),last_tie=int(last==0)))
        for name,v in local.items():
            part.append((sub,name,"",sum(int(a[0]) for a in v),sum(int(a[1]) for a in v)))
    # Separate per-subject UID coverage from per-model-pair coverage.
    cover=[]
    for sub in SUBJECTS:
        for name in ("pair_7_3","pair_8_2","pair_9_1","group_24_6","majority_2of3_8_2","all_3of3_8_2"):
            rows=[r for r in grows if r["subject"]==sub]
            if name.startswith("pair_"):
                th=name[5:];rs=[r for r in prows if r["subject"]==sub and r["threshold"]==th]
                a={r["uid"] for r in rs if r["teacher_direction"]};b={r["uid"] for r in rs if r["student_direction"]}
                na=sum(r["teacher_direction"] for r in rs);nb=sum(r["student_direction"] for r in rs)
            else:
                prefix={"group_24_6":"group_strict","majority_2of3_8_2":"majority","all_3of3_8_2":"all3"}[name]
                a={r["uid"] for r in rows if r["teacher_"+prefix]};b={r["uid"] for r in rows if r["student_"+prefix]}
                na=len(a);nb=len(b)
            cover.append(dict(subject=sub,criterion=name,teacher_uids=len(a),student_uids=len(b),
                both_directions_uids=len(a&b),either_direction_uids=len(a|b),
                teacher_pair_events=na,student_pair_events=nb))
    pairs=[]
    for t,s in itertools.product(MODELS[:3],MODELS[3:]):
        for th in ("7_3","8_2","9_1"):
            rows=[r for r in prows if r["teacher"]==t and r["student"]==s and r["threshold"]==th]
            pairs.append(dict(teacher=t,student=s,threshold=th,teacher_uids=sum(r["teacher_direction"] for r in rows),
                student_uids=sum(r["student_direction"] for r in rows)))
    halves=[]
    for sub in SUBJECTS:
        rows=[r for r in urows if r["subject"]==sub]
        halves.append(dict(subject=sub,n_pairs=len(rows),same=sum(r["same"] for r in rows),
            opposite=sum(r["opposite"] for r in rows),first_tie=sum(r["first_tie"] for r in rows),
            last_tie=sum(r["last_tie"] for r in rows)))
    for name,rows in (("uid_model_counts.csv",mrows),("uid_group_counts.csv",grows),
        ("uid_pair_thresholds.csv",prows),("threshold_subject.csv",cover),
        ("threshold_pairs.csv",pairs),("first5_last5_pairs.csv",urows),("first5_last5_subject.csv",halves)):
        save_csv(name,rows)
    return cover,halves

def asrows(arr,names,extra):
    return [dict(**extra,**dict(zip(names,map(float,row)))) for row in arr]

def summarize_perm(obs,null,expected,scheme):
    center=obs.mean(axis=0);rnd=null.mean(axis=1);exp=expected.mean(axis=0)
    p=(np.sum(rnd>=center[None,:]-1e-12,axis=0)+1)/(N_PERM+1)
    hp=holm(p)
    rows=[]
    for j,name in enumerate(("fixed","different_architectures")):
        v=rnd[:,j];se=float(v.std(ddof=1)/math.sqrt(N_PERM))
        rows.append(dict(scheme=scheme,comparison=name,observed=float(center[j]),
            analytic_null_mean=float(exp[j]),mc_null_mean=float(v.mean()),
            excess=float(center[j]-exp[j]),null_q025=float(np.quantile(v,.025)),null_q975=float(np.quantile(v,.975)),
            mc_se=se,mc_mean_error=float(v.mean()-exp[j]),p_upper=float(p[j]),holm_p=float(hp[j]),
            p_lower_descriptive=float((np.sum(v<=center[j]+1e-12)+1)/(N_PERM+1))))
    return rows

def run():
    brute_selfcheck()
    x,uid,y,hashes,reuse=load(ROOT);mask=masks(x)
    obs_uid=score_masks(mask);obs=obs_uid.mean(axis=1)
    pos=numerators((DIFF[mask]>0).astype(np.int16))/DEN*100
    neg=numerators((DIFF[mask]<0).astype(np.int16))/DEN*100
    save_csv("observed_subject.csv",[
        dict(subject=sub,comparison=name,score=float(obs[si,j]),teacher_repeat=float(pos[si,:,j].mean()),
            student_repeat=float(neg[si,:,j].mean()),
            opposite=float((pos[si,:,j]+neg[si,:,j]-obs_uid[si,:,j]).mean()))
        for si,sub in enumerate(SUBJECTS) for j,name in enumerate(("fixed","different_architectures"))])
    cover,halves=threshold_tables(x,uid,y)
    save_csv("input_hashes.csv",[dict(subject=s,training_seed=r,model=m,npz_sha256=h) for s,r,m,h in hashes])
    summaries=[];all_subject=[];loo=[];components=[];ident=[]
    for strict in (True,False):
        scheme="strict" if strict else "loose"
        g=make_groups(mask,y,strict)
        exp_uid,ep,en=analytic(mask,g);exp=exp_uid.mean(axis=1)
        variable=variable_coverage(mask,g)
        for si,sub in enumerate(SUBJECTS):
            for j,name in enumerate(("fixed","different_architectures")):
                ident.append(dict(scheme=scheme,subject=sub,comparison=name,variable_uids=int(variable[si,:,j].sum()),
                    total_uids=14))
        for j,name in enumerate(("fixed","different_architectures")):
            for role,ob,ex in (("teacher",pos,ep),("student",neg,en)):
                components.append(dict(scheme=scheme,comparison=name,role=role,
                    observed=float(ob[:,:,j].mean()),analytic_null_mean=float(ex[:,:,j].mean()),
                    excess=float((ob[:,:,j]-ex[:,:,j]).mean())))
        print("Running",scheme,"50000 permutations",flush=True)
        null=permutation(mask,g)
        summaries+=summarize_perm(obs,null,exp,scheme)
        for si,sub in enumerate(SUBJECTS):
            for j,name in enumerate(("fixed","different_architectures")):
                v=null[:,si,j]
                all_subject.append(dict(scheme=scheme,subject=sub,comparison=name,observed=float(obs[si,j]),
                    analytic_null_mean=float(exp[si,j]),excess=float(obs[si,j]-exp[si,j]),
                    mc_null_mean=float(v.mean()),null_q025=float(np.quantile(v,.025)),null_q975=float(np.quantile(v,.975)),
                    p_upper_descriptive=float((np.sum(v>=obs[si,j]-1e-12)+1)/(N_PERM+1))))
            keep=[k for k in range(9) if k!=si]
            sr=summarize_perm(obs[keep],null[:,keep,:],exp[keep],scheme)
            for row in sr:loo.append(dict(omitted_subject=sub,**row))
        del null
        save_csv("permutation_summary_partial.csv",summaries)
    for name,rows in (("permutation_summary.csv",summaries),("subject_permutation.csv",all_subject),
        ("leave_one_subject_out.csv",loo),("repeat_components.csv",components),("identifiable_subject.csv",ident)):
        save_csv(name,rows)
    info=dict(status="PASS",scope="fixed calibration-inner split only",subjects=9,seeds=list(SEEDS),
        models=list(MODELS),uids=126,model_results=len(hashes),seed_666_outputs=reuse,
        permutations_per_scheme=N_PERM,rng_seed=RNG_SEED,
        global_completion_sha256=digest(ROOT/"completion.json"),
        analysis_code_sha256=digest(Path(__file__)),numpy_version=np.__version__,
        strict_holm_family="two predeclared comparisons",synthetic_pair_enumeration_check=True,
        fixed_input_hashes_verified=True,ten_distinct_training_orders_per_model_subject=True,
        permutation_unit="whole six-model correctness row; independent by subject, seed and hand, plus count for strict")
    save_json("audit.json",info)
    lines=["# 固定划分十种子稳定性","",
      "仅使用本次封存的校准内预测。每人固定14条验证试次，训练种子666至675。教师为原生头，学生为冻结的主辅等权融合输出。","",
      "## 主比较","",
      "每条 UID 遍历45个无序种子对，先平均模型对与种子对，再平均同一人的14条，最后9人等权。"
      "固定对使用9个师生对，换架构比较使用两侧均不同的36个有序模型对。"
      "分数为每100个机会同向胜出减反向胜出的次数。严格置换保持被试、种子、手别和六模型正确数。"
      "宽松置换去掉正确数限制。每次移动完整六模型正确性行。","",
      "| 对照 | 比较 | 观察 | 解析期望 | 超额 | 随机95%范围 | 上尾p | Holm p |",
      "|---|---|---:|---:|---:|---|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['scheme']} | {r['comparison']} | {r['observed']:+.4f} | {r['analytic_null_mean']:+.4f} | {r['excess']:+.4f} | [{r['null_q025']:+.4f}, {r['null_q975']:+.4f}] | {r['p_upper']:.5f} | {r['holm_p']:.5f} |")
    lines+=["","p值按50,000次置换上尾含平局加1计算。严格对照的两项构成主检验家族。宽松对照另列敏感性结果。"
        "随机分位范围描述置换基准。","",
        "## 可识别覆盖",""]
    for scheme,name in (("strict","严格"),("loose","宽松")):
        for comp in ("fixed","different_architectures"):
            rows=[r for r in ident if r["scheme"]==scheme and r["comparison"]==comp]
            lines.append(f"- {name} {comp}：{sum(r['variable_uids'] for r in rows)}/126 条可改变该项分数，覆盖 {sum(r['variable_uids']>0 for r in rows)} 人。")
    lines+=["","可变性按每个 UID 在各个独立种子池的可行正确性模式计算。"
        "检测所有单种子替换与双种子交互，二次统计量在两者均为零时为常数。","",
        "## 稳定独对描述","",
        "| 阈值 | 大模型方向UID | 小模型方向UID | 双向UID | 至少一方向UID |",
        "|---|---:|---:|---:|---:|"]
    for name in ("pair_7_3","pair_8_2","pair_9_1","group_24_6","majority_2of3_8_2","all_3of3_8_2"):
        rows=[r for r in cover if r["criterion"]==name]
        lines.append("| "+name+" | "+" | ".join(str(sum(r[k] for r in rows)) for k in
            ("teacher_uids","student_uids","both_directions_uids","either_direction_uids"))+" |")
    lines+=["","阈值按每个模型10次正确数计算。组级24/6使用各组30次总数。"
        "多数支持要求至少两位教师和两位学生分别达到8/2方向阈值。"
        "30次重复来自三种架构和十个种子，独立单位仍为被试与物理UID。","",
        "前5次与后5次固定模型对方向的描述见 first5_last5_subject.csv 和 first5_last5_pairs.csv。"
        "两半使用相同验证UID，不能将其解释为对未见UID的选模能力。","",
        "详表包含逐人、删一人、模型对、重复胜出分量、输入哈希及统计自检。"
        "阈值均事前固定，结果只用于描述。",""]
    p=require_report_output(OUT/"report.md");p.write_text("\n".join(lines),encoding="utf-8")
    print("PASS",flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--wait",action="store_true")
    ap.add_argument("--selfcheck",action="store_true");args=ap.parse_args()
    if args.selfcheck:
        brute_selfcheck();print("Synthetic selfcheck PASS",flush=True);return
    if args.wait:
        while not (ROOT/"completion.json").is_file():
            print("Waiting for global completion",flush=True);time.sleep(60)
    run()

if __name__=="__main__":main()

