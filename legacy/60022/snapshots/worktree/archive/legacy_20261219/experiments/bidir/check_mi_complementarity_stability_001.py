"""Independent calibration-only stability check."""
import csv, hashlib, itertools
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from experiments.storage import require_report_output

SOURCE=Path("results/mi_disagreement_eeg_001_3seed_v1/pairs.csv")
OUT=Path("results/mi_complementarity_stability_001_v1/check")
SHA="028e22255a7b548fd257936809b2a7b5adf7461d3688f64f78e797cf562d3506"
PAIRS=list(itertools.product(range(3),range(3,6)))
DISJOINT=[(a,b) for a in PAIRS for b in PAIRS if a[0]!=b[0] and a[1]!=b[1]]
CANDIDATES=[[(p,p) for p in PAIRS],DISJOINT]
DEN=[len(c) for c in CANDIDATES]
SCORES=[{p:((m>>p[0])&1)-((m>>p[1])&1) for p in PAIRS} for m in range(64)]
KERNEL={(m,n):tuple(sum(SCORES[m][p]*SCORES[n][q] for p,q in c) for c in CANDIDATES)
        for m in range(64) for n in range(64)}

def boolean(s):
    if s in ("True","true","1"):return 1
    if s in ("False","false","0"):return 0
    raise ValueError("Invalid correctness")

def load():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SHA:raise ValueError("Source SHA mismatch")
    records={};ts=set();ss=set();seen=set();labels={}
    with SOURCE.open(newline="") as f:
        for r in csv.DictReader(f):
            sub,seed,uid,y=int(r["subject"]),int(r["seed"]),r["uid"],int(r["true_label"])
            t,s=r["teacher"],r["student"];ts.add(t);ss.add(s)
            ident=(sub,seed,uid,t,s)
            if ident in seen:raise ValueError("Duplicate pair")
            seen.add(ident)
            if (sub,uid) in labels and labels[sub,uid]!=y:raise ValueError("UID label changed")
            labels[sub,uid]=y
            tc,sc=boolean(r["teacher_correct"]),boolean(r["student_correct"])
            if tc!=int(int(r["teacher_pred"])==y) or sc!=int(int(r["student_pred"])==y):
                raise ValueError("Correctness differs from truth")
            group=("both_correct" if tc and sc else "teacher_only" if tc else "student_only" if sc else "both_wrong")
            if group!=r["group"]:raise ValueError("Four-cell mismatch")
            rec=records.setdefault((sub,seed,uid),{"y":y,"t":{},"s":{},"pairs":set()})
            for role,model,c in (("t",t,tc),("s",s,sc)):
                if model in rec[role] and rec[role][model]!=c:raise ValueError("Opponent-dependent correctness")
                rec[role][model]=c
            rec["pairs"].add((t,s))
    ts,ss=sorted(ts),sorted(ss)
    if (len(ts),len(ss),len(seen),len(records),len(labels))!=(3,3,3402,378,324):
        raise ValueError("Coverage mismatch")
    for r in records.values():
        if r["pairs"]!=set(itertools.product(ts,ss)):raise ValueError("Incomplete 3x3")
        r["mask"]=sum(r["t"][t]<<i for i,t in enumerate(ts))+sum(r["s"][s]<<(i+3) for i,s in enumerate(ss))
    byuid=defaultdict(list)
    for (sub,seed,uid),r in records.items():byuid[sub,uid].append((seed,r))
    rep={k:sorted(v,key=lambda x:x[0]) for k,v in byuid.items() if len(v)==2}
    if Counter(map(len,byuid.values()))!={1:270,2:54} or set(Counter(k[0] for k in rep).values())!={6}:
        raise ValueError("Repeated UID coverage mismatch")
    return records,rep,ts,ss

def pools(records,strict):
    out=defaultdict(Counter);node={}
    for (sub,seed,uid),r in records.items():
        k=(sub,seed,r["y"],r["mask"].bit_count()) if strict else (sub,seed,r["y"])
        out[k][r["mask"]]+=1;node[sub,seed,uid]=k
    return out,node

def marginal(rep,pool,node):
    result={}
    for (sub,uid),((s1,r1),(s2,r2)) in rep.items():
        p,q=pool[node[sub,s1,uid]],pool[node[sub,s2,uid]]
        den=sum(p.values())*sum(q.values())
        val=[Fraction(0),Fraction(0)];support=[set(),set()]
        for m,c in p.items():
            for n,d in q.items():
                for j,v in enumerate(KERNEL[m,n]):
                    val[j]+=Fraction(c*d*v,den);support[j].add(v)
        result[sub,uid]=(KERNEL[r1["mask"],r2["mask"]],val,support)
    return result

def directional(rep):
    cells=Counter();second=Counter();first=0
    for _,((s1,r1),(s2,r2)) in rep.items():
        a,b=SCORES[r1["mask"]],SCORES[r2["mask"]]
        for p in PAIRS:
            if not a[p]:continue
            first+=1
            if b[p]:cells[("T" if a[p]>0 else "S","T" if b[p]>0 else "S")]+=1
            else:second["both_correct" if ((r2["mask"]>>p[0])&1) and ((r2["mask"]>>p[1])&1) else "both_wrong"]+=1
    return cells,second,first

def options(counter,k,cap=10000):
    counts=counter.copy();out=[];path=[]
    def rec(weight):
        if len(out)>cap:return
        if len(path)==k:out.append((tuple(path),weight));return
        for m in sorted(counts):
            n=counts[m]
            if n:
                counts[m]-=1;path.append(m);rec(weight*n);path.pop();counts[m]+=1
                if len(out)>cap:return
    rec(1)
    return out if len(out)<=cap else None

def conv(a,b):
    c=Counter()
    for x,n in a.items():
        for y,m in b.items():c[x+y]+=n*m
    return c

def exact(rep,pool,node,cap=500000,total_cap=2000000):
    slots=defaultdict(set);edges=[];adj=defaultdict(set)
    for (sub,uid),((s1,r1),(s2,r2)) in rep.items():
        a,b=node[sub,s1,uid],node[sub,s2,uid]
        slots[a].add(uid);slots[b].add(uid);edges.append((a,uid,b,uid))
        adj[a].add(b);adj[b].add(a)
    comps=[];visited=set()
    for start in slots:
        if start in visited:continue
        stack=[start];comp=set()
        while stack:
            v=stack.pop()
            if v in comp:continue
            comp.add(v);stack.extend(adj[v]-comp)
        visited.update(comp);comps.append(sorted(comp))
    opts={};sizes=[]
    for comp in comps:
        size=1
        for k in comp:
            u=sorted(slots[k]);o=options(pool[k],len(u))
            if o is None:return None,{"reason":"group assignment cap","components":len(comps)}
            opts[k]=(u,o);size*=len(o)
        sizes.append(size)
    if max(sizes)>cap or sum(sizes)>total_cap:
        return None,{"reason":"component enumeration exceeds quick-check cap","components":len(comps),
                     "max_component_states":max(sizes),"total_component_states":sum(sizes)}
    global_d=[Counter({0:1}),Counter({0:1})]
    for comp in comps:
        ce=[e for e in edges if e[0] in comp];dist=[Counter(),Counter()]
        for combo in itertools.product(*(opts[k][1] for k in comp)):
            assign={};weight=1
            for k,(vals,w) in zip(comp,combo):
                u,_=opts[k];weight*=w
                for uid,m in zip(u,vals):assign[k,uid]=m
            v=[0,0]
            for a,u,b,z in ce:
                f,c=KERNEL[assign[a,u],assign[b,z]];v[0]+=f;v[1]+=c
            for j in (0,1):dist[j][v[j]]+=weight
        for j in (0,1):global_d[j]=conv(global_d[j],dist[j])
    return global_d,{"components":len(comps),"max_component_states":max(sizes),"total_component_states":sum(sizes)}

def write(name,text):
    p=require_report_output(OUT/name);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding="utf-8")

def main():
    require_report_output(OUT/"report.md").parent.mkdir(parents=True,exist_ok=True)
    records,rep,ts,ss=load()
    ps,ns=pools(records,True);pl,nl=pools(records,False)
    strict=marginal(rep,ps,ns);loose=marginal(rep,pl,nl)
    cells,second,first=directional(rep)
    N=len(rep)
    obs=[Fraction(100*sum(r[0][j] for r in strict.values()),N*DEN[j]) for j in (0,1)]
    lines=["# 校准内胜负稳定性独立核验","",
        "源 SHA-256 "+SHA+"。教师 "+", ".join(ts)+"，学生 "+", ".join(ss)+"。",
        "仅使用历史配对表。每个被试×种子×UID 的六模型正确性各保留一次，核对九个对手组合一致。",
        f"378 条内验证记录，324 个物理 UID，54 个重复 UID，每人 6 个。",
        f"四格为大→大 {cells['T','T']}、小→小 {cells['S','S']}、大→小 {cells['T','S']}、小→大 {cells['S','T']}。",
        f"首次分歧 {first} 个试次×模型对，第二次均对 {second['both_correct']}、均错 {second['both_wrong']}、仍分歧 {sum(cells.values())}。",
        "方向以较小种子为首次。四格用于描述，模型对重复不作为独立样本。","",
        "## 观察值与解析对照","",
        "单位为每100个比较机会的净同向次数。先平均每条 UID 的9对，随后每人6条，最后9人等权。换架构时第二次只用其余两大与两小的4对，两种验证方向等权。","",
        "| 比较 | 观察值 | 严格期望 | 超额 | 宽松期望 | 超额 |",
        "|---|---:|---:|---:|---:|---:|"]
    detail={}
    for j,name in enumerate(("固定模型对","更换两侧架构")):
        exs=100*sum(r[1][j] for r in strict.values())/(N*DEN[j])
        exl=100*sum(r[1][j] for r in loose.values())/(N*DEN[j])
        lines.append(f"| {name} | {float(obs[j]):+.6f} | {float(exs):+.6f} | {float(obs[j]-exs):+.6f} | {float(exl):+.6f} | {float(obs[j]-exl):+.6f} |")
        for kind,data in (("严格",strict),("宽松",loose)):
            variable=[k for k,r in data.items() if len(r[2][j])>1]
            bounds=[(min(r[2][j]),max(r[2][j])) for r in data.values()]
            bs=Counter(k[0] for k in variable)
            low=Fraction(100*sum(v[0] for v in bounds),N*DEN[j])
            high=Fraction(100*sum(v[1] for v in bounds),N*DEN[j])
            detail[j,kind]=(len(variable),bs,float(low),float(high))
    lines+=["","## 可交换性与范围","",
        "严格池按被试、种子、真手别、六模型正确总数分层。宽松池去掉正确总数。每个池包含目标自身和所有不可交换记录。各种子独立，按池内模式出现次数计算两侧笛卡尔积期望。",
        "理论单项得分范围为 −100 至 +100。以下范围为逐 UID 可达上下界之和，跨 UID 共享置换池时未必能同时达到。",""]
    for j,name in enumerate(("固定模型对","更换两侧架构")):
        for kind in ("严格","宽松"):
            n,bs,lo,hi=detail[j,kind]
            lines.append(f"- {name}，{kind}池：{n}/54 条 UID 可改变该项得分，覆盖 {len(bs)} 人。各人条数 {dict(sorted(bs.items()))}。边际范围 [{lo:+.6f}, {hi:+.6f}]。")
    lines+=["","## 双方重复胜出的分量","","| 比较 | 分量 | 观察 | 严格期望 | 超额 | 宽松期望 |","|---|---|---:|---:|---:|---:|"]
    for j,name in enumerate(("固定模型对","更换两侧架构")):
        candidates=CANDIDATES[j]
        for label,sign in (("大模型重复胜出",1),("小模型重复胜出",-1)):
            observed=0;expect=[Fraction(0),Fraction(0)]
            for (sub,uid),((s1,r1),(s2,r2)) in rep.items():
                observed+=sum(SCORES[r1["mask"]][p]==sign and SCORES[r2["mask"]][q]==sign for p,q in candidates)
                for k,(pool,node) in enumerate(((ps,ns),(pl,nl))):
                    a=pool[node[sub,s1,uid]];b=pool[node[sub,s2,uid]];den=sum(a.values())*sum(b.values())
                    expect[k]+=sum(Fraction(c*d*sum(SCORES[m][p]==sign and SCORES[n][q]==sign for p,q in candidates),den) for m,c in a.items() for n,d in b.items())
            scale=Fraction(100,N*len(candidates));o=observed*scale;e=expect[0]*scale;l=expect[1]*scale
            lines.append(f"| {name} | {label} | {float(o):.6f} | {float(e):.6f} | {float(o-e):+.6f} | {float(l):.6f} |")
    dist,info=exact(rep,ps,ns)
    lines+=["","## 严格池精确零分布","",f"枚举规模信息 {info}。"]
    if dist is None:
        lines.append("快速枚举超过预设计算上限，保留解析期望，未执行大规模枚举。")
    else:
        lines.append("按共享置换池连通分量枚举不放回分配并卷积。保留所有模式的重复次数权重。精确尾概率只用于数值复核。")
        with require_report_output(OUT/"strict_exact_distribution.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["comparison","integer_numerator","score_per_100","probability"])
            for j,name in enumerate(("fixed","different_architectures")):
                total=sum(dist[j].values());ob=sum(r[0][j] for r in strict.values())
                p=Fraction(sum(v for k,v in dist[j].items() if k>=ob),total)
                mean=Fraction(sum(k*v for k,v in dist[j].items()),total)*Fraction(100,N*DEN[j])
                analytical=100*sum(r[1][j] for r in strict.values())/(N*DEN[j])
                if mean!=analytical:raise ValueError("Exact and analytic expectation differ")
                for k,v in sorted(dist[j].items()):
                    w.writerow([name,k,float(Fraction(100*k,N*DEN[j])),float(Fraction(v,total))])
                lines.append(f"- {('固定模型对','更换两侧架构')[j]}：上尾含平局精确概率 {float(p):.9f}，分布支持 {len(dist[j])} 点。")
    lines+=["","预设的 50,000 次随机置换及两项 Holm 校正由主实现报告。宽松结果用于敏感性分析。训练划分与随机性同时变化，结论限于这两种变化共同作用的稳定性。",""]
    write("report.md","\n".join(lines))
    print("\n".join(lines),flush=True)

if __name__=="__main__":main()

