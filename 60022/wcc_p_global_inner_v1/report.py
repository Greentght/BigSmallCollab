from dispatch import *
import numpy as np,itertools,csv
from functools import lru_cache
import runpy
require_report_output=runpy.run_path('/home/lixinli/BigSmallCollab/experiments/storage.py')['require_report_output']
beta=[30,40,50,60,70]
grid=list(itertools.product([1,2,4],[25,50,75],[0,1],beta))
P0=(4,50,0,50)
ds=list(p.DATASETS)
eps=1e-9
out=require_report_output('wcc_p_global_inner_v1/report.md').parent
out.mkdir(parents=True,exist_ok=True)
def put(name,doc):
    writejson(require_report_output(out/name),doc)
@lru_cache(None)
def load(z,t,l):
    result={}
    for d,n in p.DATASETS.items():
        rows=[]
        for s in range(n):
            split=sha(K/d/f'{s}_{z}'/'split.json')
            for teacher in p.TEACHERS:
                g=(teacher,d,s,z)
                for a in p.STUDENTS:
                    root=path(g,a,[t,l])
                    rec=p.read(root/'done.json')
                    key=rec['identity']['key']
                    check((key['t'],key['ds'],key['s'],key['z'])==g and key['split']==split,'run identity')
                    check(key['worker']==sha(B/'worker.py') and rec['student']==a and rec['tau']==t and rec['lam']==l/100,'recipe')
                    check(rec['error']<1e-4 and rec['scores']==sha(root/'scores.npz') and rec['train_sha']==sha(root/'train.json'),'artifacts')
                    if [t,l]!=base[0]:
                        anchor=path(g,a,base[0])
                        check(p.read(anchor/'done.json')['identity']==rec['identity'],'unpaired targets')
                        left,right=[p.read(k/'train.json') for k in [root,anchor]]
                        for k in ['model','params','prep','head_lr','protocol','architecture','environment']:
                            check(left[k]==right[k],f'paired mismatch {root} {k}')
                    rows.append(rec['acc']+rec['ba']+[rec['main'],rec['aux'],rec['scale']])
        result[d]=np.asarray(rows).reshape(n,3,3,23)
        check(np.isfinite(result[d]).all(),'nonfinite')
    return result
def data(c,seeds,offset=0):
    t,l,mode,b=c
    idx=offset+mode*5+beta.index(b) if offset<20 else offset
    return [np.mean([load(z,t,l)[d][...,idx] for z in seeds],axis=0) for d in ds]
def cells(a):return np.array([v.mean(0) for v in a])
def stat(a):
    return dict(mean=float(a.mean()),tasks=dict(zip(ds,a.mean((1,2)).tolist())),
        teachers=dict(zip(p.TEACHERS,a.mean((0,2)).tolist())),students=dict(zip(p.STUDENTS,a.mean((0,1)).tolist())),
        excluding_alex=float(a[:-1].mean()),tasks_up=int((a.mean((1,2))>eps).sum()),cells_up=int((a>eps).sum()),
        worst=float(a.min()))
def four(c):return [P0,P0[:2]+c[2:],c[:2]+P0[2:],c]
def measure(c,seeds):
    a,b,h,d=[cells(data(k,seeds)) for k in four(c)]
    return {k:stat(v) for k,v in zip(['P0','P1','P2','P3','P1-P0','P2-P0','P3-P0','P3-P2','interaction'],[a,b,h,d,b-a,h-a,d-a,d-h,d-h-b+a])}

def choose(scores):
    eligible=[c for c,d in scores.items() if c[2:]==(0,50) and d['mean']>eps and d['tasks_up']>=3]
    if not eligible:return None
    top=max(scores[k]['mean'] for k in eligible)
    def rule(c):
        t,l,m,b=c
        return (sum(i!=j for i,j in zip(c,P0)),m,abs(b-50),abs(t-4),abs(l-50),grid.index(c))
    return min((k for k in eligible if scores[k]['mean']>=top-eps),key=rule)
def ci(c,seeds):
    rng=np.random.default_rng(666)
    a=data(c,seeds);b=data(P0,seeds)
    draws={}
    parts=[]
    for i,(x,y) in enumerate(zip(a,b)):
        n=len(x);j=0 if i==1 else i
        if j not in draws:draws[j]=rng.integers(n,size=(20000,n))
        parts.append((x-y).mean((1,2))[draws[j]].mean(1))
    return np.percentile(np.mean(parts,0),[2.5,97.5]).tolist()
def table(c,seeds,name):
    stats=measure(c,seeds)
    stats['BA']={'P'+str(i):stat(cells(data(k,seeds,10))) for i,k in enumerate(four(c))}
    for k,i in [('main',20),('aux',21)]:
        stats[k]=stat(cells(data(c,seeds,i)))
    stats['scale_percentiles_0_25_50_75_100']=np.percentile(np.concatenate([a.ravel() for z in seeds for a in data(c,[z],22)]),[0,25,50,75,100]).tolist()
    raw=c[:2]+(0,50)
    stats['std_minus_raw_at_half']=stat(cells(data(c[:2]+(1,50),seeds))-cells(data(raw,seeds)))
    with require_report_output(out/f'{name}.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['task','teacher','student','P0','P1','P2','P3','P3-P0','BA0','BA1','BA2','BA3'])
        arrays=[cells(data(k,seeds,offset)) for offset in [0,10] for k in four(c)]
        for i,j,h in np.ndindex(5,3,3):
            vals=[a[i,j,h] for a in arrays]
            writer.writerow([ds[i],p.TEACHERS[j],p.STUDENTS[h],*vals[:4],vals[3]-vals[0],*vals[4:]])
    put(name+'.json',stats)
    return stats
def decision(candidate,passed,**kwargs):
    doc=dict(selected=candidate if passed else P0,challenger_passed=bool(passed),updated_final=False,
             scope='inner validation only',**kwargs)
    put('decision.json',doc)
    writejson(W/'decision.json',doc)
def select():
    ref=cells(data(P0,[666]))
    scores={c:stat(cells(data(c,[666]))-ref) for c in grid}
    put('screen.json',[dict(tau=t,kd=l/100,standardize=bool(m),beta=b/100,
        ACC=stat(cells(data((t,l,m,b),[666]))),BA=stat(cells(data((t,l,m,b),[666],10))),delta=d) for (t,l,m,b),d in scores.items()])
    c=choose(scores)
    doc=dict(candidate=c,keys=['tau','100lambda','standardize','100beta'],selection_seed=666,eligible_readout="raw_equal",readout_policy_revision="20261223_after_MI001_exploratory_comparison",report=sha(__file__),grid=sha(out/'screen.json'))
    lock=W/'choice.json'
    if lock.exists():check(p.read(lock)==json.loads(json.dumps(doc)),'choice changed')
    else:writejson(lock,doc)
    put('choice.json',doc)
    table(c or P0,[666],'screen666')
    if not c:decision(None,False,reason='no eligible challenger')

def confirm():
    lock=p.read(W/'choice.json')
    check(lock['report']==sha(__file__) and lock['grid']==sha(out/'screen.json'),'selection lock')
    c=tuple(lock['candidate'])
    check(c[2:]==(0,50),"only raw equal fusion can be confirmed")
    split=[table(c,[z],f'confirm{z}')['P3-P0']['mean'] for z in [667,668]]
    res=table(c,[667,668],'confirm')['P3-P0']
    table(c,[666,667,668],'all_seeds_including_selection')
    passed=min(split)>eps and res['tasks_up']>=3 and res['cells_up']>=23 and min(res['students'].values())>=-eps
    decision(c,passed,seed_deltas=split,combined=res,paired_CI95=ci(c,[667,668]))
def test():
    check(len(grid)==90 and choose({P0:dict(mean=0,tasks_up=0)}) is None,'empty selection')
    check(choose({k:dict(mean=1,tasks_up=4) for k in grid if k!=P0})==(4,25,0,50),'tie')
    global load
    real=load
    def fake(z,t,l):
        return {d:np.broadcast_to(np.arange(23,dtype=float),(n,3,3,23)) for d,n in p.DATASETS.items()}
    load=fake
    check(measure((4,25,1,50),[667,668])['P3-P0']['cells_up']==45,'cell aggregation')
    check(ci((4,25,1,50),[667,668])==[5.,5.],'ci')
    load=real
    counts=p.DATASETS
    p.DATASETS={'BNCI2014001':1}
    a=load(666,4,50)['BNCI2014001']
    check(a.shape==(1,3,3,23),'pilot')
    p.DATASETS=counts
    for g in groups(666)[:3]:
        for s in p.STUDENTS:
            root=path(g,s,base[0])
            d=p.read(root/'done.json')
            r=p.read(root/'train.json')
            check(len(r['history'])==100 and r['module']['temperature']==4 and r['module']['kd_weight']==.5,'training')
            with np.load(root/'scores.npz',allow_pickle=False) as f:
                check(set(f['train']).isdisjoint(f['val']) and len(f['val'])==13,'split')
                scale=f['main_train'].astype(float).std()/f['aux_train'].astype(float).std()
                check(abs(d['scale']-scale)<1e-8,'std')
                for i,(m,b) in enumerate(itertools.product([1.,scale],beta)):
                    x=(1-b/100)*f['main_val']+m*b/100*f['aux_val']
                    check(abs((x.argmax(1)==f['y_val']).mean()*100-d['acc'][i])<eps,'replay')
    print('PASS selection, bootstrap, 9 pilot training traces and 90 score replays')
if __name__=='__main__':dict(select=select,confirm=confirm,test=test)[sys.argv[1]]()

