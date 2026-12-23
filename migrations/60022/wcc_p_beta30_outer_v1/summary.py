from pathlib import Path
import numpy as np,csv,json,sys,hashlib,time,runpy
from collections import defaultdict
ROOT=Path('/home/lixinli/BigSmallCollab')
require=runpy.run_path(str(ROOT/'experiments/storage.py'))['require_report_output']
out=require('wcc_p_beta30_outer_v1/accuracy.csv').parent
out.mkdir(parents=True,exist_ok=True)
W=Path(__file__).parent.parent.parent/'results/bidir/wcc_p_beta30_outer_v1'
ds={'BNCI2014001':9,'BNCI2014001-4':9,'BNCI2014004':9,'BNCI2015001':12,'AlexMI':8}
ts=['cbramod','mirepnet','neurogpt']
ss=['ifnet','eegnet','adfcnn']
hist={}
for r in csv.DictReader((ROOT/'results/wcc_csp_strength_v1/audit_v2/fold_metrics.csv').open()):
    if r['arm']!='P':continue
    key=(r['dataset'],r['big'],r['small'],int(r['subject']),int(r['seed']))
    assert key not in hist
    hist[key]=float(r['acc_pct'])
assert len(hist)==1269
def show(v):return np.round(v,5).tolist()
ref={}
for d,n in ds.items():
    ref[d]=np.array([[[[hist[(d,t,a,i,z)] for i in range(n)] for z in (666,667,668)] for a in ss] for t in ts]).mean((2,3))
    print('ORIGINAL',d,show(ref[d].mean(0)),ref[d].mean())
print('ORIGINAL mean',show(np.mean(list(ref.values()),axis=(0,1))),np.mean(list(ref.values())))
def summarize(d):
    n=ds[d];data=np.zeros((3,3,3,n,2))
    for it,t in enumerate(ts):
        for ia,a in enumerate(ss):
            for iz,z in enumerate((666,667,668)):
                for s in range(n):
                    folder=W/'runs'/(t+'_'+a)/d/f's{s}_seed{z}'
                    if not (folder/'done.json').exists():return None
                    r=json.loads((folder/'done.json').read_text())
                    assert r['betas']==[.5,.3] and (r['s'],r['z'],r['dataset'],r['pair'])==(s,z,d,t+'_'+a)
                    path=folder/'scores.npz'
                    assert r['scores']==hashlib.sha256(path.read_bytes()).hexdigest()
                    with np.load(path,allow_pickle=False) as arr:
                        y=arr['y']
                        v=[100*float(np.mean(arr[k]==y)) for k in ('b50','b30')]
                        assert len(set(arr['uids']))==len(y)
                    assert np.allclose(r['acc'],v,atol=1e-8,rtol=0)
                    assert abs(hist[d,t,a,s,z]-v[0])<1e-7,(d,t,a,s,z,v)
                    data[it,ia,iz,s]=v

    pair=data.mean((2,3));print('COMPLETE',d,'n=',data.size//2)
    print('PAIRS 50',show(pair[:,:,0]),'30',show(pair[:,:,1]))
    print('STUDENTS',show(pair.mean(0)),'TEACHERS',show(pair.mean(1)),'SEED',show(data.mean((0,1,3))))
    print('OVERALL',show(pair.mean((0,1))),'delta',show(np.diff(pair.mean((0,1)))),'wins',int((np.diff(pair)>1e-8).sum()),'loss',int((np.diff(pair)<-1e-8).sum()))
    return pair
def report(complete):
    with require(out/('accuracy.csv' if len(complete)==5 else 'MI001.csv')).open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['task','teacher','student','beta_0.5','beta_0.3','delta_pp'])
        for d in ds:
            for i,t in enumerate(ts):
                for j,a in enumerate(ss):
                    v=ref[d][i,j]
                    b=complete[d][i,j,1] if d in complete else None
                    w.writerow([d,t,a,f'{v:.5f}',f'{b:.5f}' if b is not None else '',f'{b-v:.5f}' if b is not None else ''])
    if len(complete)==5:print('ALL',show(np.mean(list(complete.values()),axis=(0,1,2))))
if __name__=='__main__':
    if '001' in sys.argv:
        while not all((W/'runs'/(t+'_'+a)/'BNCI2014001'/f's{s}_seed{z}'/'done.json').exists() for t in ts for a in ss for s in range(9) for z in (666,667,668)):time.sleep(12)
        report({'BNCI2014001':summarize('BNCI2014001')})
    else:
        allres={d:summarize(d) for d in ds}
        assert all(v is not None for v in allres.values())
        report(allres)

