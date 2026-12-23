"""Fixed equal logit fusion on archived outer predictions."""
import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,accuracy_score
from experiments.bidir import wcc_fullconv_outer_v1 as p
from experiments.bidir import wcc_mlp_outer_v1 as mlp
OUT=Path('/home/lixinli/BigSmallCollab/results/wcc_fullconv_outer_v1')
def main():
    rows=[]; sources=[]
    for d,s,z in p.jobs():
        lp=p.grid.folder(('neurogpt',d,s,z))/'predictions.npz'
        mp=mlp.folder((d,s,z))/'predictions.npz'
        with np.load(lp,allow_pickle=False) as l,np.load(mp,allow_pickle=False) as m:
            assert np.array_equal(l['y'],m['y']) and np.array_equal(l['uids'],m['uids'])
            y=l['y']
            methods={'Student Only':l['eegnet_ce'],'Linear main':l['eegnet_main'],'Linear aux':l['eegnet_aux'],
                     'Linear fusion':.5*l['eegnet_main']+.5*l['eegnet_aux'],
                     'MLP main':m['main'],'MLP aux':m['aux'],'MLP fusion':.5*m['main']+.5*m['aux']}
            for name,logits in methods.items():
                pred=logits.argmax(1)
                rows.append(dict(dataset=d,subject=s,seed=z,method=name,alpha=.5,
                      BA=100*balanced_accuracy_score(y,pred),Accuracy=100*accuracy_score(y,pred)))
        sources.append(dict(dataset=d,subject=s,seed=z,linear_sha=p.f.sha(lp),mlp_sha=p.f.sha(mp)))
    OUT.mkdir(parents=True,exist_ok=True)
    def write(name,rs):
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    write('equal_historical_folds.csv',rows)
    summary=[]
    for d in p.base.old.DATASETS:
        for name in dict.fromkeys(r['method'] for r in rows):
            rr=[r for r in rows if r['dataset']==d and r['method']==name]
            summary.append(dict(dataset=d,method=name,BA=float(np.mean([r['BA'] for r in rr])),
                                Accuracy=float(np.mean([r['Accuracy'] for r in rr]))))
    write('equal_historical_summary.csv',summary)
    (OUT/'equal_historical_provenance.json').write_text(json.dumps(dict(alpha=.5,groups=len(sources),sources=sources),indent=2)+'\n')
    print('Historical equal fusion:',len(sources),'groups',len(rows),'rows',flush=True)
if __name__=='__main__': main()

