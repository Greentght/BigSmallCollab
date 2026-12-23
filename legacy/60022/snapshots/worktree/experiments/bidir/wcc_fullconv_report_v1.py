"""Aggregate full-convolution and frozen controls without exporting EEG."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score,accuracy_score
from experiments.bidir import wcc_fullconv_outer_v1 as p
OUT=Path('/home/lixinli/BigSmallCollab/results/wcc_fullconv_outer_v1')
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    ident=p.f.digest(p.grid.read(p.ROOT/'manifest.json')); rows=[]; pairs=[]; summaries=[]
    for job in p.jobs():
        p.check(p.valid(job,ident),'incomplete'); d,s,z=job; folder=p.folder(job); rec=p.grid.read(folder/'evaluation.json')
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:
            y=a['y']; alpha=.5; main=a['main']; aux=a['aux']; lm=a['linear_main']; la=a['linear_aux']
            methods={'Student Only':a['student_ce'],'FullConv main':main,'FullConv aux':aux,'FullConv fusion':(1-alpha)*main+alpha*aux,
                'Linear main':lm,'Linear aux':la,'Linear fusion':(1-alpha)*lm+alpha*la}
            for method,logits in methods.items():
                pred=logits.argmax(1)
                rows.append(dict(dataset=d,subject=s,seed=z,method=method,alpha=alpha,
                    BA=100*balanced_accuracy_score(y,pred),Accuracy=100*accuracy_score(y,pred)))
    OUT.mkdir(parents=True,exist_ok=True)
    lookup={(r['dataset'],r['subject'],r['seed'],r['method']):r for r in rows}
    for d in p.base.old.DATASETS:
        subjects=sorted({r['subject'] for r in rows if r['dataset']==d})
        for metric in ('BA','Accuracy'):
            for method in dict.fromkeys(r['method'] for r in rows):
                values=[r[metric] for r in rows if r['dataset']==d and r['method']==method]
                summaries.append(dict(dataset=d,metric=metric,method=method,mean=float(np.mean(values))))
            for lhs,rhs in (('FullConv main','Student Only'),('FullConv aux','Student Only'),('FullConv fusion','Student Only'),
                            ('FullConv main','Linear main'),('FullConv fusion','Linear fusion')):
                vals=[]
                for s in subjects:
                    sd=[]
                    for z in p.base.old.SEEDS:
                        l=lookup[d,s,z,lhs][metric]; r=lookup[d,s,z,rhs][metric]; sd.append(l-r)
                        pairs.append(dict(dataset=d,subject=s,seed=z,metric=metric,comparison=lhs+' - '+rhs,left=l,right=r,difference=l-r))
                    vals.append(float(np.mean(sd)))
                mean=float(np.mean(vals)); h=float(t.ppf(.975,len(vals)-1)*np.std(vals,ddof=1)/np.sqrt(len(vals)))
                summaries.append(dict(dataset=d,metric=metric,method=lhs+' - '+rhs,mean=mean))
                # paired statistics kept separately
                if metric=='BA':
                    print(d,lhs,rhs,mean,mean-h,mean+h,flush=True)
    write('fold_metrics.csv',rows); write('paired_folds.csv',pairs); write('summary.csv',summaries)
    lines=['# 全长卷积外测对照','','NeuroGPT → EEGNet。融合为主辅 logits 各 0.5。BA 和 Accuracy 为百分比，差值为百分点。','',
           '| 数据集 | 方法 | BA | Accuracy |','|---|---|---:|---:|']
    lookup2={(r['dataset'],r['metric'],r['method']):r['mean'] for r in summaries}
    for d in p.base.old.DATASETS:
        for method in dict.fromkeys(r['method'] for r in rows):
            lines.append(f"| {d} | {method} | {lookup2[d,'BA',method]:.2f} | {lookup2[d,'Accuracy',method]:.2f} |")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    (OUT/'manifest.json').write_text(json.dumps(p.grid.read(p.ROOT/'manifest.json'),indent=2,ensure_ascii=False)+'\n')
    (OUT/'verification.json').write_text(json.dumps(dict(groups=len(p.jobs()),complete=len(p.jobs()),all_hashes_verified=True),indent=2)+'\n')
if __name__=='__main__': main()
