"""Frozen outer A/B/C/D paired metrics and gate audit."""
import csv
import numpy as np
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score,accuracy_score
from experiments.bidir import wcc_mlp_gate_outer_v1 as p
from experiments.storage import REPORTS_ROOT,require_report_output

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    identity=p.f.digest(p.grid.read(p.ROOT/'manifest.json'))
    rows=[]; audits=[]; paired=[]; summary=[]
    for job in p.jobs():
        p.check(p.valid(job,identity),'incomplete group')
        d,s,z=job; folder=p.folder(job); rec=p.grid.read(folder/'evaluation.json')
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:
            y=a['y']; gate=a['gate']; preds={k:a[k] for k in 'ABCD'}
            correct=preds['A']==y; dyn=preds['D']==y
            cw=correct&~dyn; wc=~correct&dyn
            balanced=lambda mask:100*float(np.mean([np.mean(mask[y==c]) for c in np.unique(y)]))
            r=dict(dataset=d,subject=s,seed=z,alpha=rec['alpha'],scale=rec['fit']['scale'])
            for k,pred in preds.items():
                r[k+'_BA']=100*balanced_accuracy_score(y,pred); r[k+'_Accuracy']=100*accuracy_score(y,pred)
            r.update(gate_mean=float(gate.mean()),gate_std=float(gate.std()),gate_min=float(gate.min()),gate_max=float(gate.max()),
                correct_to_wrong=int(cw.sum()),wrong_to_correct=int(wc.sum()),
                balanced_correct_to_wrong=balanced(cw),balanced_wrong_to_correct=balanced(wc))
            rows.append(r)
            audits.append(dict(dataset=d,subject=s,seed=z,scale=rec['fit']['scale'],gate_mean=r['gate_mean'],gate_std=r['gate_std'],
                gate_min=r['gate_min'],gate_max=r['gate_max'],theta=str(rec['fit']['theta']),
                objective=rec['fit']['objective'],iterations=rec['fit']['iterations']))
    for d in p.mlp.old.DATASETS:
        sub=sorted({r['subject'] for r in rows if r['dataset']==d})
        ds=[r for r in rows if r['dataset']==d]
        for metric in ('BA','Accuracy'):
            for method in 'ABCD':
                summary.append(dict(dataset=d,metric=metric,comparison=method,mean=float(np.mean([r[method+'_'+metric] for r in ds])),
                    ci_low='',ci_high='',wins='',ties='',losses='',seed666='',seed667='',seed668=''))
            for lhs,rhs in (('D','A'),('D','B'),('D','C'),('C','A'),('B','A')):
                diffs=[]
                for r in ds:
                    diff=r[lhs+'_'+metric]-r[rhs+'_'+metric]
                    paired.append(dict(dataset=d,subject=r['subject'],seed=r['seed'],metric=metric,comparison=lhs+'-'+rhs,difference=diff))
                for s in sub:
                    diffs.append(float(np.mean([r[lhs+'_'+metric]-r[rhs+'_'+metric] for r in ds if r['subject']==s])))
                mean=float(np.mean(diffs)); h=float(t.ppf(.975,len(sub)-1)*np.std(diffs,ddof=1)/np.sqrt(len(sub)))
                summary.append(dict(dataset=d,metric=metric,comparison=lhs+'-'+rhs,mean=mean,ci_low=mean-h,ci_high=mean+h,
                    wins=sum(v>1e-10 for v in diffs),ties=sum(abs(v)<=1e-10 for v in diffs),losses=sum(v< -1e-10 for v in diffs),
                    **{'seed'+str(z):float(np.mean([r[lhs+'_'+metric]-r[rhs+'_'+metric] for r in ds if r['seed']==z])) for z in (666,667,668)}))
    out=require_report_output(REPORTS_ROOT/'wcc_mlp_gate_outer_v1'/'report.md').parent; out.mkdir(parents=True,exist_ok=True)
    for name,data in (('fold_metrics.csv',rows),('paired_folds.csv',paired),('gate_audit.csv',audits),('summary.csv',summary)):
        write(out/name,data)
    lines=['# C-MLP 四种融合读出','', 'A 主头，B 原固定融合，C OOF 尺度匹配固定融合，D OOF 训练动态门控。','',
        '配对区间先对每位被试三个种子取均值，再计算描述性 95% t 区间。单位为百分点。','',
        '| 数据集 | 对照 | BA 差 | 95% 区间 | 胜/平/负 | 三种子差 |','|---|---|---:|---|---|---|']
    for r in summary:
        if r['metric']!='BA' or '-' not in r['comparison']: continue
        lines.append(f"| {r['dataset']} | {r['comparison']} | {r['mean']:+.2f} | [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['wins']}/{r['ties']}/{r['losses']} | {r['seed666']:+.2f}, {r['seed667']:+.2f}, {r['seed668']:+.2f} |")
    lines+=['','稳定标准为 D−A 三个种子均正且被试胜者过半。门控仅由校准集内 OOF 预测训练。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__': main()
