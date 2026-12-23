"""Additional subject-paired contrasts from the completed inner-validation summary."""
import json, statistics, hashlib
from pathlib import Path
ROOT = Path('/data1/llx/BigSmallcollab/results/bidir/wcc_global_controls_001_9pair_3seed_v1')
T = ('cbramod','mirepnet','neurogpt')
S = ('ifnet','eegnet','adfcnn')
Z = (666,667,668)
U = range(1,10)
CONTRASTS = {
 'B_fused-A':(('B_global','fused'),('A_native','main')),
 'B_main-A':(('B_global','main'),('A_native','main')),
 'B_fused-B_main':(('B_global','fused'),('B_global','main')),
 'G_fused-F_fused':(('G_global_fc','fused'),('F_pooled','fused')),
}
def stats(v):
    m=statistics.mean(v); h=2.3060041350333704*statistics.stdev(v)/3
    return dict(mean=m, ci_low=m-h, ci_high=m+h, positive=sum(x>1e-9 for x in v),
                tie=sum(abs(x)<=1e-9 for x in v), negative=sum(x< -1e-9 for x in v), subject_values=v)
def main():
    raw=(ROOT/'summary_input.json').read_bytes(); sha=hashlib.sha256(raw).hexdigest()
    audit=json.loads((ROOT/'summary_audit.json').read_text()); assert sha==audit['summary_input_sha256']
    data=json.loads(raw); assert data['meta']['scope']=='inner_validation'
    ix={(r['teacher'],r['student'],r['subject'],r['seed'],r['arm'],r['head']):r for r in data['runs']}
    assert len(ix)==len(data['runs'])
    def get(t,s,u,z,arm,head,metric):
        r=ix[('shared' if arm=='A_native' else t,s,u,z,arm,head)]
        assert r['scope']=='inner_validation' and r['train_n']==29 and r['val_n']==14
        return r[metric]
    result=[]
    for metric in ('balanced_accuracy_percent','accuracy_percent'):
        for name,(a,b) in CONTRASTS.items():
            pairs={}
            for t in T:
                for s in S:
                    pairs[t,s]=[statistics.mean(get(t,s,u,z,*a,metric)-get(t,s,u,z,*b,metric) for z in Z) for u in U]
                    result.append(dict(scope='pair',teacher=t,student=s,contrast=name,metric=metric,**stats(pairs[t,s])))
            for s in S:
                v=[statistics.mean(pairs[t,s][i] for t in T) for i in range(9)]
                result.append(dict(scope='student',teacher='all',student=s,contrast=name,metric=metric,**stats(v)))
            v=[statistics.mean(pairs[t,s][i] for t in T for s in S) for i in range(9)]
            result.append(dict(scope='overall',teacher='all',student='all',contrast=name,metric=metric,**stats(v)))
    out=dict(scope='inner_validation',source_sha256=sha,aggregation='Seeds averaged within subject, then equal teacher/student means, 95% t CI across 9 subjects.',results=result)
    (ROOT/'additional_paired_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in result:
        if r['scope']=='overall' or (r['scope']=='student' and r['contrast'] in ('B_fused-A','G_fused-F_fused')):
            print(r['metric'],r['contrast'],r['student'],round(r['mean'],4),[round(r[k],4) for k in ('ci_low','ci_high')],(r['positive'],r['tie'],r['negative']),flush=True)
if __name__=='__main__': main()
