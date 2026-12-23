import csv,collections
from pathlib import Path
root=Path('/home/lixinli/BigSmallCollab/results/csp_all45_v1')
clone=Path('/data1/llx/BigSmallcollab/migrations/csp_all45_v1')
def read(n):return list(csv.DictReader((root/n).open()))
rows=read('fold_metrics.csv')
kd=[r for r in rows if r['arm']=='KD-gated-history']
unique={(r['dataset'],r['big'],r['small'],r['subject'],r['seed']) for r in kd}
cnt=collections.Counter(k[:3] for k in unique)
assert len(kd)==2*len(unique)
coverage=read('historical_kd_coverage.csv')
for r in coverage:
 k=tuple(r[x] for x in ['dataset','big','small'])
 assert cnt[k]==int(r['expected_folds'])
 r['verified_folds']=str(cnt[k])
for path in [root,clone/'results/csp_all45_v1']:
 with (path/'historical_kd_coverage.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=coverage[0].keys());w.writeheader();w.writerows(coverage)
p=clone/'experiments/bidir/report_csp_all45.py'
s=p.read_text();a='verified_folds=len(coverage[ds,b,n])';b='verified_folds=len(set(coverage[ds,b,n]))'
assert a in s or b in s;p.write_text(s.replace(a,b))
g={(r['dataset'],r['big'],r['small'],r['side'],r['arm']):float(r['ba_pct']) for r in read('summary.csv')}
keys={(d,b,n) for d,b,n,side,a in g}
import statistics as st
for side in ['small','big']:
 for ref in ['KD-gated-history','A','C','Y']:
  for name,subset in [('all',keys),('exclude_neurogpt_ifnet',{k for k in keys if k[1:]!=('neurogpt','ifnet')}),('exclude_AlexMI_neurogpt_ifnet',{k for k in keys if k!=('AlexMI','neurogpt','ifnet')})]:
   v=[g[*k,side,'F']-g[*k,side,ref] for k in subset]
   print(side,ref,name,st.mean(v),sum(x>1e-9 for x in v),sum(abs(x)<=1e-9 for x in v),sum(x< -1e-9 for x in v))
print('COVERAGE PASS',len(kd),len(unique),len(coverage))
