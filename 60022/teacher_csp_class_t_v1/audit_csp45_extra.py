import csv, math, statistics as st, collections, json
from pathlib import Path
root=Path('/home/lixinli/BigSmallCollab/results/csp_all45_v1')
def read(n):
 return list(csv.DictReader((root/n).open()))
rows=read('fold_metrics.csv')
d={}
for r in rows:
 k=tuple(r[x] for x in ['dataset','big','small','arm','side','subject','seed'])
 assert k not in d
 d[k]=float(r['ba_pct'])
ds=sorted({k[0] for k in d})
pairs=sorted({k[1:3] for k in d})
def avg(xs): return st.mean(xs)
def task(ds0,b,n,arm,side):
 return avg(v for (dd,bb,nn,a,ss,sub,z),v in d.items() if (dd,bb,nn,a,ss)==(ds0,b,n,arm,side))
# recompute via grouped dictionaries
g=collections.defaultdict(list)
for (dd,bb,nn,a,ss,sub,z),v in d.items(): g[dd,bb,nn,a,ss].append(v)
g={k:avg(v) for k,v in g.items()}
for r in read('summary.csv'):
 k=tuple(r[x] for x in ['dataset','big','small','arm','side'])
 assert abs(g[k]-float(r['ba_pct']))<1e-8,(k,g[k],r)
for r in read('task_scores.csv'):
 dd,a,ss=r['dataset'],r['arm'],r['side']
 if a=='KD-gated-history':continue
 assert abs(avg(g[dd,b,n,a,ss] for b,n in pairs)-float(r['ba_pct']))<1e-8
for r in read('overall.csv'):
 scope,a,ss=r['scope'],r['arm'],r['side']
 if a=='KD-gated-history':continue
 use=[dd for dd in ds if scope=='five' or dd!='BNCI2014001']
 assert abs(avg(g[dd,b,n,a,ss] for dd in use for b,n in pairs)-float(r['ba_pct']))<1e-8
kd={}
for r in read('fold_metrics.csv'):
 if r['arm']=='KD-gated-history':
  pass
# historical KD may be a separate report row rather than folds
print('arms',sorted({k[3] for k in d}))
print('SUMMARY AND OVERALL PASS',len(d))
def win(v): return 0 if abs(v)<1e-9 else (1 if v>0 else -1)
arms=['B','X','Y','C','F']
for side in ['small','big']:
 wins=collections.Counter()
 for dd in ds:
  for b,n in pairs:
   vs=[g[dd,b,n,a,side] for a in arms]
   top=max(vs)
   if abs(vs[-1]-top)<1e-9:
    wins['unique' if sum(abs(v-top)<1e-9 for v in vs)==1 else 'tied']+=1
 print(side,'F best',dict(wins))
 for ref in ['A','B','X','Y','C']:
  dif=[g[dd,b,n,'F',side]-g[dd,b,n,ref,side] for dd in ds for b,n in pairs]
  print(side,'F-'+ref,avg(dif),dict(collections.Counter(map(win,dif))))
 for ref in ['C','Y']:
  dif=[g[dd,b,n,'F',side]-g[dd,b,n,ref,side] for dd in ds for b,n in pairs if (b,n)!=('neurogpt','ifnet')]
  print(side,'exclude neurogpt-ifnet F-'+ref,avg(dif))
 dif=[g[dd,b,n,'F',side]-g[dd,b,n,'C',side] for dd in ds for b,n in pairs if (dd,b,n)!=('AlexMI','neurogpt','ifnet')]
 print(side,'exclude AlexMI cell F-C',avg(dif))
for ref in ['A','B']:
 count=0
 for dd in ds:
  for b,n in pairs:
   if all(win(g[dd,b,n,'F',ss]-g[dd,b,n,ref,ss])==1 for ss in ['big','small']): count+=1
 print('both F-'+ref,count)
# paired task differences and intervals
crit={8:2.364624251,9:2.306004135,12:2.20098516}
for r in read('task_differences.csv'):
 dd,side,con=r['dataset'],r['side'],r['contrast']
 a,b=con.split('-')
 subs=sorted({k[5] for k in d if k[0]==dd})
 dif=[]
 for sub in subs:
  dif.append(avg(d[dd,bb,nn,a,side,sub,z]-d[dd,bb,nn,b,side,sub,z] for bb,nn in pairs for z in ['666','667','668']))
 m=avg(dif); h=crit[len(dif)]*st.stdev(dif)/math.sqrt(len(dif))
 assert abs(m-float(r['mean_pp']))<1e-8
 assert abs(m-h-float(r['ci_low']))<1e-6 and abs(m+h-float(r['ci_high']))<1e-6
print('TASK INTERVALS PASS')
