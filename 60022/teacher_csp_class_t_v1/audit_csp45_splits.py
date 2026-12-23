import sys,os,collections,json
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,'/data1/llx/BigSmallcollab/migrations/csp_all45_v1')
from experiments.bidir import csp_all45_train as p
import numpy as np
counts=collections.defaultdict(set); unique={}
for j in p.jobs():
 if j['arm']!='B':continue
 with np.load(p.folder(j)/'result.npz',allow_pickle=False) as v:
  tu,eu,ty,ey=(v[k] for k in ('train_uid','test_uid','train_y','test_y'))
  assert len(tu)==len(ty) and len(eu)==len(ey) and not set(tu)&set(eu)
  key=(j['ds'],j['s'],j['z'])
  val=(len(ty),len(ey),p.f.uid_hash(tu),p.f.uid_hash(eu))
  if key in unique:assert unique[key]==val
  unique[key]=val
  counts[j['ds']].add(val[:2])
print('SPLIT COUNTS PASS',len(unique),json.dumps({k:sorted(v) for k,v in counts.items()}))
