from pathlib import Path
import csv,json,os,copy,collections,math
from experiments.records import identity,archive_sources,write,ARTIFACTS
from experiments.registry import Registry,MI
from experiments.storage import require_report_output
x=Path(os.environ['X'])
out=Path(os.environ['O'])
reports=require_report_output('wcc_explicit_lr_v1/folds.csv').parent
reports.mkdir(exist_ok=True)
def rows(q):
    return csv.DictReader(Path('results',q+'.csv').open(encoding='utf-8-sig'))
r=Registry()
for a in json.loads((x/'old_plans.json').read_text()):
    m,d,k=[a[f] for f in ('method','dataset','key')]
    b=r.resolve(m,d,k)
    for v in (a,b):
        for f in ('source','source_config_sha256','config_sha256'):v.pop(f)
    p=a['params']
    assert p.pop('low_shot_lr_ref_trials')==40
    lr=a['native'][k.split('_')[1]]['lr']*p.pop('head_lr_mult')
    if d=='AlexMI':
        lr=.0013333333333333335 if k.endswith('_ifnet') else .05
        p['probe_lr']=.001
    p['aux_head_lr']=lr
    assert a==b,(m,d,k)
print("135 entries: only expected LR changes")
old={}
for m,f,arm in [('wcc','wcc_csp_windows_v1/fold_metrics','B'),('wcc_p','wcc_csp_strength_v1/audit_v2/fold_metrics','P')]:
    for v in rows(f):
        if v['arm']!=arm:continue
        key=m,v['dataset'],v['big']+'_'+v['small'],int(v['subject'])+1,int(v['seed'])
        assert key not in old
        old[key]=float(v['acc_pct'])
assert len(old)==2538
jobs=[]
for v in rows('wcc_final_all45_100_v1/reuse_audit'):
    j=json.loads(v['job'])
    d,k,s,z=j['dataset'],j['pair'],j['subject']+1,j['seed']
    h=ARTIFACTS/'bidir/wcc_csp_strength_v1/runs'/k/d/f's{s-1}_seed{z}/P/resolved_identity.json'
    ident=json.loads(h.read_text())
    rates=(float(v['actual_effective_head_lr']),float(v['actual_effective_probe_lr']))
    assert int(v['n_cal'])==ident['n_cal'] and all(math.isclose(i,j,rel_tol=1e-12) for i,j in zip(rates,(ident['effective_head_lr'],ident['effective_probe_lr']))),(d,k,s,z,rates)
    a,b=[r.resolve(m,d,k) for m in ['wcc','wcc_p']]
    assert a['native']==b['native'] and a['protocol']==b['protocol'] and a['fusion']==b['fusion'] and dict(a['params'],csp_strength=2.)==b['params'],(d,k)
    for recipe in (a,b):
        m=recipe['method']
        p=recipe['params']
        change=rates!=(p['aux_head_lr'],p['probe_lr'])
        assert change==((d=='AlexMI' and not k.endswith('_ifnet')) or (d=='BNCI2014004' and s==2)),(m,d,k,s,z,rates,p)
        jobs.append(dict(method=m,dataset=d,key=k,subject=s,seed=z,old_acc=old.pop((m,d,k,s,z)),old_head=rates[0],old_probe=rates[1],aux_head_lr=p['aux_head_lr'],probe_lr=p['probe_lr'],changed=change,sha=recipe['config_sha256'],n_cal=ident['n_cal'],id=f'fixedlr1_{m}_{d}_{k}_{s}_{z}'))
assert not old and sum(j['changed'] for j in jobs)==342
print(collections.Counter((j['method'],j['dataset'],j['changed']) for j in jobs))
code=identity()
archive_sources(code)
write(out/'manifest.json',dict(archive=code['archive_sha256'],jobs=jobs))
print("ready")

