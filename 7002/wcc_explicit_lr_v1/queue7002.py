import os,sys,json,time,subprocess,csv,statistics,fcntl,collections
from pathlib import Path
from experiments.records import ARTIFACTS,identity
from experiments.storage import require_report_output
from experiments.registry import digest
from experiments.dispatch import shared_workers,snapshot
out=Path(os.environ['O'])
lock=(out/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
report=require_report_output('wcc_explicit_lr_v1/progress.json').parent
def read(p):return json.loads(p.read_text())
def put(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
    t.replace(p)
def table(name,rows):
    p=report/(name+'.csv')
    t=p.with_suffix('.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t.replace(p)
data=read(out/'manifest.json')
assert identity()['archive_sha256']==data['archive']
jobs=data['jobs']
todo=sorted([j for j in jobs if j['changed']],key=lambda j:(j['seed'],j['subject'] if j['dataset']=='AlexMI' else 1,j['key'].split('_')[0],j['dataset'],j['key'],j['method']!='wcc_p'))
done={}
def folder(j):
    prior=Path(os.environ['X'])/j['id']
    return prior if prior.is_dir() else ARTIFACTS/'runs'/j['id']
def validate(j):
    root=folder(j)
    a=read(root/'completed.json')
    assert a['config_sha256']==j['sha'] and all(j[k]==a[k] for k in ['dataset','method','subject','seed','key'])
    assert a['metric']=='accuracy' and a['fusion_mode']=='raw_equal' and a['run_id']==j['id']
    assert read(root/'sources.json')['archive_sha256']==data['origin_archive' if root.parent==Path(os.environ['X']) else 'archive']
    tr=read(root/'trace.json')
    assert len(tr['calibration_uids'])==j['n_cal']
    t,s=j['key'].split('_')
    assert tr['models'][t]['probe_lr']==j['probe_lr'] and tr['models'][s]['head_lr']==j['aux_head_lr']
    assert len(tr['test_uids'])==(28 if j['dataset']=='AlexMI' else 84)
    peer=j['id'].replace('_wcc_p_','_wcc_') if j['method']=='wcc_p' else j['id'].replace('_wcc_','_wcc_p_')
    if peer in done:
        ref=read(folder({'id':peer})/'trace.json')
        for field in ['arrays','calibration_uids','test_uids','source']:assert ref[field]==tr[field],field
        for name in [t,s]:
            for field in ['initial_model_sha256','order_sha256']:
                assert ref['models'][name][field]==tr['models'][name][field],field
        assert tr['models'][t]['targets_sha256']==ref['models'][t]['targets_sha256']
    done[j['id']]=a['metrics']['fused']
def export():
    full=[]
    for j in jobs:
        v=done.get(j['id']) if j['changed'] else j['old_acc']
        full.append(dict(j,server=('60022' if folder(j).parent==Path(os.environ['X']) or not j['changed'] else '7002'),status=('reused' if not j['changed'] else 'complete' if v!=None else 'pending'),accuracy=v,delta_pp=None if v==None else v-j['old_acc']))
    table('folds',full)
    rows=[]
    avg=statistics.mean
    for m in ['wcc_p','wcc']:
        for d in ['AlexMI','BNCI2014004','BNCI2014001','BNCI2014001-4','BNCI2015001']:
            for s in ['all','adfcnn','eegnet','ifnet']:
                a=[v for v in full if v['method']==m and v['dataset']==d and (s=='all' or v['key'].endswith(s))]
                b=[v for v in a if v['status']!='pending']
                def score(k):return avg(avg(v[k] for v in a if v['seed']==z) for z in [666,667,668])
                ok=len(a)==len(b)
                rows.append(dict(method=m,dataset=d,student=s,complete=len(b),expected=len(a),reused=sum(v['status']=='reused' for v in a),old_acc=score('old_acc'),new_acc=score('accuracy') if ok else None,delta_pp=score('delta_pp') if ok else None))
    table('summary',rows)
active={}
pending=[]
for j in todo:
    if (folder(j)/'completed.json').exists():validate(j)
    else:pending.append(j)
export()
failures=[]
last=0
while pending or active:
    refresh=False
    for pid,(h,j) in list(active.items()):
        if h.poll() is None:continue
        del active[pid]
        if h.returncode:
            failures.append(j['id'])
            print('FAILED',j['id'],h.returncode)
            continue
        validate(j)
        refresh=True
        print(time.ctime(),len(done),'complete',j['id'],done[j['id']])
    if refresh:export()
    if not failures and pending and len(active)<3 and time.time()-last>=10:
        assert identity()['archive_sha256']==data['archive'],'source or final changed'
        j=pending.pop(0)
        cmd=[sys.executable,'-B','-u','-m','experiments','train','--method',j['method'],'--dataset',j['dataset'],'--key',j['key'],'--subject',str(j['subject']),'--seed',str(j['seed']),'--run-id',j['id'],'--confirm-train']
        with (out/(j['id']+'.log')).open('a') as log:
            h=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        active[h.pid]=(h,j)
        last=time.time()
        print(time.ctime(),'submitted',h.pid,j['id'])
    running=[j['id'] for h,j in active.values() if (folder(j)/'runtime.json').exists()]
    put(report/'progress.json',dict(time=time.ctime(),planned=len(todo),completed=len(done),gpu=running,queued={p:j['id'] for p,(h,j) in active.items() if j['id'] not in running},pending=len(pending),failed=failures,reused=len(jobs)-len(todo)))
    if failures and not active:raise SystemExit('stopped after worker failure')
    if active or pending:time.sleep(5)
export()
print('finished',len(done))

