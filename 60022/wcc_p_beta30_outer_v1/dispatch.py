from pathlib import Path
import sys,os,json,time,subprocess,fcntl,uuid
from experiments.bidir.queue_wcc_final_window_shuffle_all45 import active_workers
from experiments.bidir.queue_utils import RESOURCE_LOCK,pid_start
from experiments.bidir.gpu_dispatch import snapshot,settings,eligible_gpus
from experiments.bidir import wcc_final_protocol as p
from prep import W,K,check,writejson,sha
B=Path(__file__).parent
py=[sys.executable,'-u','-B']
base=[[4,50]]
def groups(z):
    return [(t,ds,s,z) for ds,n in p.DATASETS.items() for s in range(n) for t in p.TEACHERS]
def path(g,a,tl):
    t,d,s,z=g
    return W/'runs'/(t+'_'+a)/d/f's{s}_seed{z}'
def done(g,cs):
    return all((path(g,a,tl)/'done.json').exists() for a in p.STUDENTS for tl in cs)
def stage(name,gs,cs):
    print('STAGE',name,len(gs),cs,flush=True)
    policy=settings()
    pending=[g for g in gs if not done(g,cs)]
    live={}; tries={};fail=[]; cooldown={}
    while pending or live:
        for pid,(pr,g,gpu,log) in list(live.items()):
            rc=pr.poll()
            if rc is None:continue
            del live[pid]
            if rc==0 and done(g,cs):
                print('PASS',g,flush=True)
            elif tries[g]<3 and ('out of memory' in log.read_text(errors='replace').lower() or rc in (-9,-15)):
                cooldown[gpu]=time.time()+120
                pending.append(g)
            else:
                print('FAILED',g,log,flush=True)
                fail.append(str(log))
        if fail:pending.clear()
        if pending and len(live)<4:
            with RESOURCE_LOCK.open('a') as lk:
                fcntl.flock(lk,fcntl.LOCK_EX)
                workers={**active_workers(),**{pid:dict(gpu=v[2],start=pid_start(pid)) for pid,v in live.items()}}
                for q in Path("/proc").glob("[0-9]*/cmdline"):
                    try:
                        av=q.read_bytes().decode().split(chr(0))
                        if "--gpu" in av and any(arg.endswith("/worker.py") for arg in av): workers[int(q.parent.name)]=dict(gpu=int(av[av.index("--gpu")+1]))
                    except (OSError,ValueError,IndexError,UnicodeError):pass
                opts=eligible_gpus(snapshot(),workers,policy) if len(workers)<10 else []
                opts=[r for r in opts if r['gpu'] not in [v[2] for v in live.values()] and cooldown.get(r['gpu'],0)<time.time() and r['free_mb']>=8192]
                if opts:
                    gpu=opts[0]['gpu']
                    g=pending.pop(0)
                    tries[g]=tries.get(g,0)+1
                    log=W/'logs'/('_'.join(map(str,(name,*g,uuid.uuid4().hex[:10])))+'.log')
                    cmd=['nice','-n','10',*py,str(B/'worker.py'),*map(str,g),json.dumps(cs),'--gpu',str(gpu)]
                    with log.open('x') as out:
                        pr=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    live[pr.pid]=(pr,g,gpu,log)
                    print('LAUNCH',g,gpu,pr.pid,log.name,opts[0],flush=True)
        writejson(W/'controller.json',dict(stage=name,total=len(gs),pending=len(pending),failed=fail,
           active={i:[v[1],v[2],str(v[3])] for i,v in live.items()},updated=time.time()))
        if live or pending:time.sleep(5)
    check(not fail and all(done(g,cs) for g in gs),str(fail))
    writejson(W/(name+'.json'),dict(groups=len(gs),configs=cs,status='PASS',worker=sha(B/'worker.py')))

if __name__=='__main__':
    lock=(W/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    todo=[g for z in [666,667,668] for g in groups(z) if g[1]!='BNCI2014001']
    assert len(todo)==342
    stage('pilot',todo[:3],base)
    stage('all',todo,base)
    print('4 TASKS COMPLETE',flush=True)
    while not all(done(g,base) for z in [666,667,668] for g in groups(z) if g[1]=='BNCI2014001'):time.sleep(45)
    subprocess.run([*py,str(B/'summary.py')],check=True)

