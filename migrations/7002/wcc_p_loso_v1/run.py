from dispatch import *
from prep import B
import shutil
def ready(g):
    t,d,s,z=g
    return (K/d/f'{s}_{z}'/'split.json').is_file() and (K/d/'raw.json').is_file()
def complete(g):
    t,d,s,z=g
    r=W/'runs'/d/f'{s}_{z}'/t
    return (r/'complete.json').is_file() and all((r/a/m/'done.json').exists() for a in p.STUDENTS for m in ('kd_offline','wcc','csp_tkd'))
def occupied(g):
    with (W/'logs'/('_'.join(map(str,g))+'.lock')).open('a') as file:
        try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def stage(name,gs):
    pending=[g for g in gs if not complete(g)]
    live={};tries={};cool={};errors=[]
    print('STAGE',name,len(gs),len(pending),flush=True)
    while pending or live:
        for pid,(pr,g,gpu,log) in list(live.items()):
            rc=pr.poll()
            if rc is None:continue
            del live[pid]
            if rc==0 and complete(g):
                print('PASS_GROUP',g,flush=True)
            else:
                tail=log.read_text(errors='replace')[-4000:]
                oom=('out of memory' in tail.lower() or rc in (-9,-15))
                print('FAIL',g,rc,log,tail[-450:],flush=True)
                if oom and tries[g]<4:
                    pending.append(g)
                    cool[gpu]=time.time()+180
                else:errors.append(str(log))
        if errors:pending.clear()
        g=next((x for x in pending if ready(x) and not occupied(x)),None)
        if g and len(live)<4 and shutil.disk_usage(W).free>4*1024**3:
            with RESOURCE_LOCK.open('a') as lk:
                fcntl.flock(lk,fcntl.LOCK_EX)
                other={}
                for proc in Path('/proc').glob('[0-9]*/cmdline'):
                    try:
                        args=proc.read_bytes().decode().split(chr(0))
                        if '--gpu' in args and str(B/'jobs.py') in args:
                            other[int(proc.parent.name)]=int(args[args.index('--gpu')+1])
                    except (OSError,ValueError,UnicodeError,IndexError):pass
                other.update({pid:v[2] for pid,v in live.items()})
                opts=[r for r in snapshot() if r['gpu'] not in other.values() and r['free_mb']>=(8192 if len(other)<2 else 14000) and cool.get(r['gpu'],0)<time.time()]
                if opts and len(other)<4:
                    item=max(opts,key=lambda r:(r['free_mb'],-(r['utilization_percent'] or 0)))
                    gpu=item['gpu']
                    pending.remove(g)
                    tries[g]=tries.get(g,0)+1
                    log=W/'logs'/('_'.join(map(str,(name,*g,uuid.uuid4().hex[:9])))+'.log')
                    cmd=[*py,str(B/'jobs.py'),*map(str,g),'full','--gpu',str(gpu)]
                    with log.open('x') as stream:
                        pr=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    live[pr.pid]=(pr,g,gpu,log)
                    print('START',g,pr.pid,item,log.name,flush=True)

        writejson(W/'controller.json',dict(stage=name,total=len(gs),pending=len(pending),complete=sum(complete(g) for g in gs),errors=errors,
            active={pid:dict(job=v[1],gpu=v[2],log=str(v[3])) for pid,v in live.items()},updated=time.time()))
        if pending or live:time.sleep(12)
    check(not errors and all(complete(g) for g in gs),errors)
    writejson(W/(name+'.json'),dict(groups=len(gs),status='PASS'))
def main():
    lock=(W/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check('PASS 45 task-pairs' in (W/'audit.log').read_text(),'audit')
    allg=[g for z in (666,667,668) for g in groups(z)]
    check(len(allg)==len(set(allg))==423,'size')
    stage('pilot',allg[:3])
    stage('all',allg)
    subprocess.run([*py,str(B/'report.py')],check=True)
    writejson(W/'completion.json',dict(groups=423,student_pairs=1269,status='PASS'))
if __name__=='__main__':main()

