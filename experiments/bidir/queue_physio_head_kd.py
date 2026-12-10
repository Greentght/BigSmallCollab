"""Four-worker, utilization-first, draining controller; all state is external."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
    'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

import argparse
import fcntl
import json
import signal
import subprocess
import sys
import time
from experiments.bidir import physio_head_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.gpu_dispatch import snapshot,eligible_gpus,settings
from experiments.bidir.queue_nine_tuning import workers as shared_pending,RESOURCE_LOCK


def jobs(stage):
    if stage=='stepA':
        return [dict(stage=stage,dataset=d,subject=s,seed=z) for s in range(9) for z in p.SEEDS for d in p.DATASETS]
    if stage=='parity':
        return [dict(stage=stage,pair='cbramod_'+name,dataset='BNCI2014001',subject=0,seed=666)
                for name in ('ifnet','eegnet','adfcnn')]
    return [dict(stage=stage,pair=pair,dataset=d,subject=s,seed=z)
            for s in range(9) for z in p.SEEDS for pair,d in p.CASES]


def folder(spec):
    return p.folder(spec['stage'],spec['dataset'],spec['subject'],spec['seed'],spec.get('pair'))


def allocation(records,active,external,local_limit,policy):
    combined={**external,**active}
    # The shared ten-worker pool is the project's registered training queues,
    # exactly as gpu_dispatch.activate accounts for it. Unrelated users' CUDA
    # PIDs affect per-GPU saturation, not this project's shared queue capacity.
    pids=set(combined)
    if len(active)>=local_limit or len(pids)>=policy['shared_workers_limit']:return len(pids),[]
    return len(pids),eligible_gpus(records,combined,policy)


def batch(specs,frozen,workers,poll,stop):
    active={};done={i for i,s in enumerate(specs) if p.completed(folder(s))}
    policy=settings();failed=None
    try:
        while len(done)<len(specs) or active:
            for pid,w in list(active.items()):
                code=w['process'].poll()
                if code is None:continue
                del active[pid]
                if code or not p.completed(folder(w['spec'])):
                    failed=f'Worker failed exit={code}: {folder(w["spec"])}';stop['requested']=True
                else:done.add(w['index'])
            f.write_json(p.ROOT/'controller.json',dict(pid=os.getpid(),stage=specs[0]['stage'],
                completed=len(done),total=len(specs),stop_requested=stop['requested'],failure=failed,
                active={pid:{k:v for k,v in w.items() if k!='process'} for pid,w in active.items()},
                updated_unix=time.time()))
            if stop['requested'] and not active:break
            if not stop['requested']:
                p.verify_frozen(frozen)
                pending=[i for i in range(len(specs)) if i not in done and i not in {w['index'] for w in active.values()}]
                if pending:
                    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
                    with RESOURCE_LOCK.open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        records=snapshot();count,choices=allocation(records,active,shared_pending(),workers,policy)
                        f.write_json(p.ROOT/'dispatch_snapshot.json',dict(records=records,shared_workers=count,
                            eligible_gpus=[r['gpu'] for r in choices],updated_unix=time.time()))
                        if choices:
                            index=pending[0];spec=specs[index];selected=choices[0];out=folder(spec)
                            out.mkdir(parents=True,exist_ok=True)
                            command=['nice','-n','10',sys.executable,'-u','-B','-m','experiments.bidir.run_physio_head_kd',
                                '--stage',spec['stage'],'--dataset',spec['dataset'],'--subject',str(spec['subject']),
                                '--seed',str(spec['seed']),'--gpu',str(selected['gpu']),'--folder',str(out)]
                            if spec.get('pair'):command+=['--pair',spec['pair']]
                            with (out/'worker.log').open('a') as stream:
                                proc=subprocess.Popen(command,cwd=f.ROOT,env=os.environ.copy(),stdin=subprocess.DEVNULL,
                                    stdout=stream,stderr=subprocess.STDOUT)
                            event=dict(spec=spec,pid=proc.pid,gpu=selected['gpu'],selected_gpu=selected,
                                host_snapshot=records,shared_workers_before=count,local_workers_limit=workers,
                                shared_workers_limit=10,poll_seconds=poll,updated_unix=time.time(),command=command)
                            f.write_json(out/'dispatch.json',event)
                            with (p.ROOT/'dispatch_events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
                            active[proc.pid]=dict(process=proc,index=index,spec=spec,gpu=selected['gpu'])
                            print(f'Dispatch {spec} pid={proc.pid} gpu={selected["gpu"]} shared={count+1}/10',flush=True)
            if len(done)<len(specs) or active:time.sleep(poll)
    finally:
        # Do not leave our children behind on controller errors or interruption.
        # Draining allows their complete records to be reused without killing jobs.
        for w in active.values():w['process'].wait()
    if failed:raise RuntimeError(failed)
    if stop['requested']:raise InterruptedError('Dispatch stopped and all owned workers drained')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--poll-seconds',type=float,default=10)
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--step-a-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=4 or args.poll_seconds<10:parser.error('Require 1..4 workers and poll >=10 seconds')
    if os.getpriority(os.PRIO_PROCESS,0)!=0:raise RuntimeError('Controller must have nice 0; worker nice is exactly 10')
    p.ROOT.mkdir(parents=True,exist_ok=True);(p.ROOT/'tmp').mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(p.ROOT/'tmp')
    stop={'requested':False}
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.update(requested=True))
    with (p.ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=p.prepare()
        if args.prepare_only:
            print('Frozen source references and independent recipes verified');return
        # The full grid is forbidden until the exact requested tests pass.
        command=[sys.executable,'-B','-m','pytest','tests/test_physio_head_kd.py','-q','-p','no:cacheprovider',
                 '--basetemp='+str(p.ROOT/'tmp/queue_pytest')]
        with (p.ROOT/'unit_tests.log').open('w') as stream:
            code=subprocess.call(['nice','-n','10']+command,cwd=f.ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if code:raise RuntimeError('Mandatory unit tests failed; experiment dispatch forbidden')
        f.write_json(p.ROOT/'unit_tests.json',dict(passed=True,command=command,log_sha256=f.sha(p.ROOT/'unit_tests.log'),
                                               frozen_sha256=f.digest(frozen)))
        f.write_json(p.ROOT/'resource_policy.json',dict(local_workers=args.workers,shared_workers=10,
            poll_seconds=args.poll_seconds,worker_nice=10,cpu_threads=1,interop_threads=1,dataloader_workers=0,
            min_free_mb=8192,policy=settings(),dispatcher_sha256=f.sha(__file__)))
        batch(jobs('stepA'),frozen,args.workers,args.poll_seconds,stop)
        if not args.step_a_only:
            batch(jobs('parity'),frozen,args.workers,args.poll_seconds,stop)
            for spec in jobs('parity'):
                doc=p.read(folder(spec)/'evaluation.json')
                if any(r['ce_prediction_mismatches'] for r in doc['arms'].values()):raise ValueError('Zero-KD gate failed')
            f.write_json(p.ROOT/'parity_gate.json',dict(passed=True,architectures=['ifnet','eegnet','adfcnn'],epochs=100))
            batch(jobs('stepB'),frozen,args.workers,args.poll_seconds,stop)
        from experiments.bidir.report_physio_head_kd import report
        report(frozen,allow_partial=args.step_a_only)
        f.write_json(p.ROOT/'controller.json',dict(stage='stepA_complete' if args.step_a_only else 'complete',
            active={},updated_unix=time.time(),pid=os.getpid()))


if __name__=='__main__':main()
