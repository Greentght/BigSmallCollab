"""Reuse assigned GPU worker processes without changing frozen numerical code.

This resource-only adapter leaves all original files/hashes intact. A worker
holds its assigned CUDA slot while processing successive independent fixed jobs.
Each job still rebuilds models, RNG replay streams, data and native optimizers.
"""
from experiments.bidir import queue_direct_fc_kd as queue  # Thread limits first.
import argparse
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiments.bidir import direct_fc_kd_protocol as p
from experiments.bidir import report_direct_fc_kd as reporting
from experiments.bidir import fixed_fewshot as f

_original_batch = queue.batch


def policy(frozen):
    return dict(schema='direct_fc_kd_persistent_resource_v1', code_sha256=f.sha(__file__),
        frozen_sha256=f.digest(frozen), numerical_identity_changed=False,
        host_workers_limit=4, min_free_mb=8192, CPU_threads=1, interop_threads=1,
        dataloader_workers=0, controller_nice=0, worker_nice=10, poll_seconds=10,
        worker_lifetime='successive independent jobs in one assigned CUDA process')


def verify_policy(frozen):
    if p.read(p.ROOT/'persistent_resource_policy.json') != policy(frozen):
        raise ValueError('Persistent resource code/policy changed')


def job_key(spec):
    return json.dumps(spec,sort_keys=True)


def completed(spec):
    out=p.folder(spec)
    return (out/'completion.json').exists() and not (out/'training_state.pt').exists()


def worker(gpu, launch_path):
    from experiments.bidir.run_direct_fc_kd import run_job
    import torch
    frozen=p.read(p.ROOT/'frozen.json')
    p.verify_frozen(frozen)
    verify_policy(frozen)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    if os.getpriority(os.PRIO_PROCESS,0)!=10:
        raise ValueError('Persistent worker effective nice must be 10')
    device=torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    marker=torch.empty(1,device=device)  # Register CUDA before claiming a job.
    del marker
    launch=p.read(launch_path)
    if launch['pid']!=os.getpid() or launch['selected_gpu']['gpu']!=gpu:
        raise ValueError('Persistent launch ownership differs')
    last_sample=0.
    while not (p.ROOT/'persistent_stop.json').exists():
        delay=launch['poll_seconds']-(time.monotonic()-last_sample)
        if delay>0:
            time.sleep(delay)
        verify_policy(frozen)
        p.verify_frozen(frozen)
        spec=None
        with queue.RESOURCE_LOCK.open('a') as resource_lock:
            fcntl.flock(resource_lock,fcntl.LOCK_EX)
            records=queue.snapshot()
            last_sample=time.monotonic()
            host_pids={pid for r in records for pid in r['pids']}
            selected=next(r for r in records if r['gpu']==gpu)
            acceptable=(os.getpid() in selected['pids'] and len(host_pids)<=launch['host_workers_limit']
                and selected['free_mb']>=8192 and 0<=selected['utilization_percent']<=100
                and (selected['utilization_percent']<100 or len(selected['pids'])<3))
            if acceptable:
                with (p.ROOT/'persistent_jobs.lock').open('a') as job_lock:
                    fcntl.flock(job_lock,fcntl.LOCK_EX)
                    pending=p.read(p.ROOT/'persistent_jobs.json')['pending']
                    if not pending:
                        return
                    spec=pending.pop(0)
                    if completed(spec):
                        raise ValueError('Attempt to resubmit a completed job')
                    f.write_json(p.ROOT/'persistent_jobs.json',dict(pending=pending))
                    out=p.folder(spec)
                    out.mkdir(parents=True,exist_ok=True)
                    f.write_json(out/'job.json',spec)
                    event=dict(updated_unix=time.time(),spec=spec,pid=os.getpid(),
                        selected_gpu=dict(selected,processes=len(selected['pids']),pending_cuda=0),
                        continuation=True,pool_launch_path=str(launch_path),host_gpu_snapshot=records,
                        shared_workers_before=len(host_pids),host_workers_limit=launch['host_workers_limit'],
                        controller_nice=0,worker_nice=10,CPU_threads=1,interop_threads=1,dataloader_workers=0,
                        poll_seconds=launch['poll_seconds'],thread_environment={k:os.environ[k] for k in p.THREAD_KEYS},
                        dispatcher_sha256=f.sha(__file__),frozen_sha256=f.digest(frozen))
                    f.write_json(out/'dispatch.json',event)
                    with (p.ROOT/'dispatch_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(event)+'\n')
        if spec is None:
            time.sleep(launch['poll_seconds'])
            continue
        out=p.folder(spec)
        f.write_json(launch_path.with_name(launch_path.stem+'_state.json'),dict(job=spec,stage='training',updated_unix=time.time()))
        with (out/'run.lock').open('a') as run_lock, (out/'worker.log').open('a') as log:
            fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with redirect_stdout(log), redirect_stderr(log):
                run_job(spec,gpu,out)
        if not p.validate_job(frozen,spec):
            raise ValueError('Persistent job failed completion verification')
        print(f'completed persistent pid={os.getpid()} {spec}',flush=True)
        f.write_json(launch_path.with_name(launch_path.stem+'_state.json'),dict(job=spec,stage='completed',updated_unix=time.time()))
        torch.cuda.empty_cache()  # Model objects were released on run_job return.


def batch(specs,frozen,limit,poll,stage):
    if stage=='parity':
        return _original_batch(specs,frozen,limit,poll,stage)
    policy_path=p.ROOT/'persistent_resource_policy.json'
    current=policy(frozen)
    if policy_path.exists() and p.read(policy_path)!=current:
        raise ValueError('Persistent policy identity changed')
    f.write_json(policy_path,current)
    remaining=[s for s in specs if not p.validate_job(frozen,s)]
    f.write_json(p.ROOT/'persistent_jobs.json',dict(pending=remaining))
    active={}
    while remaining or active:
        verify_policy(frozen)
        p.verify_frozen(frozen)
        for pid,rec in list(active.items()):
            code=rec['process'].poll()
            if code is None:
                continue
            del active[pid]
            if code:
                f.write_json(p.ROOT/'persistent_stop.json',dict(failed_pid=pid,exit=code))
                raise RuntimeError(f'Persistent worker failed pid={pid} exit={code}; no further dispatch')
        with (p.ROOT/'persistent_jobs.lock').open('a') as job_lock:
            fcntl.flock(job_lock,fcntl.LOCK_EX)
            pending=p.read(p.ROOT/'persistent_jobs.json')['pending']
        remaining=[s for s in specs if not completed(s)]
        f.write_json(p.ROOT/'controller.json',dict(pid=os.getpid(),stage='training',total=len(specs),
            completed=len(specs)-len(remaining),active={pid:dict(gpu=r['gpu'],launch=r['launch']) for pid,r in active.items()},
            updated_unix=time.time(),host_workers_limit=limit,poll_seconds=poll,persistent=True))
        if pending:
            with queue.RESOURCE_LOCK.open('a') as resource_lock:
                fcntl.flock(resource_lock,fcntl.LOCK_EX)
                records=queue.snapshot()
                shared,choices=queue.allocation(records,active,limit)
                f.write_json(p.ROOT/'dispatch_snapshot.json',dict(updated_unix=time.time(),shared_workers=shared,
                    records=records,eligible_gpus=[r['gpu'] for r in choices]))
                if choices:
                    selected=choices[0]
                    launch_path=p.ROOT/'workers'/f'launch_{time.time_ns()}.json'
                    launch_path.parent.mkdir(parents=True,exist_ok=True)
                    command=['nice','-n','10',sys.executable,'-u','-B','-m',
                        'experiments.bidir.direct_fc_kd_persistent_resource',
                        '--worker','--gpu',str(selected['gpu']),'--launch-path',str(launch_path)]
                    event=dict(command=command,selected_gpu=selected,shared_workers_before=shared,
                        host_workers_limit=limit,poll_seconds=poll,controller_nice=0,worker_nice=10,
                        dispatcher_sha256=f.sha(__file__),frozen_sha256=f.digest(frozen),updated_unix=time.time())
                    with launch_path.with_suffix('.log').open('a') as log:
                        proc=subprocess.Popen(command,cwd=f.ROOT,env=os.environ.copy(),stdin=subprocess.DEVNULL,
                            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    event['pid']=proc.pid
                    f.write_json(launch_path,event)
                    active[proc.pid]=dict(process=proc,gpu=selected['gpu'],launch=str(launch_path))
                    with (p.ROOT/'persistent_launches.jsonl').open('a') as log:
                        log.write(json.dumps(event)+'\n')
                    print(f'persistent launch pid={proc.pid} gpu={selected["gpu"]} host={shared+1}/{limit}',flush=True)
        if remaining or active:
            time.sleep(poll)
    for spec in specs:
        if not p.validate_job(frozen,spec):
            raise ValueError('Missing completed persistent job')


def audit_event(event,policy_doc,frozen):
    gpu=event['selected_gpu']
    continuing=event.get('continuation',False)
    after=event['shared_workers_before']+(0 if continuing else 1)
    expected_code=(f.sha(__file__) if continuing else
                   frozen['code_sha256']['experiments/bidir/queue_direct_fc_kd.py'])
    if (not 1<=after<=policy_doc['host_workers_limit'] or event['host_workers_limit']!=policy_doc['host_workers_limit']
            or (event['controller_nice'],event['worker_nice'])!=(0,10)
            or (event['CPU_threads'],event['interop_threads'],event['dataloader_workers'])!=(1,1,0)
            or any(event['thread_environment'].get(k)!='1' for k in p.THREAD_KEYS)
            or event['poll_seconds']<10 or gpu['free_mb']<8192 or not 0<=gpu['utilization_percent']<=100
            or gpu['pending_cuda']!=0 or (gpu['utilization_percent']==100 and gpu['processes']>=3)
            or event['frozen_sha256']!=f.digest(frozen) or event['dispatcher_sha256']!=expected_code
            or (continuing and event['pid'] not in gpu['pids'])):
        raise ValueError('Persistent or original dispatch violates resource policy')
    return after


def resource_audit(frozen):
    verify_policy(frozen)
    policy_doc=p.read(p.ROOT/'resource_policy.json')
    if not 1<=policy_doc['host_workers_limit']<=4 or policy_doc['poll_seconds']<10:
        raise ValueError('Invalid host limit/poll')
    events=[]
    for spec in p.parity_jobs()+p.all_jobs():
        event=p.read(p.folder(spec)/'dispatch.json')
        if event['spec']!=spec:
            raise ValueError('Job dispatch identity differs')
        events.append(event)
    after=[audit_event(e,policy_doc,frozen) for e in events]
    ledger=[json.loads(line) for line in (p.ROOT/'dispatch_events.jsonl').read_text().splitlines()]
    if (len(ledger)!=192 or len({job_key(e['spec']) for e in ledger})!=192
            or {job_key(e['spec']):e for e in ledger}!={job_key(e['spec']):e for e in events}):
        raise ValueError('Duplicate/missing job dispatch evidence')
    launches=[json.loads(line) for line in (p.ROOT/'persistent_launches.jsonl').read_text().splitlines()]
    for launch in launches:
        if (launch['shared_workers_before']>=policy_doc['host_workers_limit']
                or launch['controller_nice']!=0 or launch['worker_nice']!=10
                or p.read(launch['command'][-1])!=launch):
            raise ValueError('Persistent process launch violates host policy')
    return dict(policy_doc,dispatches=192,max_observed_host_workers_at_dispatch=max(after),
        minimum_free_mb=min(e['selected_gpu']['free_mb'] for e in events),
        all_worker_effective_nice_10=True,all_thread_limits_one=True,
        persistent_worker_launches=len(launches),unique_training_processes=len({e['pid'] for e in events}),
        resource_only_policy=p.read(p.ROOT/'persistent_resource_policy.json'),
        transition=p.read(p.ROOT/'persistent_worker_transition.json'))


def install():
    queue.batch=batch
    reporting.resource_audit=resource_audit


if __name__=='__main__':
    if '--worker' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--worker',action='store_true')
        parser.add_argument('--gpu',type=int,required=True)
        parser.add_argument('--launch-path',type=Path,required=True)
        args=parser.parse_args()
        worker(args.gpu,args.launch_path)
    elif '--report' in sys.argv:
        install()
        reporting.report()
    else:
        install()
        queue.main()
