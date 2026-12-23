"""Four-worker 001 search using the user's shared-server GPU admission rule."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'

import argparse
import fcntl
import json
import subprocess
import sys
import time

from experiments.finetune import run_universal_brain as run
from experiments.finetune import tune_universal_brain_001 as tune
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers

POLICY = 'tune_001_resume_shared_v2'


def snapshot(shared, active):
    output=subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,utilization.gpu,memory.free',
        '--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader'],text=True)
    by_uuid={}
    for line in apps.splitlines():
        uuid,pid=(x.strip() for x in line.split(','))
        by_uuid.setdefault(uuid,set()).add(int(pid))
    reservations={pid:item['gpu'] for pid,item in shared.items()}
    reservations.update({proc.pid:gpu for proc,gpu,_ in active.values()})
    devices=[]
    for line in output.splitlines():
        index,uuid,util,free=(x.strip() for x in line.split(','))
        gpu=int(index); registered=by_uuid.get(uuid,set())
        pending={pid for pid,g in reservations.items() if g==gpu and pid not in registered}
        devices.append(dict(gpu=gpu,uuid=uuid,utilization_pct=int(util),free_mib=int(free),
            compute_pids=sorted(registered),pending_pids=sorted(pending),
            total_processes=len(registered|pending)))
    return devices


def eligible_devices(devices, own_gpus):
    admitted=[d for d in devices if 1<=d['gpu']<=9 and d['free_mib']>=6000
              and (d['utilization_pct']<100 or d['total_processes']<3)]
    choices=[d for d in admitted if d['gpu'] not in own_gpus]
    if len(admitted)<4:
        choices += [d for d in admitted if d['gpu'] in own_gpus
                    and d['total_processes']<2 and d['free_mib']>=12288]
    return sorted(choices,key=lambda d:(d['total_processes'],d['utilization_pct'],
                                        -d['free_mib'],d['gpu']))


def stage(name):
    logroot=run.require_external_output(run.ARTIFACT_ROOT/tune.TAG/'dispatch_logs'/name)
    logroot.mkdir(parents=True,exist_ok=True)
    stamp=str(time.time_ns())
    count=1 if name=='verify' else 4
    pending=list(range(count)); active={}; outcomes=[]; dispatch=[]
    last_launch=-float('inf'); registration=None; last_wait=-float('inf')
    while pending or active:
        for index,(proc,gpu,stream) in list(active.items()):
            code=proc.poll()
            if code is not None:
                stream.close(); del active[index]
                outcomes.append(dict(worker=index,gpu=gpu,pid=proc.pid,exit_code=code))
                run.write_json(logroot/f'outcomes_{stamp}.json',outcomes)
                print(json.dumps(outcomes[-1]),flush=True)
                if registration==proc.pid:
                    registration=None
        if any(item['exit_code']!=0 for item in outcomes):
            pending=[]  # already-running work is allowed to complete
        if pending and len(active)<4 and time.monotonic()-last_launch>=10:
            RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                shared=workers()
                devices=snapshot(shared,active)
                registered={pid for d in devices for pid in d['compute_pids']}
                if registration in registered:
                    registration=None
                used={gpu for _,gpu,_ in active.values()}
                eligible=eligible_devices(devices,used)
                if eligible and len(shared)<10 and registration is None:
                    gpu=eligible[0]['gpu']
                    index=pending.pop(0)
                    log=logroot/f'worker{index}_{stamp}.log'
                    stream=log.open('a')
                    reservation=run.RESULTS_ROOT/'bidir/universal_brain_reservations'/f'{tune.TAG}_{name}_{index}'
                    command=['nice','-n','10',sys.executable,'-B','-m',
                        'experiments.finetune.tune_universal_brain_001','--action','worker',
                        '--stage',name,'--worker-index',str(index),'--worker-count','4','--gpu',str(gpu),
                        '--folder',str(reservation)]
                    environment=os.environ.copy()
                    if name=='verify':
                        command=['nice','-n','10',sys.executable,'-B','-m','pytest',
                                 '-o','cache_dir=/tmp/pytest_cache','tests/test_universal_brain.py']
                        environment['CUDA_VISIBLE_DEVICES']=str(gpu)
                    proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,
                        cwd=run.PROJECT_ROOT,env=environment)
                    active[index]=(proc,gpu,stream)
                    registration=proc.pid; last_launch=time.monotonic()
                    dispatch.append(dict(worker=index,gpu=gpu,pid=proc.pid,command=command,
                        snapshot=devices,shared_workers=len(shared),time=time.time(),log=str(log),
                        policy=POLICY,own_gpus_before=sorted(used),
                        registered_pids_before=sorted(registered)))
                    run.write_json(logroot/f'dispatch_{stamp}.json',dispatch)
                    print(json.dumps(dict(stage=name,launched=index,gpu=gpu,pid=proc.pid,log=str(log))),flush=True)
        if time.monotonic()-last_wait>=60:
            print(json.dumps(dict(stage=name,pending=pending,active={i:g for i,(_,g,_) in active.items()},
                                  waiting_for_cuda_pid=registration)),flush=True)
            last_wait=time.monotonic()
        if pending or active:
            time.sleep(5)
    if len(outcomes)!=count or any(item['exit_code']!=0 for item in outcomes):
        raise RuntimeError(f'{name} worker failed: {outcomes}; inspect {logroot}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('verify','cv','formal','resume','all'),default='resume')
    args=parser.parse_args()
    root=run.require_external_output(run.ARTIFACT_ROOT/tune.TAG)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tune.freeze_plan()
        # A stopped controller may leave workers alive. Never duplicate them.
        stray=[pid for pid,item in workers().items()
               if item['folder'].startswith(str(run.RESULTS_ROOT/'bidir/universal_brain_reservations'/tune.TAG))]
        if stray:
            raise RuntimeError(f'previous tuning workers still alive: {stray}')
        if args.stage in ('verify','all'):
            stage('verify')
        if args.stage in ('cv','resume','all'):
            stage('cv')
            decision=tune.select()
        else:
            decision=json.loads((root/'decision.json').read_text())
        if args.stage in ('formal','resume','all') and decision['evaluate']:
            stage('formal')
        if args.stage in ('formal','resume','all'):
            subprocess.run([sys.executable,'-B','-m',
                'experiments.finetune.report_universal_brain_001'],check=True,cwd=run.PROJECT_ROOT)


if __name__=='__main__':
    main()
