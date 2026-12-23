"""Conservative pilot dispatch: <=3 workers, idle nonzero GPUs, 20 GiB, 10s stagger."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import subprocess
import sys
import time

from experiments.finetune import run_universal_brain as run
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers


def snapshot():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.free',
                                   '--format=csv,noheader,nounits'],text=True)
    return [dict(zip(('gpu','utilization_pct','free_mib'),map(int,line.split(','))))
            for line in output.strip().splitlines()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['cv','formal'],required=True)
    args=parser.parse_args()
    if args.stage=='cv':
        subprocess.run([sys.executable,'-B','-m','experiments.finetune.tune_universal_brain',
                        '--action','preregister'],check=True)
        tag='cv_tune_v1'
        jobs=[['-m','experiments.finetune.tune_universal_brain','--action','worker',
               '--worker-index',str(i),'--worker-count','3'] for i in range(3)]
    else:
        decision=json.loads((run.REPORT_ROOT/'cv_tune_v1/cv_summary.json').read_text())
        winner=decision['selected']
        tag='pilot_v1' if winner['candidate']=='C0_default' else 'tuned_v1'
        datasets=['BNCI2015001','AlexMI']
        if tag=='tuned_v1':
            datasets+=['BNCI2014001','BNCI2014001-4','BNCI2014004']
        overrides=[]
        if tag=='tuned_v1':
            for key in ('epochs','probe_epochs','probe_lr','lr'):
                overrides+=['--'+key.replace('_','-'),str(winner[key])]
        jobs=[['-m','experiments.finetune.run_universal_brain','--action','train','--protocol','fewshot',
               '--datasets',*datasets,'--seeds',str(seed),'--tag',tag,'--resume',*overrides]
              for seed in (666,667,668)]
    logroot=run.require_external_output(run.ARTIFACT_ROOT/tag/'dispatch_logs'/args.stage)
    logroot.mkdir(parents=True,exist_ok=True)
    # One controller per stage; never duplicate pending worker reservations.
    with (logroot/'controller.lock').open('a') as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=list(enumerate(jobs)); active={}; outcomes=[]; dispatch=[]; last_launch=-float('inf')
        while pending or active:
            for index,(proc,gpu,stream) in list(active.items()):
                code=proc.poll()
                if code is not None:
                    stream.close(); del active[index]
                    outcomes.append(dict(worker=index,gpu=gpu,pid=proc.pid,exit_code=code))
                    run.write_json(logroot/'worker_outcomes.json',outcomes)
                    print(json.dumps(outcomes[-1]),flush=True)
            if any(o['exit_code']!=0 for o in outcomes):
                # Let already-running workers exit cleanly; do not launch more.
                pending=[]
            if pending and len(active)<3 and time.monotonic()-last_launch>=10:
                RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
                with RESOURCE_LOCK.open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    shared=workers()
                    used={gpu for proc,gpu,stream in active.values()}
                    used.update(item['gpu'] for item in shared.values())
                    devices=snapshot()
                    eligible=[d for d in devices if d['gpu']!=0 and d['gpu'] not in used
                              and d['utilization_pct']==0 and d['free_mib']>=20*1024]
                    if eligible and len(shared)<10:
                        gpu=sorted(eligible,key=lambda d:(-d['free_mib'],d['gpu']))[0]['gpu']
                        index,job=pending.pop(0)
                        stream=(logroot/f'worker{index}.log').open('a')
                        reservation=run.RESULTS_ROOT/'bidir/universal_brain_reservations'/f'{args.stage}_{index}'
                        command=['nice','-n','10',sys.executable,'-B',*job,'--gpu',str(gpu),
                                 '--folder',str(reservation)]
                        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,
                                              cwd=run.PROJECT_ROOT,env=os.environ.copy())
                        active[index]=(proc,gpu,stream); last_launch=time.monotonic()
                        dispatch.append(dict(worker=index,gpu=gpu,pid=proc.pid,command=command,
                                             snapshot=devices,shared_workers=len(shared),time=time.time()))
                        run.write_json(logroot/'dispatch.json',dispatch)
                        print(json.dumps(dict(launched=index,gpu=gpu,pid=proc.pid)),flush=True)
            if pending or active:
                time.sleep(5)
        if len(outcomes)!=len(jobs) or any(o['exit_code']!=0 for o in outcomes):
            raise RuntimeError(f'workers failed; inspect {logroot}')
    print(f'all {args.stage} workers exited 0',flush=True)


if __name__=='__main__':
    main()
