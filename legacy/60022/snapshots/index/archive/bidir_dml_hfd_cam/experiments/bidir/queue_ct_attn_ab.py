"""Own-user capped, strictly idle GPU attention queue; real arms precede controls."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path
from experiments.bidir import ct_attn_ab_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.queue_all45_nocam_vs_kd import (
    RESOURCE_LOCK, snapshot, allocation, pid_token, pid_uid, shared_reservations, reserve_shared)


def persist(active):
    f.write_json(p.ROOT/'reservations.json',{str(pid):{k:v for k,v in row.items() if k!='process'} for pid,row in active.items()})


def recover(frozen):
    path = p.ROOT/'reservations.json'
    if not path.exists():
        return {}
    active = {}
    for key,row in p.read(path).items():
        pid = int(key)
        if p.validate_job(frozen,row['spec']):
            continue
        if pid_token(pid) != row['pid_token']:
            raise RuntimeError('Previously reserved worker exited without a verified completion: '+str(p.folder(row['spec'])))
        active[pid] = dict(row,process=None)
    return active


def batch(specs,frozen,limit,poll,stage,active):
    last_report = time.monotonic()
    changed = False
    done = {i for i,spec in enumerate(specs) if p.validate_job(frozen,spec)}
    while len(done)<len(specs) or active:
        p.verify_frozen(frozen)
        for pid,row in list(active.items()):
            proc = row.get('process')
            running = proc.poll() is None if proc is not None else pid_token(pid)==row['pid_token']
            if running:
                continue
            if not p.validate_job(frozen,row['spec']):
                raise RuntimeError(f'Worker failed; dispatch halted. See {p.folder(row["spec"])/"worker.log"}')
            del active[pid]
            changed = True
            if row['spec'] in specs:
                done.add(specs.index(row['spec']))
            persist(active)
        f.write_json(p.ROOT/'controller.json',dict(pid=os.getpid(),stage=stage,updated_unix=time.time(),cell_total=len(specs),cell_completed=len(done),active={str(pid):{k:v for k,v in row.items() if k!='process'} for pid,row in active.items()},own_workers_limit=limit,poll_seconds=poll))
        if changed and time.monotonic()-last_report >= 60:
            from experiments.bidir.report_ct_attn_ab import report
            report(frozen,allow_partial=True)
            changed = False
            last_report = time.monotonic()
        pending = [i for i in range(len(specs)) if i not in done and specs[i] not in [row['spec'] for row in active.values()]]
        if pending:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                records = snapshot()
                shared,choices = allocation(records,{**shared_reservations(),**active},limit)
                f.write_json(p.ROOT/'dispatch_snapshot.json',dict(updated_unix=time.time(),own_workers=shared,records=records,eligible_gpus=[v['gpu'] for v in choices]))
                if choices:
                    spec,selected = specs[pending[0]],choices[0]
                    out = p.folder(spec)
                    out.mkdir(parents=True,exist_ok=True)
                    if (out/'failure.json').exists():
                        raise RuntimeError('Inspect previous failure before explicit recovery: '+str(out))
                    f.write_json(out/'job.json',spec)
                    command = ['nice','-n','10',sys.executable,'-u','-B','-m','experiments.bidir.run_ct_attn_ab','--gpu',str(selected['gpu']),'--folder',str(out)]
                    with (out/'worker.log').open('a') as stream:
                        proc = subprocess.Popen(command,cwd=f.ROOT,env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    token = pid_token(proc.pid)
                    active[proc.pid] = dict(process=proc,spec=spec,gpu=selected['gpu'],pid_token=token)
                    persist(active)
                    reserve_shared(proc.pid,active[proc.pid],p.ROOT)
                    event = dict(updated_unix=time.time(),spec=spec,pid=proc.pid,pid_token=token,selected_gpu=selected,command=command,own_workers_before=shared,own_workers_limit=limit,controller_nice=os.getpriority(os.PRIO_PROCESS,0),worker_nice=10,CPU_threads=1,interop_threads=1,dataloader_workers=0,thread_environment={k:os.environ[k] for k in p.THREAD_KEYS},poll_seconds=poll,dispatcher_sha256=f.sha(__file__),frozen_sha256=p.frozen_hash(frozen),host_gpu_snapshot=records)
                    f.write_json(out/'dispatch.json',event)
                    with (p.ROOT/'dispatch_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(event)+'\n')
                    print(f'{stage}: dispatch pid={proc.pid} gpu={selected["gpu"]} own={shared+1}/{limit} {spec}',flush=True)
        if len(done)<len(specs) or active:
            time.sleep(poll)


def parity_gate(frozen):
    for spec in p.parity_jobs():
        if not p.validate_job(frozen,spec):
            raise RuntimeError('Full training prohibited: zero-KD parity incomplete')
    gate = dict(jobs=len(p.parity_jobs()),all_exact_teacher_and_student=True,frozen_sha256=p.frozen_hash(frozen),sources=[p.source_record(p.folder(s)/'evaluation.json') for s in p.parity_jobs()])
    f.write_json(p.ROOT/'parity_validation.json',gate)
    return gate


def chain_all45():
    """Durable handoff; never start another copy of a live recorded controller."""
    from experiments.bidir import all45_nocam_vs_kd_protocol as a
    state_path = p.ROOT/'chain_all45.json'
    for path in (state_path,a.ROOT/'controller.json'):
        if not path.exists():
            continue
        old = p.read(path); pid = old.get('pid')
        token = old.get('pid_token')
        if pid and pid_uid(pid)==os.getuid() and pid_token(pid) is not None:
            cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            if 'experiments.bidir.queue_all45_nocam_vs_kd' in cmd and (token is None or token==pid_token(pid)):
                f.write_json(state_path,dict(pid=pid,pid_token=pid_token(pid),adopted_live_controller=True,updated_unix=time.time()))
                return
    command = [sys.executable,'-u','-B','-m','experiments.bidir.queue_all45_nocam_vs_kd','--workers','4','--poll-seconds','10']
    with (a.ROOT/'controller.log').open('a') as stream:
        proc = subprocess.Popen(command,cwd=f.ROOT,env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    f.write_json(state_path,dict(pid=proc.pid,pid_token=pid_token(proc.pid),command=command,updated_unix=time.time(),trigger='486 verified jobs and final report complete'))
    print(f'CHAIN all45 controller pid={proc.pid}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--poll-seconds',type=float,default=10)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only',action='store_true')
    modes.add_argument('--parity-only',action='store_true')
    args = parser.parse_args()
    if not 1<=args.workers<=4 or args.poll_seconds<10:
        parser.error('Require own workers 1..4 and poll >=10s')
    if os.getpriority(os.PRIO_PROCESS,0)!=0:
        raise RuntimeError('Controller must have nice=0')
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    if torch.__version__!='2.1.0+cu118' or not torch.cuda.is_available():
        raise RuntimeError('Retained CE torch 2.1.0+cu118 CUDA environment required')
    p.ROOT.mkdir(parents=True,exist_ok=True)
    with (p.ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen = p.read(p.ROOT/'frozen.json') if (p.ROOT/'frozen.json').exists() else p.prepare()
        p.verify_frozen(frozen)
        if args.prepare_only:
            print('Frozen: 486 jobs, 162 real first, 324 controls, 6 zero-KD gates',flush=True)
            return
        evidence = p.read(p.ROOT/'unit_tests.json')
        if evidence['exit_code']!=0 or evidence['test_sha256']!=f.sha(f.ROOT/'tests/test_ct_attn_ab.py'):
            raise RuntimeError('Current passing unit test evidence required')
        f.write_json(p.ROOT/'resource_policy.json',dict(own_workers_limit=args.workers,uid=os.getuid(),poll_seconds=args.poll_seconds,
            min_free_mb=16000,max_utilization_percent=10.,require_empty_gpu=True,controller_nice=0,worker_nice=10,
            CPU_threads=1,interop_threads=1,dataloader_workers=0,shared_lock=str(RESOURCE_LOCK),
            accounting='Only own /proc UID NVIDIA compute PIDs plus durable pre-CUDA reservations; other users excluded from cap',
            scheduler_sha256=f.sha(f.ROOT/'experiments/bidir/queue_all45_nocam_vs_kd.py')))
        active = recover(frozen)
        batch(p.parity_jobs(),frozen,args.workers,args.poll_seconds,'zero-KD parity',active)
        parity_gate(frozen)
        if args.parity_only:
            return
        from experiments.bidir.report_ct_attn_ab import report
        report(frozen,allow_partial=True)
        specs = p.all_jobs()
        batch(specs[:162],frozen,args.workers,args.poll_seconds,'priority 1 real',active)
        partial = report(frozen,allow_partial=True)
        f.write_json(p.ROOT/'priority1_complete.json',dict(real_jobs=162,complete_jobs=partial['complete_jobs'],updated_unix=time.time(),summary_sha256=f.sha(p.REPORT/'summary.json')))
        print('Priority 1 complete: all 162 real jobs; partial report written',flush=True)
        batch(specs[162:],frozen,args.workers,args.poll_seconds,'priority 2 controls',active)
        result = report(frozen,allow_partial=False)
        f.write_json(p.ROOT/'final_validation.json',dict(jobs=result['complete_jobs'],all_exact_teacher_predictions=True,
            all_static_folding_verified=True,no_retained_weights=True,frozen_sha256=p.frozen_hash(frozen)))
        f.write_json(p.ROOT/'controller.json',dict(pid=os.getpid(),stage='complete',completed=486,total=486,active={},updated_unix=time.time()))
        chain_all45()


if __name__ == '__main__':
    main()
