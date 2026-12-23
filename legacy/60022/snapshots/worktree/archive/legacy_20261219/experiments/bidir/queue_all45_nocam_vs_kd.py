"""Cell-at-a-time priority queue; own-user <=6 workers (host <=8), max 2/GPU on own/idle GPUs, durable reservations."""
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
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import RESULTS_ROOT

RESOURCE_LOCK = RESULTS_ROOT/'bidir/tuning_resource_dispatch.lock'


def snapshot():
    info = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
    result = []
    for line in info.splitlines():
        index,uuid,util,free = [v.strip() for v in line.split(',')]
        pids = sorted({int(row.split(',')[1]) for row in apps.splitlines() if row.split(',')[0].strip()==uuid})
        result.append(dict(gpu=int(index),uuid=uuid,utilization_percent=float(util),free_mb=int(free),pids=pids))
    return result


def pid_uid(pid):
    try:
        return Path(f'/proc/{pid}').stat().st_uid
    except FileNotFoundError:
        return None


def allocation(records, active, limit, uid_lookup=None, *, max_per_gpu=2, min_free_mb=12000, max_util=75.0, own_active_count=None, own_workers_limit=None):
    """Other users never consume our worker cap, and GPUs with any other-user PID never qualify."""
    uid_lookup = pid_uid if uid_lookup is None else uid_lookup
    me = os.getuid()
    visible = {pid for row in records for pid in row['pids'] if uid_lookup(pid) == me}
    own = len(visible | {int(pid) for pid in active})  # active includes durable pre-CUDA reservations
    if own >= limit:
        return own, []
    if own_workers_limit is not None and (0 if own_active_count is None else own_active_count) >= own_workers_limit:
        return own, []
    reserved_by_gpu = {}
    for pid, row in active.items():
        reserved_by_gpu.setdefault(row['gpu'], set()).add(int(pid))
    choices = []
    for row in records:
        if any(uid_lookup(pid) != me for pid in row['pids']):
            continue
        gpu_pids = set(row['pids'])
        res_pids = reserved_by_gpu.get(row['gpu'], set())
        own_on_gpu = len(gpu_pids | res_pids)
        if own_on_gpu >= max_per_gpu:
            continue
        if row['free_mb'] < min_free_mb or not (0.0 <= row['utilization_percent'] <= max_util):
            continue
        choices.append(dict(row, own_on_gpu=own_on_gpu, pending_cuda=len(res_pids - gpu_pids)))
    return own, sorted(choices, key=lambda x: (x['own_on_gpu'], x['utilization_percent'], -x['free_mb'], x['gpu']))


SHARED_RESERVATIONS = RESULTS_ROOT/'bidir/own_idle_gpu_reservations.json'


def shared_reservations():
    """Called under RESOURCE_LOCK; remove only expired own reservation records."""
    rows = json.loads(SHARED_RESERVATIONS.read_text()) if SHARED_RESERVATIONS.exists() else {}
    return {int(pid): row for pid, row in rows.items()
            if pid_uid(int(pid)) == os.getuid() and pid_token(int(pid)) == row['pid_token']}


def reserve_shared(pid, row, owner):
    rows = shared_reservations()
    rows[pid] = dict(gpu=row['gpu'], pid_token=row['pid_token'], uid=os.getuid(), owner=str(owner))
    f.write_json(SHARED_RESERVATIONS, {str(k): v for k, v in rows.items()})


def pid_token(pid):
    # Only PIDs launched and recorded by this controller, never unrelated cmdlines.
    try:
        value = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if value[0]=='Z' else value[19]
    except FileNotFoundError:
        return None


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


def _write_controller(stage, specs, done, active, workers, own_host_cap, max_per_gpu, poll):
    f.write_json(
        p.ROOT/'controller.json',
        dict(
            pid=os.getpid(),
            stage=stage,
            updated_unix=time.time(),
            cell_total=len(specs),
            cell_completed=len(done),
            active={str(pid):{k:v for k,v in row.items() if k!='process'} for pid,row in active.items()},
            own_workers_limit=workers,
            own_host_cap=own_host_cap,
            max_per_gpu=max_per_gpu,
            poll_seconds=poll,
        ),
    )


def batch(specs, frozen, workers, poll, stage, active, *, max_per_gpu=2, own_host_cap=8):
    done = {i for i,spec in enumerate(specs) if p.validate_job(frozen,spec)}
    ran_any = len(done)<len(specs) or bool(active)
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
            if row['spec'] in specs:
                done.add(specs.index(row['spec']))
            persist(active)
        _write_controller(stage, specs, done, active, workers, own_host_cap, max_per_gpu, poll)
        pending = [i for i in range(len(specs)) if i not in done and specs[i] not in [row['spec'] for row in active.values()]]
        if pending:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                records = snapshot()
                dispatched = False
                while pending:
                    shared_res = shared_reservations()
                    shared, choices = allocation(
                        records,
                        {**shared_res, **active},
                        own_host_cap,
                        max_per_gpu=max_per_gpu,
                        own_active_count=len(active),
                        own_workers_limit=workers,
                    )
                    f.write_json(
                        p.ROOT/'dispatch_snapshot.json',
                        dict(
                            updated_unix=time.time(),
                            own_workers=shared,
                            own_host_cap=own_host_cap,
                            all45_active=len(active),
                            own_workers_limit=workers,
                            max_per_gpu=max_per_gpu,
                            records=records,
                            eligible_gpus=[v['gpu'] for v in choices],
                        ),
                    )
                    if not choices:
                        break
                    spec, selected = specs[pending.pop(0)], choices[0]
                    out = p.folder(spec)
                    out.mkdir(parents=True,exist_ok=True)
                    if (out/'failure.json').exists():
                        raise RuntimeError('Inspect previous failure before explicit recovery: '+str(out))
                    f.write_json(out/'job.json',spec)
                    command = ['nice','-n','10',sys.executable,'-u','-B','-m','experiments.bidir.run_all45_nocam_vs_kd','--gpu',str(selected['gpu']),'--folder',str(out)]
                    with (out/'worker.log').open('a') as stream:
                        proc = subprocess.Popen(command,cwd=f.ROOT,env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    token = pid_token(proc.pid)
                    active[proc.pid] = dict(process=proc,spec=spec,gpu=selected['gpu'],pid_token=token)
                    persist(active)
                    reserve_shared(proc.pid,active[proc.pid],p.ROOT)
                    event = dict(updated_unix=time.time(),spec=spec,pid=proc.pid,pid_token=token,selected_gpu=selected,command=command,own_workers_before=shared,own_host_cap=own_host_cap,own_workers_limit=workers,max_per_gpu=max_per_gpu,controller_nice=os.getpriority(os.PRIO_PROCESS,0),worker_nice=10,CPU_threads=1,interop_threads=1,dataloader_workers=0,thread_environment={k:os.environ[k] for k in p.THREAD_KEYS},poll_seconds=poll,dispatcher_sha256=f.sha(__file__),frozen_sha256=p.frozen_hash(frozen),host_gpu_snapshot=records)
                    f.write_json(out/'dispatch.json',event)
                    with (p.ROOT/'dispatch_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(event)+'\n')
                    print(f'{stage}: dispatch pid={proc.pid} gpu={selected["gpu"]} active={len(active)}/{workers} own={shared+1}/{own_host_cap} {spec}',flush=True)
                    dispatched = True
                if dispatched:
                    _write_controller(stage, specs, done, active, workers, own_host_cap, max_per_gpu, poll)
        if len(done)<len(specs) or active:
            time.sleep(poll)
    return ran_any


def parity_gate(frozen):
    for spec in p.parity_jobs():
        if not p.validate_job(frozen,spec):
            raise RuntimeError('Full training prohibited: zero-KD parity incomplete')
    gate = dict(jobs=len(p.parity_jobs()),all_exact_teacher_and_student=True,frozen_sha256=p.frozen_hash(frozen),sources=[p.source_record(p.folder(s)/'evaluation.json') for s in p.parity_jobs()])
    f.write_json(p.ROOT/'parity_validation.json',gate)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--max-per-gpu',type=int,default=2)
    parser.add_argument('--own-host-cap',type=int,default=8)
    parser.add_argument('--poll-seconds',type=float,default=10)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only',action='store_true')
    modes.add_argument('--parity-only',action='store_true')
    args = parser.parse_args()
    if not 1<=args.workers<=6 or not 1<=args.max_per_gpu<=2 or not args.workers<=args.own_host_cap<=8 or args.poll_seconds<10:
        parser.error('Require workers 1..6, max-per-gpu 1..2, workers<=own-host-cap<=8, poll >=10s')
    if os.getpriority(os.PRIO_PROCESS,0)!=0:
        raise RuntimeError('Controller must have nice=0')
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    if torch.__version__!='2.1.0+cu118' or not torch.cuda.is_available():
        raise RuntimeError('Use retained CE torch 2.1.0+cu118 CUDA environment')
    p.ROOT.mkdir(parents=True,exist_ok=True)
    with (p.ROOT/'controller.lock').open('a') as controller_lock:
        fcntl.flock(controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen = p.read(p.ROOT/'frozen.json') if (p.ROOT/'frozen.json').exists() else p.prepare()
        p.verify_frozen(frozen)
        if args.prepare_only:
            print('Frozen: 45 cells, 3807 total, 243 reused, 3564 new; 27 zero-KD gates',flush=True)
            return
        tests = p.read(p.ROOT/'unit_tests.json')
        if tests['exit_code']!=0 or tests['test_sha256']!=f.sha(f.ROOT/'tests/test_all45_nocam_vs_kd.py'):
            raise RuntimeError('Unit test evidence required before any training')
        active = recover(frozen)
        f.write_json(p.ROOT/'resource_policy.json',dict(own_workers_limit=args.workers,own_host_cap=args.own_host_cap,max_per_gpu=args.max_per_gpu,poll_seconds=args.poll_seconds,controller_nice=0,worker_nice=10,min_free_mb=12000,max_utilization_percent=75.0,exclude_other_user_gpus=True,CPU_threads=1,interop_threads=1,dataloader_workers=0,accounting='os.getuid NVIDIA compute PIDs plus durable own pre-CUDA reservations under shared dispatch lock',observability_limit='Independent launchers with pre-CUDA reservations are not visible through NVIDIA metadata; shared lock coordinates launch decisions. Only /proc PID ownership is read for NVIDIA compute PIDs. Unrelated jobs and other users GPUs are never touched.'))
        if args.parity_only:
            batch(p.parity_jobs(),frozen,args.workers,args.poll_seconds,'parity',active,max_per_gpu=args.max_per_gpu,own_host_cap=args.own_host_cap)
            parity_gate(frozen)
            print('All 27 zero-KD teacher/student native parity gates passed',flush=True)
            return
        parity_gate(frozen)
        from experiments.bidir.report_all45_nocam_vs_kd import report
        report(frozen,allow_partial=True)
        for index,(pair,ds) in enumerate(p.CASES):
            specs = [p.job(pair,ds,arm,s,z) for s in range(p.DATASETS[ds]) for z in p.SEEDS for arm in p.ARMS]
            if not batch(specs,frozen,args.workers,args.poll_seconds,f'cell {index+1}/45 {pair}/{ds}',active,max_per_gpu=args.max_per_gpu,own_host_cap=args.own_host_cap):
                continue
            result = report(frozen,allow_partial=True)
            print(f'CELL COMPLETE {index+1}/45 {pair}/{ds}; new={result["new_complete_jobs"]}/3564',flush=True)
            f.write_json(p.ROOT/'milestone.json',dict(updated_unix=time.time(),last_cell=pair+'/'+ds,complete_cells=result['complete_cells'],new_complete_jobs=result['new_complete_jobs'],reused_jobs=result['reused_jobs']))
        result = report(frozen,allow_partial=False)
        f.write_json(p.ROOT/'final_validation.json',dict(new_complete_jobs=3564,reused_jobs=243,total_jobs=3807,cells=45,all_exact_teacher_predictions=True,all_folding_verified=True,no_retained_weights=True,frozen_sha256=p.frozen_hash(frozen)))
        f.write_json(p.ROOT/'controller.json',dict(pid=os.getpid(),stage='complete',updated_unix=time.time(),total=3564,completed=3564,active={}))
        print('All 3564 new jobs complete; strict final 45-cell reports written',flush=True)


if __name__ == '__main__':
    main()
