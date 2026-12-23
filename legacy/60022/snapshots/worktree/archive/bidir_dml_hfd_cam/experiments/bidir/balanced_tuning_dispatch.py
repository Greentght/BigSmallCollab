"""Resource-only balanced dispatch for an already frozen tuning experiment."""
import argparse
import fcntl
import hashlib
import os
import signal
import time

from experiments.bidir import tune_fewshot_queue as queue
from experiments.bidir.tune_fewshot_protocol import cfg_load, roots, report_json


def balanced_slots(cfg, devices, active):
    counts={gpu:len(pids)+sum(assigned==gpu and pid not in pids for pid,assigned in active.items())
            for gpu,pids in devices.items()}
    slots=[]
    for _ in range(max(0,cfg['max_workers']-len(active))):
        eligible=[gpu for gpu,n in counts.items() if n<cfg['gpu_process_limit']]
        if not eligible:break
        gpu=min(eligible,key=lambda g:(counts[g],g))
        slots.append(gpu);counts[gpu]+=1
    return slots


def available(cfg):
    return balanced_slots(cfg,queue.gpu_processes(),queue.active_workers())


def drain(pid,root):
    from pathlib import Path
    command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    if not {b'experiments.bidir.tune_fewshot_queue',b'experiments.bidir.balanced_tuning_dispatch'}.intersection(command):
        raise ValueError('Takeover PID does not belong to this experiment controller')
    os.kill(pid,signal.SIGSTOP)
    stopped=True
    try:
        while queue.active_workers():
            print(f'Waiting for {len(queue.active_workers())} existing workers to finish',flush=True)
            time.sleep(3)
        # Terminate only the drained controller; all training workers finished.
        os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);stopped=False
        while True:
            with (root/'queue.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:time.sleep(1);continue
                fcntl.flock(lock,fcntl.LOCK_UN);break
    finally:
        if stopped:os.kill(pid,signal.SIGCONT)


def main():
    p=argparse.ArgumentParser();p.add_argument('--takeover-pid',type=int);args=p.parse_args()
    cfg=cfg_load();root,report=roots(cfg)
    if args.takeover_pid:drain(args.takeover_pid,root)
    from pathlib import Path
    report_json(report,'resource_dispatch.json',{'policy':'least_compute_processes_then_gpu_index',
        'process_limit':cfg['gpu_process_limit'],'max_workers_global':10,'cpu_threads_per_worker':1,
        'numerical_code_or_configuration_changed':False,'updated_at_unix':time.time(),
        'dispatcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    from experiments.bidir.tuning_resources import install
    install(queue,cfg)
    queue.main()


if __name__=='__main__':main()
