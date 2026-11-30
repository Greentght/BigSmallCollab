"""Resource-only GPU policy, independent of frozen numerical experiment identities."""
from __future__ import annotations

import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,workers,pid_start
from experiments.bidir.nine_tuning_protocol import ROOT,sha,digest,write_json
from experiments.storage import require_report_output

CONFIG=ROOT/'configs/experiments/gpu_dispatch.yaml'


def settings():
    policy=yaml.safe_load(CONFIG.read_text())
    if (policy['policy']!='utilization_then_process_count' or
            policy['utilization_threshold_percent']!=100 or policy['saturated_process_limit']!=3 or
            policy['shared_workers_limit']!=10 or policy['cpu_threads_per_worker']!=1 or policy['num_workers']!=0):
        raise ValueError('Unexpected user-authorized GPU/CPU resource policy')
    return policy


def snapshot():
    info=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free',
                                  '--format=csv,noheader,nounits'],text=True,timeout=15)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                  '--format=csv,noheader,nounits'],text=True,timeout=15)
    records=[]
    for line in info.splitlines():
        index,uuid,util,free=[x.strip() for x in line.split(',')]
        pids={int(x.split(',')[1].strip()) for x in apps.splitlines() if x.split(',')[0].strip()==uuid}
        try:util=float(util)
        except ValueError:util=None
        records.append(dict(gpu=int(index),utilization_percent=util,free_mb=int(free),pids=sorted(pids)))
    return records


def eligible_gpus(records,active,policy,preferred_gpu=None):
    """Low utilization first; only saturated cards use the three-process gate."""
    choices=[]
    for item in records:
        gpu=item['gpu'];util=item['utilization_percent'];pids=set(item['pids'])
        reserved=sum(w['gpu']==gpu and pid not in pids for pid,w in active.items())
        if (util is None or not 0<=util<=100 or item['free_mb']<policy['min_free_gpu_mb'] or
                (preferred_gpu is not None and gpu!=preferred_gpu)):
            continue
        # Let the last assigned worker initialize CUDA before sampling this card again.
        if reserved:continue
        saturated=util>=policy['utilization_threshold_percent']
        if saturated and len(pids)>=policy['saturated_process_limit']:continue
        choices.append({**item,'processes':len(pids),
                        'reason':'saturated_process_count_below_3' if saturated else 'utilization_below_100'})
    return sorted(choices,key=lambda x:(x['utilization_percent'],x['processes'],-x['free_mb'],x['gpu']))


def provenance(policy):
    files=[CONFIG,Path(__file__),ROOT/'experiments/bidir/launch_gpu_dispatch.py']
    record=dict(policy=policy,code_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
                authorization='2026-11-30: inspect utilization first; at 100 percent inspect process count',
                frozen_training_files_modified=False)
    return {**record,'policy_sha256':digest(record)}


def activate(queue,target):
    """Replace controller dispatch only; original workers and manifests are unchanged."""
    policy=settings();identity=provenance(policy);cfg=queue.settings();_,report=queue.roots(cfg)
    write_json(require_report_output(report/'resource_policy.json'),{**identity,'activated_unix':time.time()})
    module={'at':'experiments.bidir.run_tuned_at','teacher':'experiments.bidir.run_teacher_direction'}[target]

    def spawn(self,spec,out,smoke,extra,preferred_gpu):
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            local=sum(w['folder'].startswith(str(self.root)+'/') for w in active.values())
            if len(active)>=min(policy['shared_workers_limit'],self.cfg['shared_workers_limit']) or local>=self.cfg['workers']:
                return None
            try:records=snapshot()
            except (subprocess.SubprocessError,OSError,ValueError) as exc:
                write_json(require_report_output(self.report/'dispatch_snapshot.json'),
                    dict(updated_unix=time.time(),error=f'{type(exc).__name__}: {exc}',policy_sha256=identity['policy_sha256']))
                return None
            choices=eligible_gpus(records,active,policy,preferred_gpu)
            write_json(require_report_output(self.report/'dispatch_snapshot.json'),dict(updated_unix=time.time(),
                policy_sha256=identity['policy_sha256'],shared_workers=len(active),records=records,
                eligible_gpus=[x['gpu'] for x in choices],preferred_gpu=preferred_gpu))
            if not choices:return None
            selected=choices[0];gpu=selected['gpu'];out.mkdir(parents=True,exist_ok=True);queue.persist(out/'job.json',spec)
            command=[sys.executable,'-u','-B','-m',module,'--folder',str(out),'--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:command.append('--smoke')
            command.extend(extra)
            dispatch=dict(updated_unix=time.time(),policy_sha256=identity['policy_sha256'],selected_gpu=selected,
                cpu_threads_per_worker=1,num_workers=0,job_id=spec['id'],smoke=smoke)
            write_json(out/'dispatch.json',dispatch)
            event={k:dispatch[k] for k in ('updated_unix','policy_sha256','job_id','smoke')}
            event.update(gpu=gpu,utilization_percent=selected['utilization_percent'],
                processes=selected['processes'],free_mb=selected['free_mb'],reason=selected['reason'])
            path=require_report_output(self.report/'dispatch_events.csv');has_header=path.exists() and path.stat().st_size>0
            with path.open('a',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(event))
                if not has_header:writer.writeheader()
                writer.writerow(event)
            with (out/'worker.log').open('a') as stream:
                process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            print(f"dispatch {target} gpu={gpu} utilization={selected['utilization_percent']}% "
                  f"processes={selected['processes']} reason={selected['reason']} job={spec['id']}",flush=True)
            return process,dict(pid=process.pid,start=pid_start(process.pid),gpu=gpu,folder=str(out),job=spec,log=str(out/'worker.log'))

    queue.Controller.spawn=spawn
