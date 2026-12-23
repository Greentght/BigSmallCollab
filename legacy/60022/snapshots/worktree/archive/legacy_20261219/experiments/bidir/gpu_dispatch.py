"""Resource-only GPU policy, independent of frozen numerical experiment identities."""
from __future__ import annotations

from pathlib import Path
import subprocess

import yaml

from experiments.bidir.protocol_utils import ROOT, sha, digest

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
