"""Persistent bounded post-AT queue, sharing the existing GPU resource lock."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'
import argparse
import atexit
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import post_at_pilot_protocol as p
from experiments.bidir import queue_param_batch1 as base
from experiments.bidir.gpu_dispatch import settings as resource_settings,snapshot,eligible_gpus,provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,pid_start,workers


class Controller(base.Controller):
    def status(self,stage,active,failures,final=None):
        counts={name:dict(completed=sum(p.complete(self.root,s) for s in self.jobs if s['condition']==name),
                          total=sum(s['condition']==name for s in self.jobs)) for name in p.CONDITIONS}
        p.write_json(self.report/'controller.json',dict(stage=stage,controller_pid=os.getpid(),
            controller_start=pid_start(os.getpid()),completed=sum(v['completed'] for v in counts.values()),
            total=len(self.jobs),conditions=counts,active=list(active.values()),failures=failures,
            epochs=100,seeds=self.cfg['seeds'],runtime_sha256=self.frozen['runtime_sha256'],updated_unix=time.time()))

    def report_now(self):
        subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_post_at_pilot'],cwd=p.ROOT,check=True)

    def spawn(self,spec,out,smoke,extra,preferred_gpu):
        policy=resource_settings()
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            if len(active)>=policy['shared_workers_limit'] or sum(w['folder'].startswith(str(self.root)+'/') for w in active.values())>=self.cfg['workers']:
                return None
            records=snapshot();choices=eligible_gpus(records,active,policy,preferred_gpu)
            p.write_json(self.report/'dispatch_snapshot.json',dict(updated_unix=time.time(),records=records,
                shared_workers=len(active),eligible_gpus=[r['gpu'] for r in choices]))
            if not choices:return None
            choice=choices[0];gpu=choice['gpu'];out.mkdir(parents=True,exist_ok=True)
            p.write_json(out/'job.json',spec)
            command=[sys.executable,'-u','-B','-m','experiments.bidir.run_post_at_pilot',
                     '--folder',str(out),'--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:command.append('--smoke')
            command.extend(extra)
            event=dict(updated_unix=time.time(),gpu=gpu,utilization_percent=choice['utilization_percent'],
                processes=choice['processes'],free_mb=choice['free_mb'],reason=choice['reason'],job_id=spec['id'],smoke=smoke)
            p.write_json(out/'dispatch.json',event)
            path=self.report/'dispatch_events.csv';header=path.exists() and path.stat().st_size>0
            with path.open('a',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(event))
                if not header:writer.writeheader()
                writer.writerow(event)
            with (out/'worker.log').open('a') as stream:
                process=subprocess.Popen(command,cwd=p.ROOT,stdout=stream,stderr=subprocess.STDOUT)
            print(f"dispatch {spec['condition']} {spec['pair']} {spec['dataset']} gpu={gpu} smoke={smoke}",flush=True)
            return process,dict(pid=process.pid,start=pid_start(process.pid),gpu=gpu,folder=str(out),
                                job=spec,log=str(out/'worker.log'))

    def preflight(self):
        marker=self.report/'preflight.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:
                raise ValueError('Preflight identity changed')
            return True
        tests=[p.make_job(self.cfg,self.frozen,c,0,666,method,'search')
               for method in p.CONDITIONS for c in self.cfg['cases']]
        missing=[s for s in tests if not (self.root/'smoke/preflight'/s['id']/'evaluation.json').exists()]
        if not self.batch(missing,'preflight',smoke=True):return False
        # All three numerical construction paths must match the pre-existing runner.
        baselines=[p.make_job(self.cfg,self.frozen,self.cfg['cases'][i],0,666,'baseline','search') for i in (0,3,4)]
        missing=[s for s in baselines if not (self.root/'smoke/baseline_parity'/s['id']/'baseline_parity.json').exists()]
        if not self.batch(missing,'baseline_parity',smoke=True,tag='baseline_parity',extra=('--baseline-parity',)):return False
        for case_index,method in ((0,'pcgrad'),(1,'bd_kd'),(4,'cat_kd')):
            s=next(s for s in tests if s['pair']==self.cfg['cases'][case_index]['pair'] and
                   s['dataset']==self.cfg['cases'][case_index]['dataset'] and s['condition']==method)
            original=self.root/'smoke/preflight'/s['id'];resume=self.root/'smoke/resume'/s['id']
            gpu=json.loads((original/'progress.json').read_text())['gpu']
            if not (resume/'evaluation.json').exists():
                if not (resume/'training_state.pt').exists():
                    if not self.batch([s],'resume',smoke=True,tag='resume',extra=('--stop-after','1'),preferred_gpu=gpu):return False
                if not self.batch([s],'resume',smoke=True,tag='resume',preferred_gpu=gpu):return False
            a,b=[json.loads((directory/'evaluation.json').read_text()) for directory in (original,resume)]
            for field in ('identity','final_model_sha256','final_head_sha256','models','predictions_sha256'):
                if a[field]!=b[field]:raise ValueError('Interrupted and uninterrupted training differ: '+field)
        for case in self.cfg['cases']:
            docs=[]
            for method in ('cam_ce','cat_kd'):
                s=next(s for s in tests if (s['pair'],s['dataset'],s['condition'])==(case['pair'],case['dataset'],method))
                docs.append(json.loads((self.root/'smoke/preflight'/s['id']/'evaluation.json').read_text())['identity'])
            for field in ('initial_cam_sha256','initial_model_sha256','initial_head_sha256','train_uid_sha256','evaluation_uid_sha256'):
                if docs[0][field]!=docs[1][field]:raise ValueError('CAT and its CE-only head control differ: '+field)
        p.write_json(marker,dict(status='passed',runtime_sha256=self.frozen['runtime_sha256'],
            smoke_units=20,baseline_parity_units=3,resume_checks=3,calibration_only=True,
            checks=['five native model/input pairs','full four-second main inference','both IFNet bands',
                    'BD-KD and CAT detached receiving directions','symmetric PCGrad with private RNG',
                    'matched CAT-head initialization and CE control','native/legacy baseline parity','exact resume']))
        return True


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    cfg=p.settings();root,report=p.roots(cfg);root.mkdir(parents=True,exist_ok=True)
    base.roots=p.roots;base.folder=p.folder;base.complete=p.complete;base.fingerprint=p.fingerprint
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=p.prepare(cfg);jobs=p.make_jobs(cfg,frozen)
        manifest=dict(config=cfg,jobs=jobs,total_units=528,units_per_condition=132,automatic_search=False,
                      reused_baselines=['CE','DML-DS','DML-DS+AT'],base_recipe_frozen=True)
        for destination in (root/'manifest.json',report/'manifest.json'):
            if destination.exists() and json.loads(destination.read_text())!=manifest:raise ValueError('Manifest changed')
            p.write_json(destination,manifest)
        p.write_json(report/'resource_policy.json',provenance(resource_settings()))
        controller=Controller(cfg,manifest,frozen);controller.status('prepared',{},[]);controller.report_now()
        if args.prepare_only:
            print(json.dumps(dict(total_units=528,new_methods=3,cam_head_control=132,epochs=100)));return
        base.registry(cfg);atexit.register(base.registry,cfg,True)
        if not controller.preflight():return
        if not controller.batch([s for s in jobs if not p.complete(root,s)],'formal_training'):return
        controller.status('complete',{},[]);controller.report_now()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        c=p.settings();_,r=p.roots(c);path=r/'controller.json'
        old=json.loads(path.read_text()) if path.exists() else {}
        p.write_json(path,{**old,'stage':'error','error':f'{type(exc).__name__}: {exc}','updated_unix':time.time()})
        raise
