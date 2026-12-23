"""Bounded step-0 diagnosis queue: <=4 local workers, shared GPU policy, nice 10, 10 s polling."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'
import argparse
import atexit
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import teacher_gate_protocol as p
from experiments.bidir import queue_param_batch1 as base
from experiments.bidir.gpu_dispatch import settings as resource_settings,snapshot,eligible_gpus,provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,pid_start,workers

WORKER='experiments.bidir.run_teacher_gate'


class Controller:
    def __init__(self,cfg,manifest,frozen):
        self.cfg=cfg;self.root,self.report=p.roots(cfg);self.jobs=manifest['jobs'];self.frozen=frozen;self.last_report=0

    def status(self,stage,active,failures):
        counts={name:dict(completed=sum(p.complete(self.root,s) for s in self.jobs if s['condition']==name),
                          total=sum(s['condition']==name for s in self.jobs)) for name in p.CONDITIONS}
        p.write_json(self.report/'controller.json',dict(stage=stage,controller_pid=os.getpid(),
            controller_start=pid_start(os.getpid()),completed=sum(v['completed'] for v in counts.values()),
            total=len(self.jobs),conditions=counts,active=list(active.values()),failures=failures,
            epochs=100,seeds=self.cfg['seeds'],runtime_sha256=self.frozen['runtime_sha256'],updated_unix=time.time()))

    def report_now(self,force=False):
        if force or time.monotonic()-self.last_report>600:
            subprocess.run(['nice','-n',str(self.cfg['nice']),sys.executable,'-B','-m','experiments.bidir.report_teacher_gate'],
                           cwd=p.ROOT,check=True)
            self.last_report=time.monotonic()

    def spawn(self,spec,out,smoke,extra,preferred_gpu):
        policy=resource_settings()
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            local=sum(w['folder'].startswith(str(self.root)+'/') for w in active.values())
            if len(active)>=policy['shared_workers_limit'] or local>=self.cfg['workers']:return None
            records=snapshot();choices=eligible_gpus(records,active,policy,preferred_gpu)
            p.write_json(self.report/'dispatch_snapshot.json',dict(updated_unix=time.time(),records=records,
                shared_workers=len(active),eligible_gpus=[r['gpu'] for r in choices]))
            if not choices:return None
            choice=choices[0];gpu=choice['gpu'];out.mkdir(parents=True,exist_ok=True)
            p.write_json(out/'job.json',spec)
            command=['nice','-n',str(self.cfg['nice']),sys.executable,'-u','-B','-m',WORKER,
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
            print(f"dispatch {spec['condition']} {spec['pair']} {spec['dataset']} s{spec['subject']} seed{spec['seed']} gpu={gpu} smoke={smoke}",flush=True)
            return process,dict(pid=process.pid,start=pid_start(process.pid),gpu=gpu,folder=str(out),job=spec,log=str(out/'worker.log'))

    def batch(self,specs,stage,smoke=False,tag='preflight',extra=(),preferred_gpu=None):
        pending=list(specs);active={};processes={};attempts=Counter();failures=[];last_status=0;last_code=0
        def output(spec):return self.root/'smoke'/tag/spec['id'] if smoke else p.folder(self.root,spec)
        for pid,item in workers().items():  # adopt workers that survived a controller restart
            path=Path(item['folder'])
            if not str(path).startswith(str(self.root)+'/') or not (path/'job.json').exists():continue
            spec=json.loads((path/'job.json').read_text())
            if spec in pending and path==output(spec):
                pending.remove(spec);active[spec['id']]={**item,'pid':pid,'job':spec,'log':str(path/'worker.log')}
        while pending or active:
            for key,item in list(active.items()):
                proc=processes.get(key);code=proc.poll() if proc else (None if pid_start(item['pid'])==item['start'] else 0)
                if code is None:continue
                spec=item['job'];out=Path(item['folder'])
                if smoke and '--stop-after' in extra:
                    requested=int(extra[extra.index('--stop-after')+1])
                    ok=((out/'training_state.pt').exists() and (out/'progress.json').exists() and
                        json.loads((out/'progress.json').read_text())['epoch']==requested)
                elif smoke and '--baseline-parity' in extra:ok=(out/'baseline_parity.json').exists()
                else:ok=(out/'evaluation.json').exists() if smoke else p.complete(self.root,spec)
                if code!=0 or not ok:
                    if attempts[key]<2:pending.append(spec)
                    else:failures.append({**item,'exit_code':code})
                active.pop(key);processes.pop(key,None)
            if failures and not active:
                self.status('error',active,failures);raise RuntimeError(f'Teacher-gate worker failures: {failures}')
            if time.monotonic()-last_code>60:
                if p.fingerprint()[0]!=self.frozen['runtime_sha256']:raise ValueError('Frozen numerical code changed')
                last_code=time.monotonic()
            stopping=(self.root/'stop').exists()
            if stopping and not active:
                self.status('stopped',active,failures);return False
            if not stopping and not failures and pending and len(active)<self.cfg['workers']:
                started=self.spawn(pending[0],output(pending[0]),smoke,extra,preferred_gpu)
                if started:
                    process,item=started;spec=pending.pop(0);key=spec['id']
                    attempts[key]+=1;processes[key]=process;active[key]=item
            if time.monotonic()-last_status>60:
                self.status(stage,active,failures);last_status=time.monotonic()
                if not smoke:self.report_now()
            time.sleep(self.cfg['poll_seconds'])
        self.status(stage,{},[])
        return True

    def preflight(self):
        marker=self.report/'preflight.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:
                raise ValueError('Preflight identity changed')
            return True
        smoke=lambda case,condition:p.make_job(self.cfg,self.frozen,case,0,666,condition,phase='search')
        cases=self.cfg['cases']
        # (1) Without a trigger, every non-cosine condition equals the original kernel bit for bit.
        tests=[smoke(c,k) for k in ('dml_ds','big_ce_joint','teacher_converge_gate','teacher_freeze_at_converge') for c in cases]
        missing=[s for s in tests if not (self.root/'smoke/parity'/s['id']/'baseline_parity.json').exists()]
        if missing and not self.batch(missing,'parity',smoke=True,tag='parity',extra=('--baseline-parity',)):return False
        for s in tests:
            i=json.loads((self.root/'smoke/parity'/s['id']/'evaluation.json').read_text())['identity']['directional_loss_parameters']
            q=s['parameters']
            if i['big_DS']!=q['alpha_teacher'] or i['big_from_small_KL']!=q['lambda_teacher_from_student'] or \
               i['small_DS']!=q['alpha_student'] or i['small_from_big_KL']!=q['lambda_student_from_teacher']:
                raise ValueError('Condition override did not reach the objective')
        # (2) A forced trigger after epoch 1 must actually change the epoch-2 update as specified.
        forced=[smoke(c,k) for k in ('teacher_converge_gate','teacher_freeze_at_converge') for c in cases]
        extra=('--force-trigger-after','1')
        missing=[s for s in forced if not (self.root/'smoke/trigger'/s['id']/'evaluation.json').exists()]
        if missing and not self.batch(missing,'trigger',smoke=True,tag='trigger',extra=extra):return False
        for s in forced:
            d=json.loads((self.root/'smoke/trigger'/s['id']/'training.json').read_text())['dynamics']
            if d[0]['triggered_after_epoch']!=1 or d[1]['gated']!=(s['mode']=='converge_gate') or d[1]['frozen_big']!=(s['mode']=='converge_freeze'):
                raise ValueError('Forced trigger did not switch the mode')
            if d[1]['head_sha256'][0]!=d[0]['head_sha256'][0]:raise ValueError('Gated/frozen big DS heads still moved')
            if d[1]['model_sha256'][1]==d[0]['model_sha256'][1]:raise ValueError('Small model stopped learning')
            moved=d[1]['model_sha256'][0]!=d[0]['model_sha256'][0]
            if moved!=(s['mode']=='converge_gate'):raise ValueError('Big model update does not match the mode')
        # (3) Cosine gate runs and records finite gates.
        cos=[smoke(c,'cos_gate') for c in cases]
        missing=[s for s in cos if not (self.root/'smoke/cos'/s['id']/'evaluation.json').exists()]
        if missing and not self.batch(missing,'cos',smoke=True,tag='cos'):return False
        for s in cos:
            d=json.loads((self.root/'smoke/cos'/s['id']/'training.json').read_text())['dynamics']
            if any(r['cos_gate'] is None or not 0<=r['cos_gate']['mean']<=1 for r in d):raise ValueError('Cosine gate not recorded')
        # (4) Exact resume, including the persisted trigger state.
        for s,tag_extra,origin in ((forced[3],extra,'trigger'),(cos[1],(),'cos')):
            original=self.root/'smoke'/origin/s['id'];resume=self.root/'smoke/resume'/s['id']
            gpu=json.loads((original/'progress.json').read_text())['gpu']
            if not (resume/'evaluation.json').exists():
                if not (resume/'training_state.pt').exists():
                    if not self.batch([s],'resume',smoke=True,tag='resume',extra=('--stop-after','1')+tag_extra,preferred_gpu=gpu):return False
                if not self.batch([s],'resume',smoke=True,tag='resume',extra=tag_extra,preferred_gpu=gpu):return False
            a,b=[json.loads((d/'evaluation.json').read_text()) for d in (original,resume)]
            for field in ('identity','final_model_sha256','final_head_sha256','models'):
                if a[field]!=b[field]:raise ValueError('Interrupted and uninterrupted training differ: '+field)
        p.write_json(marker,dict(status='passed',runtime_sha256=self.frozen['runtime_sha256'],
            parity_units=len(tests),forced_trigger_units=len(forced),cosine_units=len(cos),resume_checks=2,calibration_only=True,
            checks=['untriggered conditions bit-identical to run_repair_eight.run','forced trigger gates/freezes the big model only',
                    'small model keeps learning','finite cosine gates','exact resume with trigger state']))
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    cfg=p.settings();root,report=p.roots(cfg);root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=p.prepare(cfg);jobs=p.make_jobs(cfg,frozen)
        manifest=dict(config=cfg,jobs=jobs,total_units=len(jobs),units_per_condition=len(jobs)//len(p.CONDITIONS),
                      automatic_search=False,selection='fixed_terminal_epoch',outer_test_evaluated_once=True)
        for destination in (root/'manifest.json',report/'manifest.json'):
            if destination.exists() and json.loads(destination.read_text())!=manifest:raise ValueError('Manifest changed')
            p.write_json(destination,manifest)
        p.write_json(report/'resource_policy.json',{**provenance(resource_settings()),'local_workers':cfg['workers'],
                     'nice':cfg['nice'],'poll_seconds':cfg['poll_seconds']})
        controller=Controller(cfg,manifest,frozen);controller.status('prepared',{},[])
        if args.prepare_only:
            print(json.dumps(dict(total_units=len(jobs),runtime_sha256=frozen['runtime_sha256'])));return
        base.registry(cfg);atexit.register(base.registry,cfg,True)
        if not controller.preflight():return
        if args.preflight_only:
            print('preflight passed');return
        if not controller.batch([s for s in jobs if not p.complete(root,s)],'formal_training'):return
        controller.status('complete',{},[]);controller.report_now(force=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        c=p.settings();_,r=p.roots(c);path=r/'controller.json'
        old=json.loads(path.read_text()) if path.exists() else {}
        p.write_json(path,{**old,'stage':'error','error':f'{type(exc).__name__}: {exc}','updated_unix':time.time()})
        raise
