"""Persistent finite queue: only DML-DS and DML-DS+AT, no new baselines."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import atexit
import fcntl
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from experiments.bidir import repair_cv_protocol as p, queue_param_batch1 as base
from experiments.bidir.gpu_dispatch import settings as resource_settings,snapshot,eligible_gpus,provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,workers,pid_start
from experiments.bidir.repair_eight_progress import complete as readable_completion


def persist(path, value):
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Immutable manifest changed')
    p.write_json(path,value)


class Controller(base.Controller):
    def status(self,stage,active,failures,final=None):
        p.write_json(self.report/'controller.json',dict(stage=stage,controller_pid=os.getpid(),controller_start=pid_start(os.getpid()),
            completed=sum(readable_completion(self.root,s) for s in self.jobs),total=len(self.jobs),
            active=list(active.values()),failures=failures,epochs=100,seeds=[666,667,668],
            methods=['dml_ds','dml_ds_at'],new_ce_or_ds_only_jobs=0,updated_unix=time.time(),runtime_sha256=self.frozen['runtime_sha256']))

    def report_now(self):
        if time.monotonic()-getattr(self,'last_export',0)<300:return
        self.last_export=time.monotonic()
        result=subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_repair_cv'],cwd=p.ROOT)
        if result.returncode:p.write_json(self.report/'report_error.json',dict(exit_code=result.returncode,workers_continue=True))
        else:(self.report/'report_error.json').unlink(missing_ok=True)

    def spawn(self,spec,out,smoke,extra,preferred_gpu):
        policy=resource_settings()
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            local=sum(w['folder'].startswith(str(self.root)+'/') for w in active.values())
            if len(active)>=policy['shared_workers_limit'] or local>=self.cfg['workers']:return None
            try:records=snapshot()
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                p.write_json(self.report/'dispatch_error.json',dict(error=str(exc),updated_unix=time.time()));return None
            choices=eligible_gpus(records,active,policy,preferred_gpu)
            if not choices:return None
            selected=choices[0];gpu=selected['gpu'];out.mkdir(parents=True,exist_ok=True);p.write_json(out/'job.json',spec)
            cmd=[sys.executable,'-u','-B','-m','experiments.bidir.run_repair_cv','--folder',str(out),'--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:cmd.append('--smoke')
            cmd.extend(extra)
            with (out/'worker.log').open('a') as stream:
                child=subprocess.Popen(cmd,cwd=p.ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            p.write_json(out/'dispatch.json',dict(policy=provenance(policy),selected_gpu=selected,pid=child.pid,
                python=sys.executable,cpu_threads=1,dataloader_workers=0,updated_unix=time.time()))
            print(f"repair {spec['stage']} {spec['profile']} {spec['pair']} {spec['dataset']} subject={spec['subject']} seed={spec['seed']} gpu={gpu} smoke={smoke}",flush=True)
            return child,dict(pid=child.pid,start=pid_start(child.pid),gpu=gpu,folder=str(out),job=spec,log=str(out/'worker.log'))

    def preflight(self):
        marker=self.report/'preflight.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:raise ValueError('CV preflight runtime changed')
            return True
        ds=[s for s in self.jobs if s['subject']==0 and s['seed']==666 and s['profile']=='D0' and s['inner_fold'] in (0,2)]
        fake=dict(selected={c['pair']+':'+c['dataset']:dict(profile='D0',parameters=p.defaults(self.frozen['recipes'][c['pair']+':'+c['dataset']]['dml_ds'],'dml_ds')) for c in self.cfg['cases'] if 'D' in c['stages']})
        at=[s for s in p.make_jobs(self.cfg,self.frozen,'B',fake) if s['subject']==0 and s['seed']==666 and s['profile']=='B0' and s['inner_fold']==0]
        tests=ds+at
        if not self.batch(tests,'preflight_cv',smoke=True):return False
        resume=next(s for s in ds if s['pair']=='cbramod_ifnet' and s['inner_fold']==0)
        out=self.root/'smoke/resume'/resume['id']
        gpu=json.loads((self.root/'smoke/preflight'/resume['id']/'dispatch.json').read_text())['selected_gpu']['gpu']
        if not (out/'evaluation.json').exists():
            if not (out/'training_state.pt').exists():
                if not self.batch([resume],'preflight_resume',smoke=True,tag='resume',extra=('--stop-after','1'),preferred_gpu=gpu):return False
            if not self.batch([resume],'preflight_resume',smoke=True,tag='resume',preferred_gpu=gpu):return False
        original=json.loads((self.root/'smoke/preflight'/resume['id']/'evaluation.json').read_text())
        restored=json.loads((out/'evaluation.json').read_text())
        if original!=restored:raise ValueError('CV interrupted and uninterrupted runs differ')
        p.write_json(marker,dict(status='passed',runtime_sha256=self.frozen['runtime_sha256'],
            real_data_units=len(tests),resume_checks=1,inner_folds=3,
            checks=['disjoint frozen calibration folds','each calibration trial validated once',
                    'logits equal actual saved argmax','teacher and student AT gradients',
                    'native and legacy RNG preserved','exact interrupted resume']))
        return True


def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    cfg=p.settings();root,report=p.roots(cfg);root.mkdir(parents=True,exist_ok=True)
    base.complete=readable_completion;base.folder=p.folder;base.fingerprint=p.fingerprint;base.roots=p.roots
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=p.prepare(cfg);dj=p.make_jobs(cfg,frozen,'D');persist(report/'manifest_D.json',dict(jobs=dj,stage='D',new_ce_or_ds_only_jobs=0))
        controller=Controller(cfg,dict(jobs=dj),frozen);controller.status('prepared',{},[])
        if args.prepare_only:print(json.dumps(dict(D_search=1575,B_search=1575,max_final_refits=237,new_ce_or_ds_only_jobs=0)));return
        base.registry(cfg);atexit.register(base.registry,cfg,True)
        if not controller.preflight():return
        if not controller.batch([s for s in dj if not readable_completion(root,s)],'D_search'):return
        d=p.select(cfg,root,dj,'D');persist(report/'selection_D.json',d)
        bj=p.make_jobs(cfg,frozen,'B',d);persist(report/'manifest_B.json',dict(jobs=bj,stage='B',selection_D_sha256=p.digest(d),new_ce_or_ds_only_jobs=0))
        controller.jobs=dj+bj
        if not controller.batch([s for s in bj if not readable_completion(root,s)],'B_search'):return
        b=p.select(cfg,root,bj,'B');persist(report/'selection_B.json',b)
        final=p.final_jobs(cfg,frozen,d,b);persist(root/'final_manifest.json',dict(jobs=final,selection_D=d,selection_B=b,new_ce_or_ds_only_jobs=0))
        controller.jobs=dj+bj+final
        if not controller.batch([s for s in final if not readable_completion(root,s)],'final_refits',final=final):return
        from experiments.bidir.repair_cv_publish import publish
        for attempt in range(3):
            try:
                publish(cfg,frozen,final,d,b)
                (report/'publication_error.json').unlink(missing_ok=True)
                break
            except Exception as exc:
                p.write_json(report/'publication_error.json',dict(error=f'{type(exc).__name__}: {exc}',
                    numerical_training_complete=True,attempt=attempt+1,updated_unix=time.time()))
                controller.status('training_complete_publication_retry',{},[],final)
                if attempt==2:
                    controller.status('training_complete_publication_pending',{},[],final);return
                time.sleep(30)
        controller.status('complete',{},[],final);controller.last_export=0;controller.report_now()


if __name__=='__main__':main()
