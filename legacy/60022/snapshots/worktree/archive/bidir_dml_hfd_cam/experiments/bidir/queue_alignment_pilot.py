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

from experiments.bidir import alignment_pilot_protocol as p, queue_param_batch1 as base
from experiments.bidir.gpu_dispatch import settings as resource_settings,snapshot,eligible_gpus,provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,workers,pid_start
readable_completion = p.complete


def persist(path, value):
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Immutable manifest changed')
    p.write_json(path,value)


class Controller(base.Controller):
    def gradient_recheck(self):
        source=p.ROOT/'experiments/bidir/audit_input_attention_v2.py'
        marker=self.report/'input_gradient_feasibility_v2.json'
        if marker.exists():
            result=json.loads(marker.read_text())
            if (result.get('diagnostic_implementation_sha256')==p.sha(source) and
                len(result.get('results',[]))==3):return True
        tests=[s for s in self.jobs if s['subject']==0 and s['seed']==666 and s['inner_fold']==0 and s['profile']=='projected_dp']
        tag='input_gradient_v2_'+p.sha(source)[:12]
        self.worker_module='experiments.bidir.audit_input_attention_v2'
        try:
            if not self.batch(tests,'input_gradient_revision2',smoke=True,tag=tag):return False
        finally:
            self.worker_module='experiments.bidir.run_alignment_pilot'
        checks=[json.loads((self.root/'smoke'/tag/s['id']/'evaluation.json').read_text()) for s in tests]
        p.write_json(marker,dict(diagnostic_revision=2,diagnostic_implementation_sha256=p.sha(source),
            results=checks,classification_improvement_established=False))
        return True

    def status(self,stage,active,failures,final=None):
        p.write_json(self.report/'controller.json',dict(stage=stage,controller_pid=os.getpid(),controller_start=pid_start(os.getpid()),
            completed=sum(readable_completion(self.root,s) for s in self.jobs),total=len(self.jobs),
            active=list(active.values()),failures=failures,epochs=100,seeds=[666,667,668],
            methods=self.cfg['methods'],new_ce_or_ds_only_jobs=0,updated_unix=time.time(),runtime_sha256=self.frozen['runtime_sha256']))

    def report_now(self):
        if time.monotonic()-getattr(self,'last_export',0)<300:return
        self.last_export=time.monotonic()
        result=subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_alignment_pilot'],cwd=p.ROOT)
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
            cmd=[sys.executable,'-u','-B','-m',getattr(self,'worker_module','experiments.bidir.run_alignment_pilot'),'--folder',str(out),'--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:cmd.append('--smoke')
            cmd.extend(extra)
            with (out/'worker.log').open('a') as stream:
                child=subprocess.Popen(cmd,cwd=p.ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            p.write_json(out/'dispatch.json',dict(policy=provenance(policy),selected_gpu=selected,pid=child.pid,
                python=sys.executable,cpu_threads=1,dataloader_workers=0,updated_unix=time.time()))
            print(f"repair {spec['stage']} {spec['profile']} {spec['pair']} {spec['dataset']} subject={spec['subject']} seed={spec['seed']} gpu={gpu} smoke={smoke}",flush=True)
            return child,dict(pid=child.pid,start=pid_start(child.pid),gpu=gpu,folder=str(out),job=spec,log=str(out/'worker.log'))

    def preflight(self):
        import copy
        import numpy as np
        marker=self.report/'preflight.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:raise ValueError('Pilot preflight changed')
            return self.gradient_recheck()
        tests=[s for s in self.jobs if s['subject']==0 and s['seed']==666 and s['inner_fold']==0]
        controls=[]
        for s in tests:
            if s['profile']!='projected_dp':continue
            item=copy.deepcopy(s);item.pop('id');item.update(profile='control_dml_ds',method='control_dml_ds');item['id']=p.digest(item);controls.append(item)
        if not self.batch(controls+tests,'preflight_alignment',smoke=True):return False
        oldroot,_=__import__('experiments.bidir.repair_cv_protocol',fromlist=['roots']).roots(__import__('experiments.bidir.repair_cv_protocol',fromlist=['settings']).settings())
        for s in controls:
            matches=[]
            for candidate in (oldroot/'smoke/preflight').glob('*/job.json'):
                old=json.loads(candidate.read_text())
                if all(old[k]==s[k] for k in ('pair','dataset','subject','seed','inner_fold')) and old['profile']=='D0':matches.append(candidate.parent)
            if len(matches)!=1:raise ValueError('Missing numerical baseline parity reference')
            a=self.root/'smoke/preflight'/s['id'];b=matches[0]
            own=json.loads((a/'evaluation.json').read_text());ref=json.loads((b/'evaluation.json').read_text())
            for field in ('final_model_sha256','final_head_sha256'):
                if own[field]!=ref[field]:raise ValueError('Pilot wrapper changed the baseline numerical trajectory')
            with np.load(a/'predictions.npz') as aa,np.load(b/'predictions.npz') as bb:
                for key in aa.files:np.testing.assert_array_equal(aa[key],bb[key])
        resume=next(s for s in tests if s['profile']=='projected_dp' and s['pair']=='cbramod_ifnet')
        out=self.root/'smoke/resume'/resume['id']
        gpu=json.loads((self.root/'smoke/preflight'/resume['id']/'dispatch.json').read_text())['selected_gpu']['gpu']
        if not (out/'evaluation.json').exists():
            if not (out/'training_state.pt').exists():
                if not self.batch([resume],'preflight_resume',smoke=True,tag='resume',extra=('--stop-after','1'),preferred_gpu=gpu):return False
            if not self.batch([resume],'preflight_resume',smoke=True,tag='resume',preferred_gpu=gpu):return False
        own=json.loads((self.root/'smoke/preflight'/resume['id']/'evaluation.json').read_text());restored=json.loads((out/'evaluation.json').read_text())
        if own!=restored:raise ValueError('Projection optimizer/model/RNG resume differs')
        gradients=[s for s in tests if s['profile']=='projected_dp']
        if not self.batch(gradients,'input_gradient_feasibility',smoke=True,tag='input_gradient',extra=('--input-gradient-audit',)):return False
        checks=[json.loads((self.root/'smoke/input_gradient'/s['id']/'evaluation.json').read_text()) for s in gradients]
        p.write_json(self.report/'input_gradient_feasibility.json',dict(results=checks,classification_improvement_established=False))
        p.write_json(marker,dict(status='passed',runtime_sha256=self.frozen['runtime_sha256'],
            real_data_short_runs=len(tests)+len(controls),exact_resume_checks=1,baseline_parity_checks=len(controls),
            checks=['identical original DML-DS numerical path','trainable projectors in optimizer and resume state',
                    'own backbone/projector gradients, detached peers','same outer and three-fold inner UIDs',
                    'actual prediction/logit consistency'],gradient_feasibility_status=[x['status'] for x in checks]))
        return self.gradient_recheck()


def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--gradient-only',action='store_true');args=parser.parse_args()
    cfg=p.settings();root,report=p.roots(cfg);root.mkdir(parents=True,exist_ok=True)
    base.complete=p.complete;base.folder=p.folder;base.fingerprint=p.fingerprint;base.roots=p.roots
    if args.gradient_only:
        frozen=p.prepare(cfg);jobs=json.loads((report/'manifest.json').read_text())['jobs']
        controller=Controller(cfg,dict(jobs=jobs),frozen)
        def diagnostic_status(stage,active,failures,final=None):
            p.write_json(report/'gradient_recheck_controller.json',dict(stage=stage,active=list(active),failures=failures,updated_unix=time.time()))
        controller.status=diagnostic_status;controller.report_now=lambda:None
        with (root/'gradient_recheck.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            controller.gradient_recheck()
        return
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=p.prepare(cfg);jobs=p.make_jobs(cfg,frozen);persist(report/'manifest.json',dict(jobs=jobs,new_ce_or_ds_only_jobs=0))
        controller=Controller(cfg,dict(jobs=jobs),frozen);controller.status('prepared',{},[])
        if args.prepare_only:print(json.dumps(dict(new_training_jobs=len(jobs),reused_dml_ds_folds=54,epochs=100,inner_folds=3)));return
        base.registry(cfg);atexit.register(base.registry,cfg,True)
        if not controller.preflight():return
        if not controller.batch([s for s in jobs if not p.complete(root,s)],'alignment_pilot_validation'):return
        controller.status('complete',{},[]);controller.last_export=0;controller.report_now()


if __name__=='__main__':main()
