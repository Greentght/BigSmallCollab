"""Complete only missing AT cohorts using the single published final parameter YAML."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import atexit
import fcntl
import json
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
import resource
import subprocess
import sys
import time

from experiments.bidir import final_dml_config as final,queue_param_batch1 as base
from experiments.bidir.gpu_dispatch import settings as policy_settings,snapshot,eligible_gpus,provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,workers,pid_start
from experiments.bidir.nine_tuning_protocol import ROOT,write_json


def done(root,job):return final.completion(job)
def folder(root,job):return Path(job['output'])


class Controller(base.Controller):
    def status(self,stage,active,failures,final=None):
        write_json(self.report/'controller.json',dict(stage=stage,controller_pid=os.getpid(),controller_start=pid_start(os.getpid()),
            completed=sum(done(self.root,s) for s in self.jobs),total=len(self.jobs),active=list(active.values()),
            failures=failures,epochs=100,seeds=[666,667,668],updated_unix=time.time(),runtime_sha256=self.frozen['runtime_sha256']))

    def report_now(self):
        result=subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_dml_at_inventory'],cwd=ROOT)
        if result.returncode:
            write_json(self.report/'report_error.json',dict(exit_code=result.returncode,updated_unix=time.time(),
                action='retry export at the next reporting interval; numerical workers continue'))
            print('Report export failed; continuing numerical training and retrying the report.',flush=True)
        else:(self.report/'report_error.json').unlink(missing_ok=True)

    def spawn(self,job,out,smoke,extra,preferred_gpu):
        policy=policy_settings()
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            if len(active)>=policy['shared_workers_limit']:return None
            choices=eligible_gpus(snapshot(),active,policy,preferred_gpu)
            if not choices:return None
            selected=choices[0];gpu=selected['gpu'];out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',job)
            cmd=[sys.executable,'-u','-B','-m','experiments.bidir.final_dml_reproduce','--folder',str(out),
                 '--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:cmd.append('--smoke')
            with (out/'worker.log').open('a') as stream:
                p=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            packages={}
            for name in ('torch','numpy','scipy','mne','scikit-learn'):
                try:packages[name]=version(name)
                except PackageNotFoundError:packages[name]=None
            write_json(out/'execution_environment.json',dict(python_executable=sys.executable,python_version=sys.version,
                packages=packages,cpu_threads_per_worker=1,num_workers=0))
            write_json(out/'dispatch.json',dict(policy=provenance(policy),selected_gpu=selected,pid=p.pid,updated_unix=time.time()))
            print(f"final_yaml {job['spec']['method']} {job['pair']} {job['dataset']} subject={job['subject']} "
                  f"seed={job['seed']} gpu={gpu} smoke={smoke}",flush=True)
            return p,dict(pid=p.pid,start=pid_start(p.pid),gpu=gpu,folder=str(out),job=job,log=str(out/'worker.log'))

    def preflight(self,manifest):
        marker=self.report/'preflight.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:raise ValueError('Final YAML preflight changed')
            return True
        cases={}
        for job in manifest['jobs']:
            if job['subject']==0 and job['seed']==666:
                kind=job['parameters']['training_implementation']
                if kind=='attention_all' and job['pair'].startswith('mirepnet_'):kind+=':mirepnet'
                cases.setdefault(kind,job)
                if job in self.jobs:cases.setdefault('missing:'+job['pair']+':'+job['dataset'],job)
        pending={j['id']:j for j in cases.values() if not (final.OUTPUT/'smoke/preflight'/j['id']/'evaluation.json').exists()}
        if not self.batch(list(pending.values()),'preflight',smoke=True,tag='preflight'):return False
        write_json(marker,dict(status='passed',runtime_sha256=self.frozen['runtime_sha256'],implementations=list(cases),
            checks=['all runtime implementations execute directly from final YAML','calibration-only smoke','actual epoch and batch identity']))
        return True


def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--all',action='store_true',help='Explicitly retrain both methods for the complete final YAML matrix')
    args=parser.parse_args()
    root=final.OUTPUT;root.mkdir(parents=True,exist_ok=True)
    cfg=dict(output_root=str(root),report_root=str(final.REPORT.relative_to(ROOT)),workers=4,shared_workers_limit=10,
             gpu_process_limit=3,min_free_gpu_mb=8192)
    base.complete=done;base.folder=folder;base.fingerprint=final.fingerprint
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=final.prepare();jobs=manifest['jobs'] if args.all else [j for j in manifest['jobs'] if j['spec']['method']=='dml_ds_at' and not j['context']['reference_evaluation']]
        if not jobs:print('All final YAML methods already have matching retained results.');return
        controller=Controller(cfg,dict(jobs=jobs),dict(runtime_sha256=manifest['runtime_sha256']))
        controller.status('prepared',{},[])
        if args.prepare_only:print(json.dumps(dict(new_AT_units=len(jobs),config=str(final.CONFIG))));return
        base.registry(cfg);atexit.register(base.registry,cfg,True)
        if not controller.preflight(manifest):return
        if not controller.batch([s for s in jobs if not done(root,s)],'final_yaml_AT'):return
        controller.status('complete',{},[]);controller.report_now()


if __name__=='__main__':main()
