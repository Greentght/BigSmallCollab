"""Persistent, resource-coordinated AT addition to five locked DML-DS recipes."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'

import argparse
import atexit
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import queue_param_batch1 as base
from experiments.bidir import param_batch2_protocol as previous
from experiments.bidir.teacher_direction_protocol import check_parameters,reference
from experiments.bidir.tuned_at_protocol import (
    ROOT,PREVIOUS,settings,roots,fingerprint,digest,sha,write_json,folder,complete)
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,MARKER,workers,pid_start


def persist(path,value):
    if path.exists() and json.loads(path.read_text())!=value:
        raise ValueError(f'Immutable AT manifest changed: {path.name}')
    write_json(path,value)


def prepare(cfg):
    root,report=roots(cfg);root.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    prior=json.loads((PREVIOUS/'manifest.json').read_text());prior_root=Path(prior['config']['output_root'])
    final=json.loads((prior_root/'final_manifest.json').read_text())
    old=json.loads((prior_root/'frozen.json').read_text());runtime,files=fingerprint()
    for name,value in files.items():
        if (name.startswith(('models/','collab/','data/','configs/models/','configs/datasets/')) or
                name in ('config.py','experiments/bidir/run_nine_tuning.py')):
            if name in old['code_sha256'] and value!=old['code_sha256'][name]:
                raise ValueError(f'AT baseline numerical dependency changed: {name}')
    references={};baselines={}
    for case in cfg['cases']:
        for subject in range(case['subjects']):
            for seed in cfg['seeds']:
                key=f"{case['pair']}:{case['dataset']}:{subject}:{seed}"
                matches=[s for s in final['jobs'] if (s['pair'],s['dataset'],s['subject'],s['seed'])==
                         (case['pair'],case['dataset'],subject,seed)]
                if len(matches)!=1 or not previous.complete(prior_root,matches[0]):
                    raise ValueError('AT requires the complete matched tuned DML-DS final result')
                path=previous.result_path(prior_root,matches[0]);doc=json.loads(path.read_text())
                check_parameters(doc,dict(pair=case['pair'],dataset=case['dataset'],subject=subject,
                                          seed=seed,phase='final',**case['base']))
                baselines[key]=reference(path);references[key]=old['references'][key]
    frozen=dict(config=cfg,runtime_sha256=runtime,code_sha256=files,weights=old['weights'],
        references=references,baseline_results=baselines,historical_report_sha256=old['historical_report_sha256'])
    persist(root/'frozen.json',frozen);jobs=[]
    # Rotate cases so all five conditions become visible before later subjects.
    for subject in range(12):
        for seed in cfg['seeds']:
            for case in cfg['cases']:
                if subject>=case['subjects']:continue
                key=f"{case['pair']}:{case['dataset']}:{subject}:{seed}"
                spec=dict(experiment=cfg['experiment_id'],frozen_hash=digest(frozen),pair=case['pair'],
                    dataset=case['dataset'],subject=subject,seed=seed,epochs=100,phase='final',stage='AT',
                    profile='AT',at_weight=cfg['at_weight'],baseline=baselines[key],**case['base'])
                spec['id']=digest(spec);jobs.append(spec)
    if len(jobs)!=141 or len({s['id'] for s in jobs})!=141:raise ValueError('AT job count differs')
    manifest=dict(config=cfg,jobs=jobs,new_units=141,reused_AT_units=0,comparison='matched_tuned_dml_ds')
    persist(report/'manifest.json',manifest)
    for spec in jobs:
        out=folder(root,spec);out.mkdir(parents=True,exist_ok=True);persist(out/'job.json',spec)
    return manifest,frozen


class Controller(base.Controller):
    def status(self,stage,active,failures,final=None):
        write_json(self.report/'controller.json',dict(stage=stage,controller_pid=os.getpid(),
            controller_start=pid_start(os.getpid()),completed=sum(complete(self.root,s) for s in self.jobs),
            total=len(self.jobs),active=list(active.values()),failures=failures,epochs=100,seeds=self.cfg['seeds'],
            runtime_sha256=self.frozen['runtime_sha256'],updated_unix=time.time()))

    def report_now(self):
        subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_tuned_at'],cwd=ROOT,check=True)

    def spawn(self,spec,out,smoke,extra,preferred_gpu):
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            if len(active)>=self.cfg['shared_workers_limit']:return None
            info=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=15)
            choices=[]
            for line in info.splitlines():
                index,uuid,free=[x.strip() for x in line.split(',')];index=int(index)
                pids={int(x.split(',')[1].strip()) for x in apps.splitlines() if x.split(',')[0].strip()==uuid}
                count=len(pids)+sum(w['gpu']==index and pid not in pids for pid,w in active.items())
                if count<self.cfg['gpu_process_limit'] and int(free)>=self.cfg['min_free_gpu_mb'] and (preferred_gpu is None or preferred_gpu==index):
                    choices.append((count,index))
            if not choices:return None
            gpu=min(choices)[1];out.mkdir(parents=True,exist_ok=True);persist(out/'job.json',spec)
            command=[sys.executable,'-u','-B','-m','experiments.bidir.run_tuned_at','--folder',str(out),
                     '--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:command.append('--smoke')
            command.extend(extra)
            with (out/'worker.log').open('a') as stream:
                process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            print(f"started AT {spec['pair']} {spec['dataset']} subject={spec['subject']} seed={spec['seed']} gpu={gpu} smoke={smoke}",flush=True)
            return process,dict(pid=process.pid,start=pid_start(process.pid),gpu=gpu,folder=str(out),job=spec,log=str(out/'worker.log'))

    def preflight(self):
        path=self.report/'preflight.json'
        if path.exists():
            if json.loads(path.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:raise ValueError('AT preflight changed')
            return True
        cases=[next(s for s in self.jobs if s['pair']==c['pair'] and s['dataset']==c['dataset'] and s['subject']==0 and s['seed']==666)
               for c in self.cfg['cases']]
        pending=[s for s in cases if not (self.root/'smoke/positive'/s['id']/'evaluation.json').exists()]
        if not self.batch(pending,'preflight',smoke=True,tag='positive'):return False
        for spec in cases:
            doc=json.loads((self.root/'smoke/positive'/spec['id']/'training.json').read_text())
            if not all(h['AT_shapes'] and all(v>0 for v in h['mean_AT_losses']) for h in doc['history']):
                raise ValueError('AT smoke must exercise both directions with positive losses')
        parity=[cases[i] for i in (0,1,2)]
        pending=[s for s in parity if not (self.root/'smoke/zero'/s['id']/'baseline_parity.json').exists()]
        if not self.batch(pending,'preflight',smoke=True,tag='zero',extra=('--baseline-parity',)):return False
        for spec in parity:
            check=json.loads((self.root/'smoke/zero'/spec['id']/'baseline_parity.json').read_text())
            if check['status']!='passed':raise ValueError('AT zero-weight parity failed')
        test=cases[-1];original=self.root/'smoke/positive'/test['id'];resume=self.root/'smoke/resume'/test['id']
        gpu=json.loads((original/'progress.json').read_text())['gpu']
        if not (resume/'evaluation.json').exists():
            if not (resume/'training_state.pt').exists():
                if not self.batch([test],'preflight',smoke=True,tag='resume',extra=('--stop-after','1'),preferred_gpu=gpu):return False
            if not self.batch([test],'preflight',smoke=True,tag='resume',preferred_gpu=gpu):return False
        if json.loads((resume/'evaluation.json').read_text())!=json.loads((original/'evaluation.json').read_text()):
            raise ValueError('AT interrupted resume differs from continuous training')
        write_json(path,dict(status='passed',runtime_sha256=self.frozen['runtime_sha256'],
            checks=['all five native input paths','matched initialization and optimizer identities',
                    'finite own gradients and detached peer targets in both AT directions',
                    'AT=0 identical final weights and predictions to original DML-DS on all three teachers',
                    'exact interrupted resume','validation-only two-epoch smoke']))
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();cfg=settings();root,report=roots(cfg);root.mkdir(parents=True,exist_ok=True)
    # Reuse only the scheduler loop, with this experiment's own completion and fingerprint.
    base.complete=complete;base.folder=folder;base.fingerprint=fingerprint
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest,frozen=prepare(cfg);controller=Controller(cfg,manifest,frozen);controller.report_now()
        if args.prepare_only:
            print(json.dumps(dict(new_AT_units=141,epochs=100,seeds=cfg['seeds'])));return
        base.registry(cfg);atexit.register(base.registry,cfg,True)
        if not controller.preflight():return
        if not controller.batch([s for s in controller.jobs if not complete(root,s)],'AT'):return
        controller.status('complete',{},[]);controller.report_now()


if __name__=='__main__':main()
