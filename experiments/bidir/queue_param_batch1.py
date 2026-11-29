"""Finite full-DML-DS parameter batch; no CE-only, DS-only or DML-only jobs."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'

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

import config
from experiments.bidir.param_batch1_protocol import (
    ROOT,complete,digest,fingerprint,folder,job,roots,select,settings,sha,write_json)
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK,REGISTRY,MARKER,pid_start,workers


def prepare(cfg):
    root,report=roots(cfg);root.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    with source.open(encoding='utf-8-sig',newline='') as stream:
        lookup={(r['pair'],r['dataset'],int(r['subject']),int(r['seed'])):r for r in csv.DictReader(stream) if r['role']=='small'}
    references={}
    for c in cfg['cases']:
        for s in range(c['subjects']):
            for z in cfg['seeds']:
                r=lookup[c['pair'],c['dataset'],s,z];p=Path(r['DMLDS_source'])
                if sha(p)!=r['DMLDS_source_sha256']:raise ValueError('Historical DML-DS reference changed')
                ident=json.loads(p.read_text())['identity']
                references[f"{c['pair']}:{c['dataset']}:{s}:{z}"]={k:ident[k] for k in
                    ('source_manifest_sha256','train_uid_sha256','test_uid_sha256')}
    runtime,files=fingerprint();frozen_path=root/'frozen.json'
    if frozen_path.exists():
        frozen=json.loads(frozen_path.read_text())
        if frozen['runtime_sha256']!=runtime or frozen['config']!=cfg or frozen['references']!=references:
            raise ValueError('Frozen parameter batch changed')
    else:
        weights={}
        for name in ('cbramod','mirepnet','neurogpt'):
            p=Path(config.weight_path(name));stat=p.stat()
            weights[name]={'path':str(p),'sha256':sha(p),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        frozen={'config':cfg,'runtime_sha256':runtime,'code_sha256':files,'weights':weights,'references':references,
                'historical_report_sha256':sha(source)}
        write_json(frozen_path,frozen)
    names=list(cfg['profiles']);jobs=[]
    # Expose different cases AND parameter combinations immediately, then cover all cells.
    for subject in range(12):
        for seed in cfg['seeds']:
            for offset in range(len(names)):
                for index,case in enumerate(cfg['cases']):
                    if subject<case['subjects']:
                        jobs.append(job(cfg,digest(frozen),case,subject,seed,names[(index+offset)%len(names)]))
    assert len(jobs)==1992 and len({s['id'] for s in jobs})==1992
    manifest={'config':cfg,'jobs':jobs,'search_units':1992,'final_units':249,
        'all_jobs_full_dml_ds':True,'new_ce_or_ablation_jobs':0,'no_automatic_additional_search':True}
    path=report/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Manifest changed')
    write_json(path,manifest)
    for spec in jobs:
        out=folder(root,spec);out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',spec)
    return manifest,frozen


def registry(cfg,remove=False):
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    with RESOURCE_LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        data={p:r for p,r in data.items() if pid_start(int(p))==r['start']}
        if remove:data.pop(str(os.getpid()),None)
        else:data[str(os.getpid())]={'root':cfg['output_root'],'start':pid_start(os.getpid())}
        write_json(REGISTRY,data)


class Controller:
    def __init__(self,cfg,manifest,frozen):
        self.cfg=cfg;self.root,self.report=roots(cfg);self.jobs=manifest['jobs'];self.frozen=frozen

    def status(self,stage,active,failures,final=None):
        write_json(self.report/'controller.json',{'stage':stage,'controller_pid':os.getpid(),
            'controller_start':pid_start(os.getpid()),'search_total':len(self.jobs),
            'search_completed':sum(complete(self.root,s) for s in self.jobs),
            'final_total':len(final) if final is not None else None,
            'final_completed':sum(complete(self.root,s) for s in final or []),
            'active':list(active.values()),'failures':failures,'epochs':100,
            'all_jobs_full_dml_ds':True,'new_ce_or_ablation_jobs':0,
            'runtime_sha256':self.frozen['runtime_sha256'],'updated_unix':time.time()})

    def report_now(self):
        subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_param_batch1'],cwd=ROOT,check=True)

    def spawn(self,spec,out,smoke,extra,preferred_gpu):
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);active=workers()
            if len(active)>=self.cfg['shared_workers_limit']:return None
            gpu_text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
            app_text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=15)
            choices=[]
            for line in gpu_text.splitlines():
                idx,uuid,free=[x.strip() for x in line.split(',')];idx=int(idx)
                pids={int(p.split(',')[1].strip()) for p in app_text.splitlines() if p.split(',')[0].strip()==uuid}
                count=len(pids)+sum(w['gpu']==idx and pid not in pids for pid,w in active.items())
                if count<self.cfg['gpu_process_limit'] and int(free)>=self.cfg['min_free_gpu_mb'] and (preferred_gpu is None or idx==preferred_gpu):
                    choices.append((count,-int(free),idx))
            if not choices:return None
            gpu=min(choices)[2];out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',spec)
            command=[sys.executable,'-u','-B','-m','experiments.bidir.run_param_batch1','--folder',str(out),
                '--gpu',str(gpu),'--resource-marker',MARKER]
            if smoke:command.append('--smoke')
            command.extend(extra)
            with (out/'worker.log').open('a') as log:
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            return process,{'pid':process.pid,'start':pid_start(process.pid),'gpu':gpu,'folder':str(out),
                            'job':spec,'log':str(out/'worker.log')}

    def batch(self,specs,stage,smoke=False,tag='preflight',extra=(),preferred_gpu=None,final=None):
        pending=list(specs);active={};processes={};attempts=Counter();failures=[];last_report=0;last_code=0
        def output(spec):return self.root/'smoke'/tag/spec['id'] if smoke else folder(self.root,spec)
        for pid,item in workers().items():
            path=Path(item['folder'])
            if not str(path).startswith(str(self.root)+'/') or not (path/'job.json').exists():continue
            spec=json.loads((path/'job.json').read_text())
            if spec in pending and path==output(spec):
                pending.remove(spec);active[spec['id']]={**item,'pid':pid,'job':spec,'log':str(path/'worker.log')}
        while pending or active:
            for key,item in list(active.items()):
                p=processes.get(key);code=p.poll() if p else (None if pid_start(item['pid'])==item['start'] else 0)
                if code is None:continue
                spec=item['job'];out=Path(item['folder'])
                if smoke and '--stop-after' in extra:
                    requested=int(extra[extra.index('--stop-after')+1])
                    ok=((out/'training_state.pt').exists() and (out/'progress.json').exists() and
                        json.loads((out/'progress.json').read_text())['epoch']==requested)
                else:ok=(out/'evaluation.json').exists() if smoke else complete(self.root,spec)
                if code!=0 or not ok:
                    if attempts[key]<2:pending.append(spec)
                    else:failures.append({**item,'exit_code':code})
                active.pop(key);processes.pop(key,None)
            if failures and not active:
                self.status('error',active,failures,final);raise RuntimeError(f'Parameter worker failures: {failures}')
            if time.monotonic()-last_code>45:
                if fingerprint()[0]!=self.frozen['runtime_sha256']:raise ValueError('Frozen numerical code changed')
                last_code=time.monotonic()
            stopping=(self.root/'stop').exists()
            if stopping and not active:
                self.status('stopped',active,failures,final);return False
            if not stopping and not failures and pending and len(active)<self.cfg['workers']:
                started=self.spawn(pending[0],output(pending[0]),smoke,extra,preferred_gpu)
                if started:
                    process,item=started;spec=pending.pop(0);key=spec['id']
                    attempts[key]+=1;processes[key]=process;active[key]=item
            if time.monotonic()-last_report>30:
                self.status(stage,active,failures,final);self.report_now();last_report=time.monotonic()
            time.sleep(3)
        self.status(stage,{},[],final)
        return True

    def preflight(self):
        path=self.report/'preflight.json'
        if path.exists():
            if json.loads(path.read_text())['runtime_sha256']!=self.frozen['runtime_sha256']:raise ValueError('Preflight identity changed')
            return True
        cases=[next(s for s in self.jobs if s['pair']==c['pair'] and s['dataset']==c['dataset'] and
                    s['subject']==0 and s['seed']==666 and s['profile']=='P2') for c in self.cfg['cases']]
        edge=lambda ds,p:next(s for s in self.jobs if s['pair']=='neurogpt_ifnet' and s['dataset']==ds and
                                s['subject']==0 and s['seed']==666 and s['profile']==p)
        cases.extend((edge('AlexMI','P3'),edge('BNCI2014004','P4')))
        if not self.batch(cases,'preflight',smoke=True):return False
        test=edge('AlexMI','P3');original=self.root/'smoke/preflight'/test['id']
        gpu=json.loads((original/'progress.json').read_text())['gpu'];resume=self.root/'smoke/resume'/test['id']
        if not (resume/'evaluation.json').exists():
            if not (resume/'training_state.pt').exists():
                if not self.batch([test],'preflight',smoke=True,tag='resume',extra=('--stop-after','1'),preferred_gpu=gpu):return False
            if not self.batch([test],'preflight',smoke=True,tag='resume',preferred_gpu=gpu):return False
        if json.loads((resume/'evaluation.json').read_text())!=json.loads((original/'evaluation.json').read_text()):
            raise RuntimeError('Asymmetric parameter training resume differs from uninterrupted run')
        # Verify the profile overrides really reached the optimizer and objectives.
        for spec in cases:
            r=json.loads((self.root/'smoke/preflight'/spec['id']/'evaluation.json').read_text());i=r['identity']
            small=spec['pair'].split('_')[1]
            expected=self.cfg['student_training'][small]['weight_decay']*spec['student_wd_scale']
            if (i['small_training']['lr']!=spec['student_lr'] or i['small_training']['weight_decay']!=expected or
                    i['directional_loss_parameters']['big_from_small_KL']!=spec['weight_big'] or
                    i['directional_loss_parameters']['small_from_big_KL']!=spec['weight']):
                raise RuntimeError('Parameter override was not applied')
        write_json(path,{'status':'passed','runtime_sha256':self.frozen['runtime_sha256'],'real_cases':len(cases),
            'checks':['nine native paths','T=1/2/4','batch=8/16/32 including tail batch 1',
                      'separate big/small DS and KL','actual optimizer overrides','detached peer targets',
                      'both IFNet branches','exact interrupted resume','validation-only smoke']})
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();cfg=settings();root,report=roots(cfg);root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest,frozen=prepare(cfg);controller=Controller(cfg,manifest,frozen);controller.report_now()
        if args.prepare_only:
            print(json.dumps({'search_units':1992,'selected_final_units':249,'new_ce_or_ablation_jobs':0}));return
        registry(cfg);atexit.register(registry,cfg,True)
        if not controller.preflight():return
        if not controller.batch([s for s in controller.jobs if not complete(root,s)],'search'):return
        final=select(cfg,root,controller.jobs,digest(frozen));path=root/'final_manifest.json'
        if path.exists() and json.loads(path.read_text())!=final:raise ValueError('Locked selection changed')
        write_json(path,final);write_json(report/'selection.json',final['selection'])
        for spec in final['jobs']:
            out=folder(root,spec);out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',spec)
        if not controller.batch([s for s in final['jobs'] if not complete(root,s)],'final',final=final['jobs']):return
        controller.report_now();controller.status('completed',{},[],final['jobs'])


if __name__=='__main__':
    try:main()
    except Exception as exc:
        cfg=settings();_,report=roots(cfg);path=report/'controller.json'
        old=json.loads(path.read_text()) if path.exists() else {}
        write_json(path,{**old,'stage':'error','error':f'{type(exc).__name__}: {exc}','updated_unix':time.time()})
        raise
