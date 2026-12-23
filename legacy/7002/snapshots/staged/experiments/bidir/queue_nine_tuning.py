"""Finite nine-setting search, locked validation selection and matched final controls."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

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
from experiments.bidir.nine_tuning_protocol import (
    ROOT, choose, complete, digest, fingerprint, folder, job, roots, settings, sha, write_json)
from experiments.storage import RESULTS_ROOT

MARKER = 'experiments.bidir.tune_fewshot_worker'
RESOURCE_LOCK = RESULTS_ROOT/'bidir/tuning_resource_dispatch.lock'
REGISTRY = RESULTS_ROOT/'bidir/tuning_resource_controllers.json'


def pid_start(pid):
    try: return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError): return None


def workers():
    found = {}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try: args=path.read_bytes().decode().split('\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError, UnicodeDecodeError): continue
        if '--folder' not in args or '--gpu' not in args: continue
        target=args[args.index('--folder')+1]
        if not target.startswith(str(RESULTS_ROOT/'bidir')+'/'): continue
        pid=int(path.parent.name)
        found[pid]={'folder':target,'gpu':int(args[args.index('--gpu')+1]),'start':pid_start(pid)}
    return found


def register(remove=False):
    RESOURCE_LOCK.parent.mkdir(parents=True,exist_ok=True)
    with RESOURCE_LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        records={p:r for p,r in records.items() if pid_start(int(p))==r['start']}
        if remove: records.pop(str(os.getpid()),None)
        else:
            cfg=settings()
            records[str(os.getpid())]={'root':cfg['output_root'],'start':pid_start(os.getpid())}
        write_json(REGISTRY,records)


def prepare(cfg):
    artifact,report=roots(cfg)
    artifact.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    lookup={}
    with source.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['role']=='small': lookup[row['pair'],row['dataset'],int(row['subject']),int(row['seed'])]=row
    references={}
    for case in cfg['cases']:
        for subject in range(case['subjects']):
            for seed in cfg['seeds']:
                row=lookup[case['pair'],case['dataset'],subject,seed]
                path=Path(row['DMLDS_source'])
                if sha(path)!=row['DMLDS_source_sha256']: raise ValueError('Historical reference changed')
                ident=json.loads(path.read_text())['identity']
                references[f"{case['pair']}:{case['dataset']}:{subject}:{seed}"]={
                    k:ident[k] for k in ('source_manifest_sha256','train_uid_sha256','test_uid_sha256')}
    runtime,files=fingerprint()
    frozen_path=artifact/'frozen.json'
    if frozen_path.exists():
        frozen=json.loads(frozen_path.read_text())
        if frozen['runtime_sha256']!=runtime or frozen['config']!=cfg or frozen['references']!=references:
            raise ValueError('Frozen nine-setting experiment changed')
    else:
        weights={}
        for big in ('cbramod','mirepnet','neurogpt'):
            path=Path(config.weight_path(big));stat=path.stat()
            weights[big]={'path':str(path),'sha256':sha(path),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        frozen={'config':cfg,'runtime_sha256':runtime,'code_sha256':files,'weights':weights,'references':references}
        write_json(frozen_path,frozen)
    jobs=[job(cfg,digest(frozen),case,s,z,p) for s in range(12) for z in cfg['seeds']
          for p in cfg['profiles'] for case in cfg['cases'] if s<case['subjects']]
    if len(jobs)!=1992: raise ValueError('Unexpected bounded search size')
    manifest={'config':cfg,'jobs':jobs,'search_units':len(jobs),'final_units_upper_bound':747,
              'no_automatic_additional_grid':True,'test_selection':False}
    path=report/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('Search manifest changed')
    write_json(path,manifest)
    for spec in jobs:
        out=folder(artifact,spec);out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',spec)
    return manifest,frozen


def select(cfg,root,jobs):
    selected={};validation={}
    for case in cfg['cases']:
        scores={}
        for profile,value in cfg['profiles'].items():
            if not value['selectable']:continue
            group=[s for s in jobs if s['pair']==case['pair'] and s['dataset']==case['dataset'] and s['profile']==profile]
            if len(group)!=case['subjects']*3 or any(not complete(root,s) for s in group):
                raise ValueError('Selection requires complete subjects and seeds')
            rows=[json.loads((folder(root,s)/'evaluation.json').read_text()) for s in group]
            if any(r['evaluation_scope']!='validation' for r in rows): raise ValueError('Outer test used for tuning')
            student=case['pair'].split('_')[1]
            scores[profile]=sum(r['models'][student]['balanced_accuracy'] for r in rows)/len(rows)
        key=case['pair']+':'+case['dataset']
        selected[key]=choose(cfg,scores);validation[key]=scores
    selection={'metric':'small_model_validation_balanced_accuracy','selected':selected,'validation':validation,
               'test_data_used':False,'tie_break':'configuration_order_BASE_first'}
    key=digest(selection)
    final=[]
    for case in cfg['cases']:
        winner=selected[case['pair']+':'+case['dataset']]
        for profile in dict.fromkeys(('CE','BASE',winner)):
            for subject in range(case['subjects']):
                for seed in cfg['seeds']:
                    final.append(job(cfg,digest(json.loads((root/'frozen.json').read_text())),case,subject,seed,profile,'final',key))
    return {'selection':selection,'selection_hash':key,'jobs':final}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();cfg=settings();root,report=roots(cfg);root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest,frozen=prepare(cfg);jobs=manifest['jobs']
        subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_nine_tuning'],cwd=ROOT,check=True)
        if args.prepare_only:
            print(json.dumps({'search':len(jobs),'final_upper_bound':747}));return
        register();atexit.register(register,True)
        def status(stage,active,failures,final=None):
            search_done=sum(complete(root,s) for s in jobs)
            write_json(report/'controller.json',{'stage':stage,'controller_pid':os.getpid(),
                'controller_start':pid_start(os.getpid()),'search_completed':search_done,'search_total':len(jobs),
                'final_completed':sum(complete(root,s) for s in final or []),'final_total':len(final) if final is not None else None,
                'active':list(active.values()),'failures':failures,'epochs':100,'updated_unix':time.time(),
                'runtime_sha256':frozen['runtime_sha256'],'workers_limit':cfg['workers']})

        def batch(specs,stage,smoke=False,tag='preflight',extra=(),final=None,preferred_gpu=None):
            pending=list(specs);active={};processes={};attempts=Counter();failures=[];last_report=0;last_code=0
            # Adopt surviving jobs after a controller restart rather than launching duplicates.
            for pid,item in workers().items():
                path=Path(item['folder'])
                if str(path).startswith(str(root)+'/') and (path/'job.json').exists():
                    spec=json.loads((path/'job.json').read_text())
                    if spec in pending:
                        pending.remove(spec);active[spec['id']]={**item,'pid':pid,'job':spec,'log':str(path/'worker.log')}
            while pending or active:
                for key,item in list(active.items()):
                    process=processes.get(key)
                    code=process.poll() if process else (None if pid_start(item['pid'])==item['start'] else 0)
                    if code is None:continue
                    spec=item['job'];out=Path(item['folder'])
                    if smoke and '--stop-after' in extra:
                        requested=int(extra[extra.index('--stop-after')+1])
                        ok=((out/'training_state.pt').exists() and (out/'progress.json').exists() and
                            json.loads((out/'progress.json').read_text())['epoch']==requested)
                    else:
                        ok=(out/'evaluation.json').exists() if smoke else complete(root,spec)
                    if code!=0 or not ok:
                        if attempts[key]<2:pending.append(spec)
                        else:failures.append({**item,'exit_code':code})
                    active.pop(key);processes.pop(key,None)
                if failures and not active:
                    status('error',active,failures,final);raise RuntimeError(f'Worker failures: {failures}')
                if time.monotonic()-last_code>45:
                    if fingerprint()[0]!=frozen['runtime_sha256']:raise ValueError('Frozen code changed')
                    last_code=time.monotonic()
                stopping=(root/'stop').exists()
                if stopping and not active:
                    status('stopped',active,failures,final);return False
                if not stopping and not failures and pending and len(active)<cfg['workers']:
                    with RESOURCE_LOCK.open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        all_workers=workers()
                        if len(all_workers)<cfg['shared_workers_limit']:
                            gpu_text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
                            app_text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=15)
                            choices=[]
                            for line in gpu_text.splitlines():
                                idx,uuid,free=[x.strip() for x in line.split(',')];idx=int(idx)
                                pids={int(p.split(',')[1].strip()) for p in app_text.splitlines() if p.split(',')[0].strip()==uuid}
                                count=len(pids)+sum(w['gpu']==idx and pid not in pids for pid,w in all_workers.items())
                                if count<cfg['gpu_process_limit'] and int(free)>=cfg['min_free_gpu_mb'] and (preferred_gpu is None or idx==preferred_gpu):
                                    choices.append((count,-int(free),idx))
                            if choices:
                                gpu=min(choices)[2];spec=pending.pop(0)
                                out=root/'smoke'/tag/spec['id'] if smoke else folder(root,spec)
                                out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',spec)
                                command=[sys.executable,'-u','-B','-m','experiments.bidir.run_nine_tuning',
                                    '--folder',str(out),'--gpu',str(gpu),'--resource-marker',MARKER]
                                if smoke:command.append('--smoke')
                                command.extend(extra)
                                with (out/'worker.log').open('a') as log:
                                    process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                                key=spec['id'];attempts[key]+=1;processes[key]=process
                                active[key]={'pid':process.pid,'start':pid_start(process.pid),'gpu':gpu,
                                    'folder':str(out),'job':spec,'log':str(out/'worker.log')}
                if time.monotonic()-last_report>30:
                    status(stage,active,failures,final)
                    subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_nine_tuning'],cwd=ROOT,check=True)
                    last_report=time.monotonic()
                time.sleep(3)
            status(stage,{},[],final)
            return True

        preflight=report/'preflight.json'
        if not preflight.exists():
            cases=[next(s for s in jobs if s['pair']==c['pair'] and s['dataset']==c['dataset'] and
                        s['subject']==0 and s['seed']==666 and s['profile']=='BASE') for c in cfg['cases']]
            if not batch(cases,'preflight',smoke=True):return
            test=next(s for s in jobs if s['pair']=='neurogpt_ifnet' and s['dataset']=='AlexMI' and
                      s['subject']==0 and s['seed']==666 and s['profile']=='CE')
            if not batch([test],'preflight',smoke=True,tag='ce'):return
            gpu=json.loads((root/'smoke/ce'/test['id']/'progress.json').read_text())['gpu']
            if not batch([test],'preflight',smoke=True,tag='ce_direct',extra=('--reference-ce',),preferred_gpu=gpu):return
            a,b=[json.loads((root/'smoke'/tag/test['id']/'evaluation.json').read_text()) for tag in ('ce','ce_direct')]
            if a['final_model_sha256']!=b['final_model_sha256']:raise RuntimeError('Zero-weight auxiliaries changed CE trajectory')
            # Interrupt after epoch 1; this incomplete smoke deliberately has no evaluation.json.
            resume=root/'smoke/resume'/test['id'];resume.mkdir(parents=True,exist_ok=True);write_json(resume/'job.json',test)
            if not batch([test],'preflight',smoke=True,tag='resume',extra=('--stop-after','1'),preferred_gpu=gpu):return
            if not batch([test],'preflight',smoke=True,tag='resume',preferred_gpu=gpu):return
            resumed=json.loads((resume/'evaluation.json').read_text())
            if resumed!=a:raise RuntimeError('Interrupted resume differs from uninterrupted training')
            write_json(preflight,{'status':'passed','runtime_sha256':frozen['runtime_sha256'],'real_cases':9,
                'checks':['nine native shape paths','detached peer KL','both IFNet branches',
                          'zero auxiliaries equal direct CE','exact interrupted resume','validation-only smoke']})
        elif json.loads(preflight.read_text())['runtime_sha256']!=frozen['runtime_sha256']:
            raise ValueError('Preflight belongs to another implementation')
        if not batch([s for s in jobs if not complete(root,s)],'search'):return
        final_manifest=select(cfg,root,jobs)
        target=root/'final_manifest.json'
        if target.exists() and json.loads(target.read_text())!=final_manifest:raise ValueError('Locked validation selection changed')
        write_json(target,final_manifest);write_json(report/'selection.json',final_manifest['selection'])
        for spec in final_manifest['jobs']:
            out=folder(root,spec);out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',spec)
        if not batch([s for s in final_manifest['jobs'] if not complete(root,s)],'final',final=final_manifest['jobs']):return
        subprocess.run([sys.executable,'-B','-m','experiments.bidir.report_nine_tuning'],cwd=ROOT,check=True)
        status('completed',{},[],final_manifest['jobs'])


if __name__=='__main__':
    try:main()
    except Exception as exc:
        cfg=settings();_,report=roots(cfg);p=report/'controller.json'
        previous=json.loads(p.read_text()) if p.exists() else {}
        write_json(p,{**previous,'stage':'error','error':f'{type(exc).__name__}: {exc}','updated_unix':time.time()})
        raise
