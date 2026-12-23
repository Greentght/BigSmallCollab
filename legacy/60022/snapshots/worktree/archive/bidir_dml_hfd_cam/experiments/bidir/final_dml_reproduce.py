"""Train final YAML recipes through the original numerical kernels; no copied results."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'

import argparse
import copy
from contextlib import contextmanager
import fcntl
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from experiments.bidir import final_dml_config as final
from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json
from experiments.storage import require_external_output


@contextmanager
def single_interop_request(torch_api):
    """The archived MI entry requests a pool already configured by current imports."""
    original=torch_api.set_num_interop_threads
    def configure(count):
        if count!=1:raise ValueError('Final experiments require one inter-op CPU thread')
        if torch_api.get_num_interop_threads()!=1:original(1)
    torch_api.set_num_interop_threads=configure
    try:yield
    finally:torch_api.set_num_interop_threads=original


def frozen_for(job,weights):
    s=job['spec'];key=f"{s['pair']}:{s['dataset']}:{s['subject']}:{s['seed']}"
    return dict(weights=weights,runtime_sha256=s['runtime_sha256'],references={key:job['context']['source_identity']})


def numerical_config(job):
    p=job['parameters'];cfg=copy.deepcopy(job['runtime_config']);spec=copy.deepcopy(job['spec'])
    big,small=spec['pair'].split('_');kind=p['training_implementation']
    if kind in ('native','native_at','repair_native','repair_legacy'):return cfg,spec
    if p['alpha_teacher']!=p['alpha_student'] or p['lambda_teacher_from_student']!=p['lambda_student_from_teacher']:
        raise ValueError('This archived numerical kernel supports symmetric coefficients only')
    if kind in ('pair','attention_all'):
        cfg['teacher_training'][big]['epochs']=p['epochs']
    if kind=='mirepnet' or kind=='attention_all' and big=='mirepnet':
        cfg['teacher_training']=dict(optimizer=p['teacher']['optimizer_type'],lr=p['teacher']['lr'],weight_decay=p['teacher']['weight_decay'])
        cfg['batch_size']=p['batch_size']
    if kind.startswith('dcm_'):
        if any(p[role]['optimizer_type']!='adamw' for role in ('teacher','student')):
            raise ValueError('The recorded DCM kernel requires AdamW')
        cfg['pairs']={spec['pair']:dict(epochs=p['epochs'],batch_size=p['batch_size'],big_lr=p['teacher']['lr'],
            big_weight_decay=p['teacher']['weight_decay'],small_lr=p['student']['lr'],small_weight_decay=p['student']['weight_decay'])}
        cfg['dataset']=p['dataset']
    return cfg,spec


def train(job,gpu,out,weights,smoke=False):
    import torch
    p=job['parameters'];cfg,spec=numerical_config(job);kind=p['training_implementation']
    frozen=frozen_for(job,weights);args=SimpleNamespace(dataset=spec['dataset'],pair=spec['pair'],subject=spec['subject'],seed=spec['seed'],
        gpu=gpu,smoke=smoke,cpu=False,stop_after=None,condition='dml_ds',kind='dml_ds',student=spec['pair'].split('_')[1],zero_at=False)
    if kind in ('repair_native','repair_legacy'):
        from experiments.bidir.run_repair_eight import runtime,run
        s=dict(spec,parameters=p,phase='search' if smoke else 'final')
        key=f"{spec['pair']}:{spec['dataset']}:{spec['subject']}:{spec['seed']}"
        f=dict(weights=weights,references={key:dict(source_identity=job['context']['source_identity'],
            baseline=job['context']['baseline'],legacy_AT_job=job['context']['legacy_AT_job'])})
        c,s=runtime(s,f);run(s,c,f,gpu,out,smoke)
    elif kind in ('native','native_at'):
        if smoke:spec['phase']='search';spec['id']=digest({k:v for k,v in spec.items() if k!='id'})
        module=importlib.import_module('experiments.bidir.'+('run_nine_tuning' if kind=='native' else 'run_tuned_at'))
        module.run(spec,cfg,frozen,gpu,out,smoke)
    elif kind=='attention_all':
        module=importlib.import_module('experiments.bidir.run_at_all_fewshot')
        base=job['context']['legacy_AT_job']
        def actual(_job,_cfg):
            big,small=spec['pair'].split('_')
            return cfg['teacher_training'] if big=='mirepnet' else cfg['teacher_training'][big],cfg['student_training'][small],p['batch_size'],cfg
        original=module.actual_training;module.actual_training=actual
        try:module.run(base,cfg,frozen,args,out)
        finally:module.actual_training=original
    else:
        name={'pair':'run_dml_ds_fewshot_pairs','mirepnet':'run_mirepnet_fewshot_8_30',
              'dcm_one':'run_dcm_fewshot','dcm_all':'run_dcm_fewshot_all'}[kind]
        module=importlib.import_module('experiments.bidir.'+name)
        if job['context']['source_config']:module.CONFIG=ROOT/job['context']['source_config']
        for save_name in ('atomic_save','atomic_torch'):
            if hasattr(module,save_name):
                save=getattr(module,save_name)
                def periodic(path,value,save=save):
                    epoch=value.get('epoch')
                    if epoch is None or epoch%5==0 or epoch==(2 if smoke else p['epochs']):return save(path,value)
                setattr(module,save_name,periodic)
        # Restrict diagnostic evaluation to the calibration split; formal training keeps the original splitter.
        if smoke:
            from experiments.bidir.run_nine_tuning import inner_split
            if kind=='mirepnet':
                original=module.data_for
                def split(*a,**kw):
                    source,outer,cal,test=original(*a,**kw)
                    inner=inner_split(outer,spec['seed'],cfg,'search')
                    return source,inner,inner['trial_uid_cal'].tolist(),inner['trial_uid_test'].tolist()
                module.data_for=split
            else:
                original=module._split_subject
                def split(*a,**kw):return inner_split(original(*a,**kw),spec['seed'],cfg,'search')
                module._split_subject=split
        try:
            if kind=='mirepnet':
                with single_interop_request(torch):module.run(args,cfg,out)
            else:module.run(args,cfg,out)
        finally:
            if smoke:setattr(module,'data_for' if kind=='mirepnet' else '_split_subject',original)
    torch.cuda.empty_cache()


def execute(job,gpu,out,weights,smoke=False):
    from experiments.bidir.budget100 import epoch_count
    from experiments.bidir.final_dml_config import load
    from experiments.bidir.dml_parameter_catalog import NAMES
    p=job['parameters'];spec=job['spec'];big,small=spec['pair'].split('_')
    if final.fingerprint()[0]!=spec['runtime_sha256']:raise ValueError('Prepared numerical runtime changed')
    current=load()[spec['dataset']][NAMES[big]+'-'+NAMES[small]][spec['method']]
    if current!=p or digest(p)!=spec['canonical_parameter_sha256']:
        raise ValueError('Final YAML entry changed; prepare a new immutable training plan')
    expected=job['context']['baseline']
    if sha(expected['evaluation'])!=expected['evaluation_sha256'] or sha(Path(expected['evaluation']).with_name('predictions.npz'))!=expected['predictions_sha256']:
        raise ValueError('Retained input/initialization identity reference changed')
    out=require_external_output(out);out.mkdir(parents=True,exist_ok=True)
    binding=dict(parameters=p,parameter_sha256=digest(p),resolved_config=job['runtime_config'],spec=spec,
        context=job['context'],smoke=smoke,training_entrypoint_sha256=sha(Path(__file__)),config_resolver_sha256=sha(Path(final.__file__)))
    path=out/'resolved_from_final_yaml.json'
    if path.exists() and json.loads(path.read_text())!=binding:raise ValueError('Resume would change the published recipe')
    write_json(path,binding)
    if not smoke and final.completion(job):return
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(job,gpu,out,weights,smoke)
        doc=json.loads((out/'evaluation.json').read_text());epochs=doc.get('epochs',epoch_count(doc))
        if epochs!=(2 if smoke else p['epochs']):raise ValueError('Training did not finish the YAML epoch budget')
        identity=doc['identity']
        if identity.get('batch_size')!=p['batch_size']:raise ValueError('Actual batch differs from final YAML')
        if not smoke:
            context=job['context']['source_identity']
            for key in ('source_manifest_sha256','train_uid_sha256'):
                if identity[key]!=context[key]:raise ValueError('Fresh training changed source/split identity')
            test=identity.get('test_uid_sha256',identity.get('evaluation_uid_sha256'))
            if test!=context['test_uid_sha256']:raise ValueError('Fresh training changed final test trial identities')
            write_json(out/'canonical_completion.json',dict(job_id=spec['id'],parameter_sha256=digest(p),
                evaluation_sha256=sha(out/'evaluation.json'),predictions_sha256=sha(out/'predictions.npz')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true');parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--folder',type=Path);parser.add_argument('--gpu',type=int)
    parser.add_argument('--dataset',choices=list(final.SUBJECTS));parser.add_argument('--pair')
    parser.add_argument('--method',choices=list(final.METHODS));parser.add_argument('--subject',type=int);parser.add_argument('--seed',type=int)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--resource-marker',default='')
    args=parser.parse_args()
    if args.publish or args.prepare:
        manifest=final.prepare(args.publish)
        missing=[j for j in manifest['jobs'] if j['spec']['method']=='dml_ds_at' and not j['context']['reference_evaluation'] and not final.completion(j)]
        print(json.dumps(dict(config=str(final.CONFIG),method_entries=90,training_units=len(manifest['jobs']),
                             missing_AT_units=len(missing)),ensure_ascii=False));return
    if args.folder is None and all(v is not None for v in (args.dataset,args.pair,args.method,args.subject,args.seed,args.gpu)):
        manifest=json.loads((final.REPORT/'reproduction_manifest.json').read_text());pair=args.pair.replace('-','_').lower()
        matches=[j for j in manifest['jobs'] if (j['dataset'],j['pair'],j['spec']['method'],j['subject'],j['seed'])==
                 (args.dataset,pair,args.method,args.subject,args.seed)]
        if len(matches)!=1:parser.error('Dataset/pair/subject/seed is outside the final YAML plan')
        command=[sys.executable,'-u','-B','-m','experiments.bidir.final_dml_reproduce','--folder',matches[0]['output'],'--gpu',str(args.gpu)]
        if args.smoke:command.append('--smoke')
        os.execv(sys.executable,command)
    if args.folder is None or args.gpu is None:parser.error('Use --publish/--prepare, or select one unit and --gpu')
    job=json.loads((args.folder/'job.json').read_text())
    manifest=json.loads((final.REPORT/'reproduction_manifest.json').read_text())
    if job not in manifest['jobs']:raise ValueError('Training unit is outside the final YAML plan')
    out=(args.folder if str(args.folder).startswith(str(final.OUTPUT/'smoke')+'/') else final.OUTPUT/'smoke'/job['spec']['id']) if args.smoke else Path(job['output'])
    execute(job,args.gpu,out,manifest['weights'],args.smoke)


if __name__=='__main__':main()
