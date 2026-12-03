"""One immutable CE recipe and source cohort per dataset/model."""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
import yaml

from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json
from experiments.storage import REPORTS_ROOT,require_report_output

CONFIG=ROOT/'configs/experiments/fewshot_ce_fixed.yaml'
REPORT=REPORTS_ROOT/'fixed_ce_reference_v1'
REGISTRY=REPORT/'source_registry.json'
NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','eegnet':'EEGNet','adfcnn':'ADFCNN'}
OFFSETS={'mirepnet':0,'ifnet':1009,'eegnet':2017,'adfcnn':3019}


def parameters(doc,model):
    i=doc['identity'];kind=i.get('kind');training=None
    if kind in ('teacher','student'):
        paths=[p for p in i['code_sha256'] if p.startswith('configs/experiments/')]
        if len(paths)!=1:raise ValueError('Independent CE must retain one experiment configuration')
        path=ROOT/paths[0]
        if sha(path)!=i['code_sha256'][paths[0]]:raise ValueError('Historical CE optimizer config changed')
        cfg=yaml.safe_load(path.read_text())
        training=cfg['teacher_training'] if kind=='teacher' else cfg['student_training'][model]
        rng=dict(implementation='model_isolated_streams_v1',model_seed_offset=OFFSETS[model],
                 model_dropout_seed_offset=40001,shuffle_seed_offset=100003)
    else:
        big,small=i['pair'].split('_')
        training=i['big_training'] if model==big else i['small_training']
        rng=dict(implementation='legacy_pair_global_stream_v1',initialization_order=[NAMES[big],NAMES[small]],
                 model_seed_offset=0,dropout_stream='shared_global_teacher_then_student',shuffle_seed_offset=100003)
    return dict(dataset=i['dataset'],model_name=NAMES[model],method='ce',epochs=i['epochs'],
        batch_size=i['batch_size'],optimizer_type=training['optimizer'],lr=training['lr'],weight_decay=training['weight_decay'],
        optimizer_eps=1e-8,optimizer_betas=[.9,.999],clip_grad_norm=1.,lr_scheduler='epoch_cosine',
        scheduler_update='epoch_end',warmup_epochs=0,label_smoothing=0.,seeds=[666,667,668],
        task_mode='Fewshot',train_percentage=.3,test_percentage=.7,cpu_threads=1,dataloader_workers=0,
        input_preprocessing=i.get('mirepnet_preprocessing') or 'verified_broadband_canonical_4s_250Hz',
        randomness=rng)


def build(jobs):
    """Choose by source identity, never by score: independent students/MI; IFNet anchor for other teachers."""
    chosen={}
    for job in jobs:
        big,small=job['pair'].split('_')
        targets=[]
        if big=='mirepnet':targets += [(small,'small'),('mirepnet','big')]
        elif small=='ifnet':targets += [(big,'big')]
        for model,role in targets:
            key=job['dataset'],model,job['subject'],job['seed']
            ref=dict(path=job['ce_'+role],evaluation_sha256=job['ce_'+role+'_sha256'])
            if key in chosen and chosen[key]!=ref:raise ValueError('Independent CE has conflicting sources')
            chosen[key]=ref
    entries={};records=[]
    for (dataset,model,subject,seed),ref in sorted(chosen.items()):
        path=Path(ref['path'])
        if sha(path)!=ref['evaluation_sha256']:raise ValueError('Frozen CE source changed')
        doc=json.loads(path.read_text());i=doc['identity']
        if i['dataset']!=dataset or i['subject']!=subject or i['seed']!=seed or i.get('smoke') or i['epochs']!=100:
            raise ValueError('Invalid CE subject/seed/budget')
        if model in ('ifnet','eegnet','adfcnn') and (i.get('kind'),i.get('student'))!=('student',model):
            raise ValueError('Student reference must be independently trained CE')
        params=parameters(doc,model)
        prior=entries.setdefault(dataset,{}).setdefault(NAMES[model],params)
        if prior!=params:raise ValueError('CE parameter recipe differs across subjects/seeds')
        records.append(dict(dataset=dataset,model=model,subject=subject,seed=seed,parameter_sha256=digest(params),
                            predictions_sha256=sha(path.with_name('predictions.npz')),**ref))
    from experiments.bidir.final_dml_config import SUBJECTS
    expected={(ds,m,s,z) for ds,n in SUBJECTS.items() for m in NAMES for s in range(n) for z in (666,667,668)}
    if set(chosen)!=expected:raise ValueError('Fixed CE requires all six models and complete five-dataset cohorts')
    return entries,records


def prepare(jobs):
    if REGISTRY.exists() and not CONFIG.exists():raise ValueError('Fixed CE parameter file is missing')
    if not REGISTRY.exists():
        entries,records=build(jobs)
        if CONFIG.exists():
            if load_parameters()!=entries:raise ValueError('Retained CE does not match the fixed CE YAML')
        else:
            CONFIG.write_text('# Fixed CE parameters only. Source evidence and scores stay in results/.\n'+yaml.safe_dump(entries,sort_keys=False,allow_unicode=True))
        write_json(require_report_output(REGISTRY),dict(parameter_sha256=digest(entries),records=records))
    registry.cache_clear()
    return registry()


@lru_cache(maxsize=1)
def registry():
    params=load_parameters();doc=json.loads(REGISTRY.read_text())
    if digest(params)!=doc['parameter_sha256']:raise ValueError('Fixed CE YAML changed; historical predictions cannot be relabeled')
    return {(r['dataset'],r['model'],r['subject'],r['seed']):r for r in doc['records']}


def load_parameters():
    from experiments.bidir.dml_parameter_catalog import BANNED
    params=yaml.safe_load(CONFIG.read_text())
    def walk(value):
        if isinstance(value,dict):
            for key,child in value.items():
                if any(word in str(key).lower() for word in BANNED):
                    raise ValueError('CE YAML must contain parameters only')
                walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    walk(params)
    return params


def reference(job,model):
    r=registry()[job['dataset'],model,job['subject'],job['seed']]
    path=Path(r['path'])
    if sha(path)!=r['evaluation_sha256'] or sha(path.with_name('predictions.npz'))!=r['predictions_sha256']:
        raise ValueError('Fixed CE evaluation/predictions changed')
    return r
