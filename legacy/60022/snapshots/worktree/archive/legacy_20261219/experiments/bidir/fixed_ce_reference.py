"""One immutable CE recipe and source cohort per dataset/model."""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
import yaml

from experiments.bidir.protocol_utils import ROOT, digest, sha, write_json
from experiments.storage import REPORTS_ROOT, require_report_output, resolve_local_file

CONFIG=ROOT/'configs/experiments/fewshot_ce_fixed.yaml'
REPORT=REPORTS_ROOT/'fixed_ce_reference_v1'
REGISTRY=REPORT/'source_registry.json'
NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','eegnet':'EEGNet','adfcnn':'ADFCNN'}
OFFSETS={'mirepnet':0,'ifnet':1009,'eegnet':2017,'adfcnn':3019}
# Explicit user choice on 2026-12-03, applied to whole five-dataset cohorts.
# This selects a historical recipe, including its numerical RNG implementation.
STUDENT_PAIRS={'ifnet':'cbramod_ifnet','eegnet':'neurogpt_eegnet','adfcnn':'neurogpt_adfcnn'}
BANNED=('score', 'accuracy', 'balanced_accuracy', 'none_accuracy', 'delta', 'ci95',
        'mean_result', 'test_result', 'validation_result')


def paired_training(identity,model):
    big,small=identity['pair'].split('_')
    role='big' if model==big else 'small'
    if role+'_training' in identity:return identity[role+'_training']
    # The first DCM runners retained the hashed experiment YAML instead of
    # copying optimizer values into each result. Verify it before reading.
    paths=[p for p in identity['code_sha256'] if p.startswith('configs/experiments/')]
    if len(paths)!=1:raise ValueError('Historical CE optimizer evidence is ambiguous')
    path=ROOT/paths[0]
    if sha(path)!=identity['code_sha256'][paths[0]]:
        raise ValueError('Historical CE optimizer config changed')
    pair=yaml.safe_load(path.read_text())['pairs'][identity['pair']]
    if pair['epochs']!=identity['epochs'] or pair['batch_size']!=identity['batch_size']:
        raise ValueError('Historical CE budget differs from its retained configuration')
    return dict(optimizer='adamw',lr=pair[role+'_lr'],weight_decay=pair[role+'_weight_decay'])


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
        training=paired_training(i,model)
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
    """Use the user-selected student cohorts; keep existing teacher references."""
    chosen={}
    for job in jobs:
        big,small=job['pair'].split('_')
        targets=[]
        if job['pair']==STUDENT_PAIRS[small]:targets.append((small,'small'))
        if big=='mirepnet':targets.append(('mirepnet','big'))
        elif small=='ifnet':targets.append((big,'big'))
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
        if model in STUDENT_PAIRS and (i.get('pair')!=STUDENT_PAIRS[model] or i.get('condition')!='none'):
            raise ValueError('Student reference differs from the user-selected historical CE cohort')
        params=parameters(doc,model)
        prior=entries.setdefault(dataset,{}).setdefault(NAMES[model],params)
        if prior!=params:raise ValueError('CE parameter recipe differs across subjects/seeds')
        records.append(dict(dataset=dataset,model=model,subject=subject,seed=seed,parameter_sha256=digest(params),
                            predictions_sha256=sha(path.with_name('predictions.npz')),**ref))
    subjects={'BNCI2014004':9,'BNCI2014001':9,'BNCI2014001-4':9,'BNCI2015001':12,'AlexMI':8}
    expected={(ds,m,s,z) for ds,n in subjects.items() for m in NAMES for s in range(n) for z in (666,667,668)}
    if set(chosen)!=expected:raise ValueError('Fixed CE requires all six models and complete five-dataset cohorts')
    return entries,records


def accept_user_selected(jobs):
    """Explicit migration; parameter edits alone never relabel old predictions."""
    import shutil
    entries,records=build(jobs)
    if CONFIG.exists() and REGISTRY.exists():
        previous=json.loads(REGISTRY.read_text())
        if digest(load_parameters())!=previous['parameter_sha256']:
            raise ValueError('Existing CE parameters must match their sources before migration')
        if load_parameters()==entries and previous['records']==records:
            registry.cache_clear();return registry()
        archive=REPORT/('history_before_user_selection_20261203_'+previous['parameter_sha256'][:12])
        archive.mkdir(parents=True,exist_ok=True)
        for path in (CONFIG,REGISTRY):
            target=archive/path.name
            if target.exists() and target.read_bytes()!=path.read_bytes():
                raise ValueError('CE history archive would overwrite a different version')
            if not target.exists():shutil.copy2(path,target)
    CONFIG.write_text('# Fixed CE parameters only. Source evidence and scores stay in results/.\n'+
                      yaml.safe_dump(entries,sort_keys=False,allow_unicode=True))
    write_json(require_report_output(REGISTRY),dict(parameter_sha256=digest(entries),records=records))
    write_json(require_report_output(REPORT/'user_selection_20261203.json'),dict(
        student_pairs=STUDENT_PAIRS,parameter_sha256=digest(entries),
        selection='User explicitly selected whole historical CE cohorts; no per-cell score selection',
        numerical_protocol='Historical pair-global RNG is retained, not relabeled as isolated model RNG',
        training_started=False,student_records=sum(r['model'] in STUDENT_PAIRS for r in records)))
    registry.cache_clear();return registry()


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


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accept-user-selected',action='store_true',required=True)
    parser.add_argument('--jobs-manifest', type=Path, required=True,
                        help='verified retained manifest containing the selected CE jobs')
    args=parser.parse_args()
    jobs=json.loads(resolve_local_file(args.jobs_manifest).read_text())['jobs']
    accept_user_selected(jobs)
    print(json.dumps(dict(parameter_yaml=str(CONFIG),registry=str(REGISTRY),student_pairs=STUDENT_PAIRS)))


if __name__=='__main__':main()
