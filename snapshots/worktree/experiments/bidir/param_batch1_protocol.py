"""First finite batch of full DML-DS hyperparameter combinations on nine settings."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json, fingerprint as base_fingerprint
from experiments.storage import require_external_output, require_report_output

CONFIG=ROOT/'configs/experiments/fewshot_dml_ds_parameter_batch1_v1.yaml'


def settings():
    cfg=yaml.safe_load(CONFIG.read_text())
    if cfg['epochs']!=100 or cfg['seeds']!=[666,667,668] or len(cfg['cases'])!=9:
        raise ValueError('Unexpected first-batch scope or budget')
    if sum(c['subjects'] for c in cfg['cases'])!=83 or list(cfg['profiles'])!=[f'P{i}' for i in range(8)]:
        raise ValueError('Expected exactly eight combinations and 249 subject/seed units')
    if cfg['alpha_big']<=0:
        raise ValueError('Big-model DS must remain enabled')
    for p in cfg['profiles'].values():
        if any(p[k]<=0 for k in ('alpha','weight','weight_big','temperature','student_lr','student_wd_scale')):
            raise ValueError('Every profile must keep DS and both KL directions enabled')
        if p['batch_size'] not in ('native',8,16,32):raise ValueError('Unsupported native minibatch size')
    return cfg


def roots(cfg):
    return (require_external_output(cfg['output_root']),
            require_report_output(ROOT/cfg['report_root']/'manifest.json').parent)


def fingerprint():
    _,files=base_fingerprint()
    for path in [CONFIG,*ROOT.glob('experiments/bidir/*param_batch1*.py')]:
        files[str(path.relative_to(ROOT))]=sha(path)
    return digest(files),files


def job(cfg,frozen_hash,case,subject,seed,profile,phase='search',selection_hash=None):
    if phase not in ('search','final'):raise ValueError('Unknown phase')
    spec={'experiment':cfg['experiment_id'],'frozen_hash':frozen_hash,'pair':case['pair'],
        'dataset':case['dataset'],'subject':subject,'seed':seed,'profile':profile,
        'alpha_big':cfg['alpha_big'],**cfg['profiles'][profile],
        'epochs':100,'phase':phase,'selection_hash':selection_hash}
    spec['id']=digest(spec)
    return spec


def folder(root,spec):return Path(root)/spec['phase']/spec['id']


def complete(root,spec):
    out=folder(root,spec);marker=out/'completion.json'
    if not marker.exists():return False
    expected={'job_id':spec['id'],'evaluation_sha256':sha(out/'evaluation.json'),
              'predictions_sha256':sha(out/'predictions.npz')}
    if json.loads(marker.read_text())!=expected:raise ValueError('Retained completion identity differs')
    result=json.loads((out/'evaluation.json').read_text())
    scope='validation' if spec['phase']=='search' else 'test'
    if result['job']!=spec or result['epochs']!=100 or result['evaluation_scope']!=scope or result['method']!='dml_ds':
        raise ValueError('Only full, correctly scoped 100-epoch DML-DS results are complete')
    return True


def select(cfg,root,jobs,frozen_hash):
    selected={};scores={}
    for case in cfg['cases']:
        values={}
        for profile in cfg['profiles']:
            group=[s for s in jobs if s['pair']==case['pair'] and s['dataset']==case['dataset'] and s['profile']==profile]
            expected={(s,z) for s in range(case['subjects']) for z in cfg['seeds']}
            if len(group)!=len(expected) or {(s['subject'],s['seed']) for s in group}!=expected or any(not complete(root,s) for s in group):
                raise ValueError('Selection requires all subjects and seeds for every combination')
            rows=[json.loads((folder(root,s)/'evaluation.json').read_text()) for s in group]
            if any(r['evaluation_scope']!='validation' for r in rows):raise ValueError('Test data cannot select parameters')
            small=case['pair'].split('_')[1]
            values[profile]=sum(r['models'][small]['balanced_accuracy'] for r in rows)/len(rows)
        key=case['pair']+':'+case['dataset'];selected[key]=max(values,key=values.get);scores[key]=values
    selection={'metric':'small_model_validation_balanced_accuracy','selected':selected,'scores':scores,
               'test_data_used':False,'tie_break':'configuration_order_P0_first'}
    selection_hash=digest(selection)
    final=[job(cfg,frozen_hash,c,s,z,selected[c['pair']+':'+c['dataset']],'final',selection_hash)
           for c in cfg['cases'] for s in range(c['subjects']) for z in cfg['seeds']]
    return {'selection':selection,'selection_hash':selection_hash,'jobs':final}
