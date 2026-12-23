"""One fixed AT condition on the five most recently completed tuned DML-DS recipes."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json,fingerprint as base_fingerprint
from experiments.storage import require_external_output,require_report_output

CONFIG=ROOT/'configs/experiments/fewshot_dml_ds_tuned_at_five_v1.yaml'
PREVIOUS=ROOT/'results/dml_ds_parameter_batch2_fewshot_100_v1'


def settings():
    cfg=yaml.safe_load(CONFIG.read_text())
    expected={('cbramod_ifnet','BNCI2014001'),('mirepnet_adfcnn','BNCI2014004'),
              ('neurogpt_ifnet','BNCI2014004'),('neurogpt_ifnet','BNCI2015001'),('neurogpt_ifnet','AlexMI')}
    if (cfg['epochs']!=100 or cfg['seeds']!=[666,667,668] or len(cfg['cases'])!=5 or
            {(c['pair'],c['dataset']) for c in cfg['cases']}!=expected or sum(c['subjects'] for c in cfg['cases'])!=47):
        raise ValueError('Unexpected five-setting few-shot scope')
    if (cfg['at_weight'],cfg['warmup_epochs'],cfg['ramp_epochs'])!=(1.0,5,5):
        raise ValueError('Only the existing fixed AT recipe is authorized')
    return cfg


def roots(cfg):
    return require_external_output(cfg['output_root']),require_report_output(ROOT/cfg['report_root']/'manifest.json').parent


def fingerprint():
    _,files=base_fingerprint()
    paths=[CONFIG,ROOT/'collab/attention_transfer_all.py',ROOT/'collab/cross_domain_features.py',
           ROOT/'experiments/bidir/queue_param_batch1.py',ROOT/'experiments/bidir/queue_nine_tuning.py',
           ROOT/'experiments/bidir/param_batch1_protocol.py',ROOT/'experiments/bidir/param_batch2_protocol.py',
           *ROOT.glob('experiments/bidir/*tuned_at*.py')]
    # The reporter/catalog are not consumed by numerical training.
    paths=[p for p in paths if p.name!='report_tuned_at.py']
    for p in paths:files[str(p.relative_to(ROOT))]=sha(p)
    return digest(files),files


def folder(root,spec):return Path(root)/'AT'/spec['id']


def result_path(root,spec):return folder(root,spec)/'evaluation.json'


def complete(root,spec):
    path=result_path(root,spec);marker=path.with_name('completion.json')
    if not marker.exists():return False
    if json.loads(marker.read_text())!=dict(job_id=spec['id'],evaluation_sha256=sha(path),predictions_sha256=sha(path.with_name('predictions.npz'))):
        raise ValueError('AT completion identity differs')
    doc=json.loads(path.read_text())
    if doc['job']!=spec or doc['epochs']!=100 or doc['method']!='dml_ds_at' or doc['evaluation_scope']!='test' or doc['identity']['smoke']:
        raise ValueError('AT retained protocol differs')
    return True


def runtime_config(cfg,spec):
    result=copy.deepcopy(cfg);big=spec['pair'].split('_')[0]
    result['teacher_training'][big].update(lr=spec['teacher_lr'],weight_decay=spec['teacher_weight_decay'])
    return result


def check_baseline(identity,spec,smoke):
    ref=spec['baseline'];path=Path(ref['evaluation'])
    if sha(path)!=ref['evaluation_sha256'] or sha(path.with_name('predictions.npz'))!=ref['predictions_sha256']:
        raise ValueError('Matched tuned DML-DS reference changed')
    doc=json.loads(path.read_text());base=doc['identity']
    if doc['epochs']!=100 or doc['evaluation_scope']!='test' or doc['method']!='dml_ds':
        raise ValueError('Reference is not the completed tuned DML-DS final result')
    for field in ('source_manifest_sha256','outer_calibration_uid_sha256','outer_test_uid_sha256',
                  'initial_model_sha256','initial_head_sha256','big_training','small_training','batch_size',
                  'directional_loss_parameters','independent_model_and_head_rng'):
        if identity[field]!=base[field]:raise ValueError(f'AT baseline identity differs: {field}')
    if not smoke:
        for field in ('train_uid_sha256','evaluation_uid_sha256','preprocessing'):
            if identity[field]!=base[field]:raise ValueError(f'AT input/preprocessing differs: {field}')
    return doc


def ramp(epoch,cfg,smoke=False):
    return 1.0 if smoke else min(1.0,max(0.0,(epoch-cfg['warmup_epochs'])/cfg['ramp_epochs']))
