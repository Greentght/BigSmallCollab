"""Immutable step-0 dynamics diagnosis: frozen final DML-DS recipes, inner validation only."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json
from experiments.storage import require_external_output,require_report_output

CONFIG=ROOT/'configs/experiments/fewshot_dml_dynamics_diag_v1.yaml'
NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','eegnet':'EEGNet'}
CONDITIONS=('dml_ds','big_ce_joint','big_ds_joint')


def settings():
    c=yaml.safe_load(CONFIG.read_text())
    expected={('cbramod_ifnet','BNCI2014001',9),('cbramod_eegnet','BNCI2014004',9),('mirepnet_ifnet','BNCI2014004',9)}
    if ({(x['pair'],x['dataset'],x['subjects']) for x in c['cases']}!=expected or c['epochs']!=100 or
            c['seeds']!=[666,667,668] or tuple(c['conditions'])!=CONDITIONS or c['phase']!='search' or
            c['cpu_threads']!=1 or c['num_workers']!=0 or c['workers']>4 or c['poll_seconds']<10 or
            c['base_method']!='dml_ds'):
        raise ValueError('Unexpected diagnosis scope')
    return c


def roots(c):
    return require_external_output(c['output_root']),require_report_output(ROOT/c['report_root']/'manifest.json').parent


def fingerprint():
    from experiments.bidir.final_dml_config import fingerprint as previous
    _,files=previous()
    for path in (CONFIG,Path(__file__),ROOT/'experiments/bidir/run_dml_dynamics_diag.py',
                 ROOT/'collab/post_at_pilot.py'):
        files[str(path.relative_to(ROOT))]=sha(path)
    # The published YAML may be updated by other queues; each recipe is copied into frozen.json.
    files.pop('configs/experiments/fewshot_dml_ds_final.yaml',None)
    return digest(files),files


def normalized_parameters(value,changes):
    p=copy.deepcopy(value)
    for key,v in dict(student_aux_weights=[1,1],student_head_lr_multiplier=1.,kl_warmup_epochs=0,kl_ramp_epochs=1).items():
        p.setdefault(key,v)
    for key,v in changes.items():
        if key not in p:raise ValueError(f'Unknown override: {key}')
        p[key]=v
    return p


def prepare(c):
    from experiments.bidir import final_dml_config as official
    root,report=roots(c);root.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    path=root/'frozen.json'
    if path.exists():
        frozen=json.loads(path.read_text())
        if frozen['config']!=c or frozen['runtime_sha256']!=fingerprint()[0]:
            raise ValueError('Prepared diagnosis identity changed; retain the original frozen plan')
        return frozen
    published_sha=sha(official.CONFIG);document=official.load()
    plan=json.loads((official.REPORT/'reproduction_manifest.json').read_text())
    lookup={(j['pair'],j['dataset'],j['subject'],j['seed'],j['spec']['method']):j for j in plan['jobs']}
    recipes,references={},{}
    for case in c['cases']:
        pair,dataset=case['pair'],case['dataset'];key=pair+':'+dataset
        label='-'.join(NAMES[n] for n in pair.split('_'))
        recipes[key]=copy.deepcopy(document[dataset][label]['dml_ds'])
        for subject in range(case['subjects']):
            for seed in c['seeds']:
                j=lookup[pair,dataset,subject,seed,'dml_ds']
                if j['parameters']!=recipes[key]:
                    raise ValueError('Reproduction manifest is stale relative to the final YAML')
                references[f'{key}:{subject}:{seed}']=dict(source_identity=j['context']['source_identity'],
                    baseline=j['context']['baseline'],legacy_AT_job=j['context']['legacy_AT_job'])
    runtime,files=fingerprint()
    frozen=dict(config=c,runtime_sha256=runtime,code_sha256=files,recipes=recipes,references=references,
                weights=plan['weights'],source_parameter_yaml_sha256=published_sha)
    if sha(official.CONFIG)!=published_sha:raise ValueError('Final recipes changed during preparation; retry')
    write_json(path,frozen)
    return frozen


def make_job(c,frozen,case,subject,seed,condition):
    if condition not in CONDITIONS:raise ValueError('Unsupported diagnosis condition')
    key=case['pair']+':'+case['dataset'];raw=frozen['recipes'][key]
    spec=dict(experiment=c['experiment_id'],frozen_hash=digest(frozen),pair=case['pair'],dataset=case['dataset'],
              subject=subject,seed=seed,phase='search',condition=condition,profile=condition,
              parameters=normalized_parameters(raw,c['conditions'][condition]),base_parameter_sha256=digest(raw),
              probe_epochs=c['probe_epochs'],epochs=100)
    spec['id']=digest(spec)
    return spec


def make_jobs(c,frozen):
    # Interleave cases and conditions so partial progress already covers every cell.
    jobs=[make_job(c,frozen,case,subject,seed,condition)
          for subject in range(9) for seed in c['seeds'] for condition in CONDITIONS
          for case in c['cases'] if subject<case['subjects']]
    if len(jobs)!=243 or len({s['id'] for s in jobs})!=243:
        raise ValueError('Expected 243 unique diagnosis training units')
    return jobs


def folder(root,spec):return Path(root)/spec['condition']/spec['id']


def runtime(spec,frozen):
    from experiments.bidir.run_repair_eight import runtime as old
    cfg,s=old(spec,frozen)
    return cfg,s


def complete(root,spec):
    out=folder(root,spec);marker=out/'completion.json'
    if not marker.exists():return False
    path=out/'evaluation.json';record=json.loads(marker.read_text())
    if record!=dict(job_id=spec['id'],evaluation_sha256=sha(path),predictions_sha256=sha(out/'predictions.npz')):
        raise ValueError('Completed diagnosis artifact identity changed')
    doc=json.loads(path.read_text())
    if (doc['job']!=spec or doc['epochs']!=100 or doc['evaluation_scope']!='validation' or
            doc['identity']['smoke'] or not (out/'training.json').exists()):
        raise ValueError('Completed diagnosis protocol differs from its frozen plan')
    return True
