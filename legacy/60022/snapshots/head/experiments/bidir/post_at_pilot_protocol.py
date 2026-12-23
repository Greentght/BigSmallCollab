"""Immutable five-setting pilot; no test-based selection or automatic recipe publication."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json
from experiments.storage import require_external_output,require_report_output

CONFIG=ROOT/'configs/experiments/fewshot_post_at_pilot_v1.yaml'
NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','eegnet':'EEGNet'}
CONDITIONS=('pcgrad','bd_kd','cam_ce','cat_kd')


def settings():
    c=yaml.safe_load(CONFIG.read_text())
    expected={('cbramod_ifnet','BNCI2014001',9),('neurogpt_ifnet','BNCI2014004',9),
              ('neurogpt_ifnet','AlexMI',8),('mirepnet_ifnet','BNCI2014004',9),('cbramod_eegnet','BNCI2014004',9)}
    if ({(x['pair'],x['dataset'],x['subjects']) for x in c['cases']}!=expected or len(c['cases'])!=5 or
        c['epochs']!=100 or c['seeds']!=[666,667,668] or c['conditions']!=list(CONDITIONS) or
        c['calibration_fraction']!=.3 or c['test_fraction']!=.7 or c['cpu_threads']!=1 or c['num_workers']!=0):
        raise ValueError('Unexpected authorized pilot scope')
    if c['base_method']!='dml_ds_at' or c['selection']!='fixed_terminal_epoch_no_hyperparameter_search':
        raise ValueError('Pilot must use frozen final recipes without test selection')
    return c


def roots(c):
    return require_external_output(c['output_root']),require_report_output(ROOT/c['report_root']/'manifest.json').parent


def fingerprint():
    from experiments.bidir.final_dml_config import fingerprint as previous
    _,files=previous()
    for path in (CONFIG,Path(__file__),ROOT/'collab/post_at_pilot.py',ROOT/'experiments/bidir/run_post_at_pilot.py'):
        files[str(path.relative_to(ROOT))]=sha(path)
    # Published parameter YAML may be independently updated by the running CV queue.
    # Each base entry is copied into frozen.json and hashed once at preparation.
    files.pop('configs/experiments/fewshot_dml_ds_final.yaml',None)
    return digest(files),files


def normalized_parameters(value):
    p=copy.deepcopy(value)
    defaults=dict(student_aux_weights=[1,1],student_head_lr_multiplier=1.,kl_warmup_epochs=0,kl_ramp_epochs=1,
                  at_layer_weights=[1,1,1],at_weight_teacher_from_student=p.get('at_weight',1.),
                  at_weight_student_from_teacher=p.get('at_weight',1.))
    for key,v in defaults.items():p.setdefault(key,v)
    return p


def result_reference(job):
    from experiments.bidir.final_dml_config import completion
    from experiments.bidir.budget100 import epoch_count
    if completion(job):
        path=Path(job['output'])/'evaluation.json'
    else:
        path=Path(job['context']['reference_evaluation'])
        if sha(path)!=job['context']['reference_evaluation_sha256'] or sha(path.with_name('predictions.npz'))!=job['context']['reference_predictions_sha256']:
            raise ValueError('Published reference files changed')
    doc=json.loads(path.read_text())
    identity=doc['identity'];scope=doc.get('evaluation_scope',doc.get('evaluation_split'))
    if (doc.get('epochs',epoch_count(doc))!=100 or scope not in (None,'test') or identity.get('smoke',False) or
        identity.get('test_uid_sha256',identity.get('outer_test_uid_sha256'))!=job['context']['source_identity']['test_uid_sha256']):
        raise ValueError('Only complete 100-epoch final test references are reusable')
    p=job['parameters']
    for field,role in [('big_training','teacher'),('small_training','student')]:
        actual=identity[field]
        if actual['lr']!=p[role]['lr'] or actual['weight_decay']!=p[role]['weight_decay']:
            raise ValueError('Actual retained optimizer differs from its published recipe')
    if identity['batch_size']!=p['batch_size']:
        raise ValueError('Actual retained batch differs from its published recipe')
    return dict(evaluation=str(path),evaluation_sha256=sha(path),predictions_sha256=sha(path.with_name('predictions.npz')),
                base_parameter_sha256=digest(p))


def prepare(c):
    from experiments.bidir import final_dml_config as official
    root,report=roots(c);root.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    path=root/'frozen.json'
    if path.exists():
        frozen=json.loads(path.read_text())
        if frozen['config']!=c or frozen['runtime_sha256']!=fingerprint()[0]:
            raise ValueError('Prepared experiment identity changed; retain the original frozen plan')
        return frozen
    published_sha=sha(official.CONFIG)
    document=official.load()
    plan=json.loads((official.REPORT/'reproduction_manifest.json').read_text())
    detail_path=ROOT/'results/dml_ds_at_100epoch_all45_audit_v1/逐被试种子结果与来源.csv'
    with detail_path.open(encoding='utf-8-sig',newline='') as stream:
        detail={(r['pair'],r['dataset'],int(r['subject']),int(r['seed']),r['role']):r for r in csv.DictReader(stream)}
    lookup={(j['pair'],j['dataset'],j['subject'],j['seed'],j['spec']['method']):j for j in plan['jobs']}
    recipes,references={},{}
    for case in c['cases']:
        pair,dataset=case['pair'],case['dataset'];key=pair+':'+dataset
        label='-'.join(NAMES[n] for n in pair.split('_'))
        recipes[key]=copy.deepcopy(document[dataset][label]['dml_ds_at'])
        for subject in range(case['subjects']):
            for seed in c['seeds']:
                base={}
                for method in ('dml_ds','dml_ds_at'):
                    j=lookup[pair,dataset,subject,seed,method]
                    if j['parameters']!=document[dataset][label][method]:
                        raise ValueError('Reproduction manifest is stale relative to the final YAML')
                    base[method]=result_reference(j)
                j=lookup[pair,dataset,subject,seed,'dml_ds_at']
                ce={}
                for role in ('big','small'):
                    row=detail[pair,dataset,subject,seed,role];source=Path(row['none_source'])
                    if sha(source)!=row['none_source_sha256']:raise ValueError('Initial CE reference changed')
                    ce[role]=dict(evaluation=str(source),evaluation_sha256=sha(source),
                        accuracy=float(row['none_accuracy']),balanced_accuracy=float(row['none_balanced_accuracy']))
                references[f'{key}:{subject}:{seed}']=dict(source_identity=j['context']['source_identity'],
                    baseline=j['context']['baseline'],legacy_AT_job=j['context']['legacy_AT_job'],retained=base,ce=ce)
    runtime,files=fingerprint()
    frozen=dict(config=c,runtime_sha256=runtime,code_sha256=files,recipes=recipes,references=references,
                weights=plan['weights'],source_parameter_yaml_sha256=published_sha,
                baseline_inventory_csv=str(ROOT/'results/dml_ds_at_100epoch_all45_audit_v1/全部组合结果.csv'))
    frozen['baseline_inventory_csv_sha256']=sha(frozen['baseline_inventory_csv'])
    if sha(official.CONFIG)!=published_sha:raise ValueError('Final recipes changed during preparation; retry with a consistent snapshot')
    write_json(path,frozen)
    # Freeze a small historical table so concurrently published scores cannot relabel this pilot.
    (report/'frozen_baseline_inventory.csv').write_bytes(Path(frozen['baseline_inventory_csv']).read_bytes())
    return frozen


def make_job(c,frozen,case,subject,seed,condition,phase='final'):
    if condition not in CONDITIONS and not (condition=='baseline' and phase=='search'):
        raise ValueError('Unsupported pilot condition')
    key=case['pair']+':'+case['dataset'];raw=frozen['recipes'][key]
    spec=dict(experiment=c['experiment_id'],frozen_hash=digest(frozen),pair=case['pair'],dataset=case['dataset'],
              subject=subject,seed=seed,phase=phase,condition=condition,profile=condition,
              parameters=normalized_parameters(raw),base_parameter_sha256=digest(raw),epochs=100)
    spec['id']=digest(spec)
    return spec


def make_jobs(c,frozen):
    jobs=[make_job(c,frozen,case,subject,seed,condition)
          for subject in range(9) for seed in c['seeds'] for condition in c['conditions']
          for case in c['cases'] if subject<case['subjects']]
    if len(jobs)!=528 or len({s['id'] for s in jobs})!=528:
        raise ValueError('Expected 528 unique fixed-recipe double-model training units')
    return jobs


def folder(root,spec):return Path(root)/spec['condition']/spec['id']


def runtime(spec,frozen):
    from experiments.bidir.run_repair_eight import runtime as old
    return old(spec,frozen)


def complete(root,spec):
    out=folder(root,spec);marker=out/'completion.json'
    if not marker.exists():return False
    path=out/'evaluation.json';record=json.loads(marker.read_text())
    if record!=dict(job_id=spec['id'],evaluation_sha256=sha(path),predictions_sha256=sha(out/'predictions.npz')):
        raise ValueError('Completed pilot artifact identity changed')
    doc=json.loads(path.read_text())
    if (doc['job']!=spec or doc['epochs']!=100 or doc['evaluation_scope']!='test' or
        doc['method']!=spec['condition'] or doc['identity']['smoke'] or
        doc['identity']['base_parameter_sha256']!=spec['base_parameter_sha256']):
        raise ValueError('Completed pilot protocol differs from its frozen recipe')
    return True
