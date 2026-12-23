"""Immutable fixed-rule teacher-timescale pilot; no search, terminal epoch, outer test once."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json
from experiments.storage import require_external_output,require_report_output

CONFIG=ROOT/'configs/experiments/fewshot_teacher_gate_v1.yaml'
NAMES={'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','eegnet':'EEGNet'}
CONDITIONS=('dml_ds','big_ce_joint','teacher_converge_gate','teacher_freeze_at_converge','cos_gate')
MODES={'none','converge_gate','converge_freeze','cos_gate'}
DETAIL=ROOT/'results/dml_ds_at_100epoch_all45_audit_v1/逐被试种子结果与来源.csv'


def settings():
    c=yaml.safe_load(CONFIG.read_text())
    expected={('cbramod_ifnet','BNCI2014001',9),('cbramod_eegnet','BNCI2014004',9),('mirepnet_ifnet','BNCI2014004',9)}
    if ({(x['pair'],x['dataset'],x['subjects']) for x in c['cases']}!=expected or c['epochs']!=100 or
            c['seeds']!=[666,667,668] or tuple(c['conditions'])!=CONDITIONS or c['phase']!='final' or
            any(v['mode'] not in MODES for v in c['conditions'].values()) or
            c['cpu_threads']!=1 or c['num_workers']!=0 or c['workers']>4 or c['poll_seconds']<10 or
            c['base_method']!='dml_ds' or c['selection']!='fixed_terminal_epoch_no_hyperparameter_search'):
        raise ValueError('Unexpected teacher-gate scope')
    return c


def roots(c):
    return require_external_output(c['output_root']),require_report_output(ROOT/c['report_root']/'manifest.json').parent


def fingerprint():
    from experiments.bidir.final_dml_config import fingerprint as previous
    _,files=previous()
    for path in (CONFIG,Path(__file__),ROOT/'experiments/bidir/run_teacher_gate.py',ROOT/'collab/post_at_pilot.py',
                 ROOT/'experiments/bidir/run_dml_dynamics_diag.py',ROOT/'experiments/bidir/dml_dynamics_diag_protocol.py'):
        files[str(path.relative_to(ROOT))]=sha(path)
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
            raise ValueError('Prepared teacher-gate identity changed; retain the original frozen plan')
        return frozen
    published_sha=sha(official.CONFIG);document=official.load()
    plan=json.loads((official.REPORT/'reproduction_manifest.json').read_text())
    lookup={(j['pair'],j['dataset'],j['subject'],j['seed'],j['spec']['method']):j for j in plan['jobs']}
    with DETAIL.open(encoding='utf-8-sig',newline='') as stream:
        detail={(r['pair'],r['dataset'],int(r['subject']),int(r['seed']),r['role']):r for r in csv.DictReader(stream)}
    recipes,references={},{}
    for case in c['cases']:
        pair,dataset=case['pair'],case['dataset'];key=pair+':'+dataset
        label='-'.join(NAMES[n] for n in pair.split('_'))
        recipes[key]=copy.deepcopy(document[dataset][label]['dml_ds'])
        for subject in range(case['subjects']):
            for seed in c['seeds']:
                j=lookup[pair,dataset,subject,seed,'dml_ds']
                if j['parameters']!=recipes[key]:raise ValueError('Reproduction manifest is stale relative to the final YAML')
                published={}
                for role in ('big','small'):
                    row=detail[pair,dataset,subject,seed,role]
                    for method in ('none','dml_ds'):
                        source=Path(row[method+'_source'])
                        if sha(source)!=row[method+'_source_sha256']:raise ValueError('Published reference changed')
                        published.setdefault(method,{})[role]=dict(evaluation=str(source),evaluation_sha256=row[method+'_source_sha256'],
                            accuracy=float(row[method+'_accuracy']),balanced_accuracy=float(row[method+'_balanced_accuracy']))
                references[f'{key}:{subject}:{seed}']=dict(source_identity=j['context']['source_identity'],
                    baseline=j['context']['baseline'],legacy_AT_job=j['context']['legacy_AT_job'],published=published)
    runtime,files=fingerprint()
    frozen=dict(config=c,runtime_sha256=runtime,code_sha256=files,recipes=recipes,references=references,
                weights=plan['weights'],source_parameter_yaml_sha256=published_sha,detail_csv_sha256=sha(DETAIL))
    if sha(official.CONFIG)!=published_sha:raise ValueError('Final recipes changed during preparation; retry')
    write_json(path,frozen)
    return frozen


def make_job(c,frozen,case,subject,seed,condition,phase=None):
    if condition not in CONDITIONS:raise ValueError('Unsupported teacher-gate condition')
    key=case['pair']+':'+case['dataset'];raw=frozen['recipes'][key];rule=c['conditions'][condition]
    spec=dict(experiment=c['experiment_id'],frozen_hash=digest(frozen),pair=case['pair'],dataset=case['dataset'],
              subject=subject,seed=seed,phase=phase or c['phase'],condition=condition,profile=condition,
              mode=rule['mode'],trigger=c['trigger'],parameters=normalized_parameters(raw,rule['overrides']),
              base_parameter_sha256=digest(raw),probe_epochs=c['probe_epochs'],epochs=100)
    spec['id']=digest(spec)
    return spec


def make_jobs(c,frozen):
    jobs=[make_job(c,frozen,case,subject,seed,condition)
          for subject in range(9) for seed in c['seeds'] for condition in CONDITIONS
          for case in c['cases'] if subject<case['subjects']]
    if len(jobs)!=405 or len({s['id'] for s in jobs})!=405:raise ValueError('Expected 405 unique training units')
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
        raise ValueError('Completed teacher-gate artifact identity changed')
    doc=json.loads(path.read_text())
    if (doc['job']!=spec or doc['epochs']!=100 or doc['evaluation_scope']!='test' or
            doc['identity']['smoke'] or not (out/'training.json').exists()):
        raise ValueError('Completed teacher-gate protocol differs from its frozen plan')
    return True
