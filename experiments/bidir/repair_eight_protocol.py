"""Finite, validation-selected repair of four DML-DS and four AT settings."""
from __future__ import annotations

import copy
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json
from experiments.storage import require_external_output, require_report_output

CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_repair_eight_v1.yaml'


def settings():
    c = yaml.safe_load(CONFIG.read_text())
    if (c['epochs'] != 100 or c['seeds'] != [666, 667, 668] or
        c['methods'] != ['dml_ds', 'dml_ds_at'] or c['new_ce_or_ds_only_jobs'] != 0 or
        c['cpu_threads'] != 1 or c['dataloader_workers'] != 0):
        raise ValueError('Only the authorized 100-epoch, three-seed DML-DS/AT search is allowed')
    expected = {('cbramod_ifnet','BNCI2014001'), ('cbramod_ifnet','BNCI2014004'),
                ('mirepnet_adfcnn','BNCI2014004'), ('neurogpt_ifnet','BNCI2014004'),
                ('neurogpt_ifnet','AlexMI')}
    if len(c['cases']) != 5 or {(x['pair'], x['dataset']) for x in c['cases']} != expected:
        raise ValueError('Unexpected repair scope')
    for stage in ('D', 'B'):
        if list(c[stage]) != [stage + str(i) for i in range(5)]:
            raise ValueError('Exactly five candidates per stage are required')
    return c


def roots(c):
    return require_external_output(c['output_root']), require_report_output(ROOT / c['report_root'] / 'manifest_D.json').parent


def fingerprint():
    from experiments.bidir.nine_tuning_protocol import fingerprint as native
    from experiments.bidir.budget100 import runtime_fingerprint
    _, files = native(); files.update(runtime_fingerprint()[1])
    for path in (CONFIG, Path(__file__), ROOT/'experiments/bidir/run_repair_eight.py',
                 ROOT/'experiments/bidir/repair_eight_losses.py', ROOT/'collab/attention_transfer_all.py',
                 ROOT/'collab/cross_domain_features.py', ROOT/'experiments/bidir/run_tuned_at.py'):
        files[str(path.relative_to(ROOT))] = sha(path)
    return digest(files), files


def label(pair):
    names = {'cbramod':'CBraMod','mirepnet':'MIRepNet','neurogpt':'NeuroGPT','ifnet':'IFNet','adfcnn':'ADFCNN'}
    return '-'.join(names[x] for x in pair.split('_'))


def defaults(p, method):
    p = copy.deepcopy(p)
    p['training_implementation']='repair_legacy' if p['training_implementation'] in ('pair','attention_all','repair_legacy') else 'repair_native'
    p.update(method=method, student_aux_weights=[1,1], student_head_lr_multiplier=1.,
             kl_warmup_epochs=0, kl_ramp_epochs=1)
    if method == 'dml_ds_at':
        p.pop('at_weight',None)
        p.update(at_weight_teacher_from_student=1., at_weight_student_from_teacher=1.,
                 at_layer_weights=[1,1,1], at_warmup_epochs=5, at_ramp_epochs=5,
                 at_reduction='weighted_sum_three_levels',at_targets='detached_peer')
    return p


def override(p, changes):
    p = copy.deepcopy(p)
    for k, v in changes.items():
        if k == 'case_specific': continue
        if k == 'student_weight_decay': p['student']['weight_decay'] = v
        else: p[k] = v
    return p


def prepare(c):
    from experiments.bidir import final_dml_config as official
    root, report = roots(c); root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = root/'frozen.json'
    if path.exists():
        f = json.loads(path.read_text())
        if f['config'] != c or f['runtime_sha256'] != fingerprint()[0]:
            raise ValueError('Frozen repair configuration or numerical code changed')
        return f
    document = official.verify_published()
    plan = json.loads((official.REPORT/'reproduction_manifest.json').read_text())
    lookup = {(j['pair'],j['dataset'],j['subject'],j['seed'],j['spec']['method']):j for j in plan['jobs']}
    refs, recipes = {}, {}
    for case in c['cases']:
        key = case['pair'] + ':' + case['dataset']; recipes[key] = document[case['dataset']][label(case['pair'])]
        for s in range(case['subjects']):
            for z in c['seeds']:
                j = lookup[case['pair'],case['dataset'],s,z,'dml_ds']
                at = lookup[case['pair'],case['dataset'],s,z,'dml_ds_at']
                dsref = j['context']['baseline']; atpath = (Path(at['output'])/'evaluation.json') if official.completion(at) else Path(at['context']['reference_evaluation'])
                refs[f'{key}:{s}:{z}'] = dict(source_identity=j['context']['source_identity'],
                    baseline=dsref, at_reference=dict(evaluation=str(atpath),evaluation_sha256=sha(atpath),
                        predictions_sha256=sha(atpath.with_name('predictions.npz'))), legacy_AT_job=j['context']['legacy_AT_job'])
    runtime, files = fingerprint()
    f = dict(config=c,runtime_sha256=runtime,code_sha256=files,weights=plan['weights'],
             recipes=recipes,references=refs,source_parameter_yaml_sha256=sha(official.CONFIG))
    write_json(path,f); return f


def job(c, f, case, subject, seed, stage, profile, p, phase='search', selection_hash=None):
    if p['method'] not in c['methods']: raise ValueError('No CE or DS-only jobs may be constructed')
    if p['alpha_student'] <= 0 or min(p['lambda_student_from_teacher'],p['lambda_teacher_from_student']) <= 0:
        raise ValueError('All candidates retain full DML-DS')
    s = dict(experiment=c['experiment_id'],frozen_hash=digest(f),pair=case['pair'],dataset=case['dataset'],
             subject=subject,seed=seed,stage=stage,profile=profile,phase=phase,epochs=100,
             method=p['method'],parameters=p,selection_hash=selection_hash)
    s['id'] = digest(s); return s


def make_jobs(c, f, stage, selection=None):
    result = []
    for subject in range(12):
        for seed in c['seeds']:
            for i in range(5):
                for case in c['cases']:
                    if stage not in case['stages'] or subject >= case['subjects']: continue
                    key=case['pair']+':'+case['dataset']; method='dml_ds' if stage=='D' else 'dml_ds_at'
                    base=defaults(f['recipes'][key][method],method)
                    if stage=='B' and 'D' in case['stages']:
                        base=copy.deepcopy(selection['selected'][key]['parameters']);base.update(method='dml_ds_at',
                            at_weight_teacher_from_student=1.,at_weight_student_from_teacher=1.,
                            at_layer_weights=[1,1,1],at_warmup_epochs=5,at_ramp_epochs=5,
                            at_reduction='weighted_sum_three_levels',at_targets='detached_peer')
                    profile=stage+str(i);changes=case['D4'] if profile=='D4' else c[stage][profile]
                    result.append(job(c,f,case,subject,seed,stage,profile,override(base,changes),
                                      selection_hash=digest(selection) if selection else None))
    if len(result)!=525: raise ValueError('Expected 525 complete search units per stage')
    return result


def folder(root, s): return Path(root)/s['phase']/s['id']


def complete(root, s):
    out=folder(root,s); marker=out/'completion.json'
    if not marker.exists(): return False
    d=json.loads(marker.read_text())
    if d!=dict(job_id=s['id'],evaluation_sha256=sha(out/'evaluation.json'),predictions_sha256=sha(out/'predictions.npz')):
        raise ValueError('Repair completion identity changed')
    r=json.loads((out/'evaluation.json').read_text())
    if r['job']!=s or r['epochs']!=100 or r['evaluation_scope']!=('validation' if s['phase']=='search' else 'test'):
        raise ValueError('Repair result has a different protocol or incomplete budget')
    return True


def select(c, root, jobs, stage):
    chosen, scores = {}, {}
    for case in c['cases']:
        if stage not in case['stages']: continue
        key=case['pair']+':'+case['dataset']; values={}; params={}
        for i in range(5):
            profile=stage+str(i); cohort=[s for s in jobs if (s['pair'],s['dataset'],s['profile'])==(case['pair'],case['dataset'],profile)]
            expected={(u,z) for u in range(case['subjects']) for z in c['seeds']}
            if len(cohort)!=len(expected) or {(s['subject'],s['seed']) for s in cohort}!=expected:
                raise ValueError('Missing or duplicate validation subject/seed')
            exact={}
            for s in cohort:
                if s['phase']!='search' or not complete(root,s): raise ValueError('Selection requires complete validation only')
                with np.load(folder(root,s)/'predictions.npz',allow_pickle=False) as p:
                    y=p['y'];pred=p[s['pair'].split('_')[1]];exact[s['subject'],s['seed']]=Fraction(int((y==pred).sum())*100,len(y))
            value=mean(mean(exact[u,z] for u in range(case['subjects'])) for z in c['seeds'])
            values[profile]=value;params[profile]=cohort[0]['parameters']
        winner=max(values,key=values.get)
        chosen[key]=dict(profile=winner,parameters=params[winner])
        scores[key]={p:dict(accuracy_percent=float(v),numerator=v.numerator,denominator=v.denominator) for p,v in values.items()}
    return dict(stage=stage,metric=c['selection_metric'],selected=chosen,scores=scores,test_data_used=False,tie_break='current_candidate_first')


def final_jobs(c,f,d,b):
    jobs=[];lock=digest(dict(D=d,B=b))
    for case in c['cases']:
        key=case['pair']+':'+case['dataset']
        candidates=[]
        if 'D' in case['stages']: candidates.append(('D',d['selected'][key]))
        if 'B' in case['stages']: candidates.append(('B',b['selected'][key]))
        elif 'D' in case['stages']:
            p=copy.deepcopy(d['selected'][key]['parameters']);p.update(method='dml_ds_at',
                at_weight_teacher_from_student=1.,at_weight_student_from_teacher=1.,at_layer_weights=[1,1,1],at_warmup_epochs=5,at_ramp_epochs=5,
                at_reduction='weighted_sum_three_levels',at_targets='detached_peer')
            candidates.append(('B',dict(profile='B0_consistency',parameters=p)))
        for stage,chosen in candidates:
            for u in range(case['subjects']):
                for z in c['seeds']:
                    jobs.append(job(c,f,case,u,z,stage,chosen['profile'],chosen['parameters'],'final',lock))
    if len(jobs)!=237: raise ValueError('Expected at most 237 final matched-method refits')
    return jobs
