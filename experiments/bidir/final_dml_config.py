"""One parameter-only publication for final DML-DS and AT training and reporting."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT,digest,sha,write_json
from experiments.bidir import dml_parameter_catalog as registry
from experiments.bidir.locked_dml_results import locked_sources,matched_at_version
from experiments.storage import REPORTS_ROOT,require_report_output,require_external_output

CONFIG=ROOT/'configs/experiments/fewshot_dml_ds_final.yaml'
REPORT=REPORTS_ROOT/'dml_ds_final_yaml_fewshot_100_v1'
OUTPUT=Path('/data1/llx/BigSmallcollab/results/bidir/dml_ds_final_yaml_fewshot_100_v1')
FROZEN_RECIPES=REPORT/'fixed_method_recipes.json'
SUBJECTS={'BNCI2014004':9,'BNCI2014001':9,'BNCI2014001-4':9,'BNCI2015001':12,'AlexMI':8}
METHODS=('dml_ds','dml_ds_at')
KERNELS={'pair','mirepnet','dcm_one','dcm_all','native','attention_all','native_at','repair_native','repair_legacy'}


def fingerprint():
    from experiments.bidir.budget100 import runtime_fingerprint
    from experiments.bidir.nine_tuning_protocol import fingerprint as native
    _,files=runtime_fingerprint();files.update(native()[1])
    for path in [Path(__file__),ROOT/'experiments/bidir/final_dml_reproduce.py',ROOT/'collab/attention_transfer_all.py',
                 ROOT/'experiments/bidir/run_repair_eight.py',ROOT/'experiments/bidir/repair_eight_losses.py',
                 ROOT/'experiments/bidir/repair_eight_protocol.py']:
        files[str(path.relative_to(ROOT))]=sha(path)
    return digest(files),files


def kernel_for(path):
    d=json.loads(Path(path).read_text());i=d['identity']
    if 'job' in d:return 'native'
    if i.get('kind')=='dml_ds':return 'mirepnet'
    files=i.get('code_sha256',{})
    if 'experiments/bidir/run_dcm_fewshot_all.py' in files:return 'dcm_all'
    if 'experiments/bidir/run_dcm_fewshot.py' in files:return 'dcm_one'
    if 'experiments/bidir/run_dml_ds_fewshot_pairs.py' in files:return 'pair'
    raise ValueError('Unrecognized numerical training implementation')


def validate(document):
    def walk(value):
        if isinstance(value,dict):
            for key,child in value.items():
                if any(word in str(key).lower() for word in registry.BANNED):raise ValueError('Scores are forbidden in the final parameter YAML')
                walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    walk(document)
    if list(document)!=list(SUBJECTS):raise ValueError('Expected all five datasets')
    for dataset,pairs in document.items():
        if len(pairs)!=9:raise ValueError('Expected all nine teacher/student pairs')
        for pair,methods in pairs.items():
            if set(methods)!=set(METHODS):raise ValueError('Both final methods must be explicit')
            for method,p in methods.items():
                if (p['dataset']!=dataset or p['model_name']!=pair or p['method']!=method or
                    p['epochs']!=100 or p['seeds']!=[666,667,668] or p['task_mode']!='Fewshot' or
                    p['train_percentage']!=.3 or p['test_percentage']!=.7 or p['cpu_threads']!=1 or p['dataloader_workers']!=0):
                    raise ValueError('Final few-shot protocol differs')
                if p['training_implementation'] not in KERNELS:raise ValueError('Unknown numerical implementation')
                if any(key in p for key in ('parameter_profile','parameter_origin','parameter_status')):
                    raise ValueError('Search history belongs in provenance, not the final recipe')
                for role in ('teacher','student'):
                    t=p[role]
                    if t['epochs']!=100 or t['batch_size']!=p['batch_size'] or t['lr']<=0 or t['weight_decay']<0:
                        raise ValueError('Invalid optimizer or training budget')
                if not p['use_lr_scheduler'] or p['lr_scheduler']!='epoch_cosine' or p['clip_grad_norm']!=1:
                    raise ValueError('Unsupported scheduler or clipping policy')
                repair=p['training_implementation'].startswith('repair_')
                if repair:
                    if (len(p['student_aux_weights'])!=2 or min(p['student_aux_weights'])<=0 or
                        p['student_head_lr_multiplier']<=0 or p['kl_warmup_epochs']<0 or p['kl_ramp_epochs']<1):
                        raise ValueError('Invalid repaired DS or KL schedule')
                    if method=='dml_ds_at' and (min(p['at_weight_teacher_from_student'],p['at_weight_student_from_teacher'])<=0 or
                        len(p['at_layer_weights'])!=3 or min(p['at_layer_weights'])<0 or sum(p['at_layer_weights'])!=3 or
                        p['at_warmup_epochs']<0 or p['at_ramp_epochs']<1):raise ValueError('Invalid repaired AT settings')
                if method=='dml_ds_at' and not repair and (p['at_weight'],p['at_warmup_epochs'],p['at_ramp_epochs'])!=(1.,5,5):
                    raise ValueError('Unexpected fixed AT recipe')
            # Each method owns its recipe. Cross-method optimizer equality is
            # not required; the exact entry hash is checked at train/report time.


def load(path=CONFIG):
    result=yaml.safe_load(Path(path).read_text());validate(result);return result


def build():
    selected=locked_sources(SUBJECTS,[666,667,668]);document={d:{} for d in SUBJECTS}
    for (pair,dataset),recipe in selected.items():
        p=copy.deepcopy(recipe['parameters'])
        for key in ('parameter_profile','parameter_origin','parameter_status','search_config','current_parameters'):p.pop(key,None)
        kind=p.get('training_implementation','')
        if not kind.startswith('repair_'):kind=kernel_for(next(iter(recipe['sources'].values()))['path'])
        p.update(method='dml_ds',training_implementation=kind,
                 source_data=f"/data1/llx/{'BNCI2014001' if dataset=='BNCI2014001-4' else dataset}/wide_fre_band/",
                 final_epoch_selection='fixed_terminal_epoch',gradient_probe_epochs=[1,10,50,100])
        at=copy.deepcopy(p);at.update(method='dml_ds_at',training_implementation='native_at' if p['training_implementation']=='native' else 'attention_all',
            at_weight=1.,at_warmup_epochs=5,at_ramp_epochs=5,at_reduction='sum_three_levels',at_targets='detached_peer')
        if 'at_parameters' in recipe:at=copy.deepcopy(recipe['at_parameters'])
        document[dataset][p['model_name']]={'dml_ds':p,'dml_ds_at':at}
    validate(document)
    return document,selected


def publish(accept_selected=False):
    document,selected=build()
    if CONFIG.exists() and load()!=document and not accept_selected:
        write_json(require_report_output(REPORT/'parameter_change_proposal.json'),dict(
            current_config_sha256=sha(CONFIG),proposed_parameters=document,
            action='Explicit user acceptance is required before replacing a fixed recipe.'))
        raise ValueError('Fixed method parameters cannot be automatically replaced; proposal saved in results/')
    text='# Final parameter-only recipes. Train and report from this file; history stays in results/.\n'+yaml.safe_dump(document,sort_keys=False,allow_unicode=True)
    temp=CONFIG.with_name('.final_dml_parameters.tmp.yaml');temp.write_text(text);temp.replace(CONFIG)
    provenance={dataset:{label:{m:digest(p) for m,p in methods.items()} for label,methods in pairs.items()} for dataset,pairs in document.items()}
    write_json(require_report_output(REPORT/'parameter_publication.json'),dict(config=str(CONFIG),config_sha256=sha(CONFIG),entries=provenance,
        source_registry_sha256=sha(registry.CATALOG),contains_scores=False))
    freeze_recipes(document,selected,replace=accept_selected)
    return document,selected


def verify_published():
    actual=load()
    if not FROZEN_RECIPES.exists():
        expected,selected=build()
        if actual!=expected:raise ValueError('Cannot bind unmatched historical results to the fixed YAML')
        freeze_recipes(actual,selected)
    frozen=json.loads(FROZEN_RECIPES.read_text())
    if digest(actual)!=frozen['parameter_sha256']:
        raise ValueError('Fixed method YAML changed; explicit acceptance and a new immutable plan are required')
    return actual


def freeze_recipes(document,selected,replace=False):
    """Pin current accepted sources; later searches cannot rewrite them."""
    rows=[]
    for (pair,dataset),recipe in selected.items():
        value=copy.deepcopy(recipe)
        value['sources']=[dict(subject=s,seed=z,**ref) for (s,z),ref in recipe['sources'].items()]
        if 'at_sources' in recipe:
            value['at_sources']=[dict(subject=s,seed=z,**ref) for (s,z),ref in recipe['at_sources'].items()]
        rows.append(dict(pair=pair,dataset=dataset,recipe=value))
    doc=dict(parameter_sha256=digest(document),config=str(CONFIG),recipes=rows)
    if FROZEN_RECIPES.exists() and not replace:
        if json.loads(FROZEN_RECIPES.read_text())['parameter_sha256']!=doc['parameter_sha256']:
            raise ValueError('Cannot replace a fixed parameter binding automatically')
        return
    write_json(require_report_output(REPORT/'parameter_versions'/f'{doc["parameter_sha256"]}.json'),doc)
    write_json(require_report_output(FROZEN_RECIPES),doc)


def fixed_sources():
    verify_published()
    doc=json.loads(FROZEN_RECIPES.read_text());result={}
    for row in doc['recipes']:
        recipe=row['recipe']
        for field in ('sources','at_sources'):
            if field in recipe:
                recipe[field]={(r['subject'],r['seed']):{k:v for k,v in r.items() if k not in ('subject','seed')}
                               for r in recipe[field]}
                if any(sha(r['path'])!=r['sha256'] for r in recipe[field].values()):
                    raise ValueError('Frozen historical evaluation changed')
        result[row['pair'],row['dataset']]=recipe
    return result


def runtime(p,pair,subject,seed):
    """All numerical optimizer/loss/batch values come from the selected final YAML entry."""
    big,small=pair.split('_');teacher=p['teacher'];student=p['student']
    bt=dict(optimizer=teacher['optimizer_type'],lr=teacher['lr'],weight_decay=teacher['weight_decay'],batch_size=p['batch_size'])
    st=dict(optimizer=student['optimizer_type'],lr=student['lr'],weight_decay=student['weight_decay'])
    cfg=dict(experiment_id='dml_ds_final_yaml_fewshot_100_v1',epochs=p['epochs'],seeds=p['seeds'],
        calibration_fraction=p['train_percentage'],test_fraction=p['test_percentage'],inner_validation_fraction=.2,inner_seed_offset=81013,
        teacher_training={big:bt},student_training={small:st},gradient_probe_epochs=p['gradient_probe_epochs'],checkpoint_interval=5,
        at_weight=p.get('at_weight',0),warmup_epochs=p.get('at_warmup_epochs',0),ramp_epochs=p.get('at_ramp_epochs',5),
        mirepnet_input='8_30_calibration_EA',
        datasets=SUBJECTS,alpha=p['alpha_student'],temperature=p['temperature'],**{'lambda':p['lambda_student_from_teacher']})
    spec=dict(experiment=cfg['experiment_id'],pair=pair,dataset=p['dataset'],subject=subject,seed=seed,epochs=p['epochs'],phase='final',
        profile='final_yaml',alpha_big=p['alpha_teacher'],alpha=p['alpha_student'],weight_big=p['lambda_teacher_from_student'],
        weight=p['lambda_student_from_teacher'],temperature=p['temperature'],batch_size=p['batch_size'],
        student_lr=student['lr'],student_weight_decay=student['weight_decay'],student_wd_scale=1.,
        teacher_lr=teacher['lr'],teacher_weight_decay=teacher['weight_decay'],at_weight=p.get('at_weight',0),
        canonical_parameter_sha256=digest(p),method=p['method'])
    if p['training_implementation'].startswith('repair_'):
        extra={k:p[k] for k in ('student_aux_weights','student_head_lr_multiplier','kl_warmup_epochs','kl_ramp_epochs')}
        if p['method']=='dml_ds_at':
            extra.update({k:p[k] for k in ('at_weight_teacher_from_student','at_weight_student_from_teacher','at_layer_weights')})
        cfg.update(extra);spec.update(extra)
        cfg['at_weight']=spec['at_weight']=1. if p['method']=='dml_ds_at' else 0.
    return cfg,spec


def retained_reference(prior,parameters,baseline_sha):
    """Carry verified references across successive manifest/code refreshes."""
    if not prior or prior['parameters']!=parameters or prior['context']['baseline']['evaluation_sha256']!=baseline_sha:
        return None
    if completion(prior):return str(Path(prior['output'])/'evaluation.json')
    context=prior['context'];value=context.get('reference_evaluation')
    if not value:return None
    path=Path(value);marker=path.with_name('canonical_completion.json')
    expected=context.get('reference_evaluation_sha256');pred=context.get('reference_predictions_sha256')
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['parameter_sha256']!=digest(parameters):raise ValueError('Retained parameter reference changed')
        expected=saved['evaluation_sha256'];pred=saved['predictions_sha256']
    if expected is None or pred is None:return None
    if sha(path)!=expected or sha(path.with_name('predictions.npz'))!=pred:raise ValueError('Retained prediction reference changed')
    return str(path)


def canonical_references():
    """Recover completed identities even when an older controller lost a manifest link."""
    result={}
    for method in METHODS:
        for marker in sorted((OUTPUT/method).glob('*/canonical_completion.json')):
            job=json.loads(marker.with_name('job.json').read_text())
            if job['spec']['method']!=method or not completion(job):raise ValueError('Invalid canonical reference')
            key=(job['pair'],job['dataset'],job['subject'],job['seed'],method,
                 digest(job['parameters']),job['context']['baseline']['evaluation_sha256'])
            # Fixed ID order is independent of test accuracy.
            result.setdefault(key,str(marker.with_name('evaluation.json')))
    return result


def prepare(publish_parameters=False):
    from experiments.bidir import at_all_protocol as full,tuned_at_protocol as tuned
    parameters,selected=publish() if publish_parameters else (verify_published(),fixed_sources())
    _,report=full.roots(full.settings());base_jobs=json.loads((report/'manifest.json').read_text())['jobs']
    tr,tp=tuned.roots(tuned.settings());tjobs=json.loads((tp/'manifest.json').read_text())['jobs']
    tlookup={(s['pair'],s['dataset'],s['subject'],s['seed']):s for s in tjobs}
    weights=json.loads((full.roots(full.settings())[0]/'frozen.json').read_text())['weights'];jobs=[];runtime_hash,files=fingerprint()
    previous_path=REPORT/'reproduction_manifest.json'
    previous=json.loads(previous_path.read_text())['jobs'] if previous_path.exists() else []
    previous={(j['pair'],j['dataset'],j['subject'],j['seed'],j['spec']['method']):j for j in previous}
    canonical=canonical_references()
    for old in base_jobs:
        pair,dataset=old['pair'],old['dataset'];recipe=selected[pair,dataset];ref=recipe['sources'][old['subject'],old['seed']]
        baseline=json.loads(Path(ref['path']).read_text());i=baseline['identity'];big,small=pair.split('_')
        label=registry.NAMES[big]+'-'+registry.NAMES[small]
        tjob=tlookup.get((pair,dataset,old['subject'],old['seed']))
        at_kind=matched_at_version(ref['path'],ref['sha256'],old,tjob);at_reference=None
        if at_kind=='fixed':
            if not full.complete(old):raise ValueError('Fixed AT reference incomplete')
            at_reference=str(full.result_path(old))
        elif at_kind=='tuned':
            if not tuned.complete(tr,tjob):raise ValueError('Tuned AT reference incomplete')
            at_reference=str(tuned.result_path(tr,tjob))
        if 'at_sources' in recipe:at_reference=recipe['at_sources'][old['subject'],old['seed']]['path']
        paths=[s for s in i.get('code_sha256',{}) if s.startswith('configs/experiments/') and 'loso/' not in s]
        for method in METHODS:
            p=parameters[dataset][label][method];cfg,spec=runtime(p,pair,old['subject'],old['seed'])
            prior=previous.get((pair,dataset,old['subject'],old['seed'],method))
            retained=retained_reference(prior,p,ref['sha256'])
            if retained is None:
                retained=canonical.get((pair,dataset,old['subject'],old['seed'],method,digest(p),ref['sha256']))
            spec['baseline']=dict(evaluation=ref['path'],evaluation_sha256=ref['sha256'],predictions_sha256=sha(Path(ref['path']).with_name('predictions.npz')))
            spec['runtime_sha256']=runtime_hash;spec['id']=digest(spec)
            context=dict(baseline=spec['baseline'],reference_evaluation=retained or (ref['path'] if method=='dml_ds' else at_reference),
                legacy_AT_job=old,source_config=paths[0] if len(paths)==1 else None,
                source_identity=dict(source_manifest_sha256=i['source_manifest_sha256'],
                    train_uid_sha256=i.get('outer_calibration_uid_sha256',i['train_uid_sha256']),
                    test_uid_sha256=i.get('outer_test_uid_sha256',i.get('test_uid_sha256',i.get('evaluation_uid_sha256')))))
            reference_path=context['reference_evaluation']
            context['reference_evaluation_sha256']=sha(reference_path) if reference_path else None
            context['reference_predictions_sha256']=sha(Path(reference_path).with_name('predictions.npz')) if reference_path else None
            jobs.append(dict(id=spec['id'],pair=pair,dataset=dataset,subject=old['subject'],seed=old['seed'],
                spec=spec,parameters=p,runtime_config=cfg,context=context,
                output=str(OUTPUT/method/spec['id'])))
    root=require_external_output(OUTPUT);root.mkdir(parents=True,exist_ok=True)
    manifest=dict(config=str(CONFIG),config_sha256=sha(CONFIG),runtime_sha256=runtime_hash,code_sha256=files,
                  jobs=jobs,weights=weights,epochs=100,seeds=[666,667,668])
    write_json(require_report_output(REPORT/'reproduction_manifest.json'),manifest)
    for job in jobs:
        out=require_external_output(job['output']);out.mkdir(parents=True,exist_ok=True);write_json(out/'job.json',job)
    return manifest


def completion(job):
    out=Path(job['output']);marker=out/'canonical_completion.json'
    if not marker.exists():return False
    d=json.loads(marker.read_text())
    if d!=dict(job_id=job['spec']['id'],parameter_sha256=job['spec']['canonical_parameter_sha256'],
        evaluation_sha256=sha(out/'evaluation.json'),predictions_sha256=sha(out/'predictions.npz')):
        raise ValueError('Final YAML completion identity differs')
    return True
