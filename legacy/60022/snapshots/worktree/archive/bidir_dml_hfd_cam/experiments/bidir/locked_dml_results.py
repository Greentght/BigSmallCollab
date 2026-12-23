"""Resolve registered validation-selected recipes to completed evaluations, never max test scores."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from experiments.bidir import dml_parameter_catalog as catalog
from experiments.bidir.nine_tuning_protocol import digest,sha


def matched_at_version(path,evaluation_sha256,default,tuned=None):
    if str(path)==default['baseline'] and evaluation_sha256==default['baseline_sha256']:
        return 'fixed'
    if tuned and str(path)==tuned['baseline']['evaluation'] and evaluation_sha256==tuned['baseline']['evaluation_sha256']:
        return 'tuned'
    return None


def check_recipe(identity,parameters):
    """Older fixed results are bound by archived hashes; newer results also expose actual optimizers."""
    for role,key in [('teacher','big_training'),('student','small_training')]:
        if key not in identity:continue
        actual=identity[key];expected=parameters[role]
        if actual['optimizer']!=expected['optimizer_type']:raise ValueError('Registered optimizer differs from actual run')
        for field in ('lr','weight_decay'):
            if abs(float(actual[field])-float(expected[field]))>1e-14:
                raise ValueError('Registered training parameter differs: '+field)
    if identity.get('batch_size')!=parameters['batch_size']:raise ValueError('Registered batch differs from actual run')
    losses=identity.get('directional_loss_parameters')
    if losses:
        for actual,expected in [('big_DS','alpha_teacher'),('small_DS','alpha_student'),
                ('big_from_small_KL','lambda_teacher_from_student'),('small_from_big_KL','lambda_student_from_teacher'),
                ('temperature','temperature')]:
            if abs(float(losses[actual])-float(parameters[expected]))>1e-14:
                raise ValueError('Registered objective differs: '+expected)


def locked_sources(subjects,seeds):
    registered=yaml.safe_load(catalog.CATALOG.read_text());catalog.validate(registered)
    rebuilt,audit=catalog.build()
    if rebuilt!=registered:raise ValueError('Registered recipes and completed-result provenance disagree')
    result={}
    for dataset,label,p in catalog.entries(registered):
        if p['parameter_status']!='fixed':raise ValueError('Do not publish an unlocked candidate as a tuned result')
        reverse={v:k for k,v in catalog.NAMES.items()};big=reverse[p['teacher_model_name']];small=reverse[p['student_model_name']]
        pair=big+'_'+small;entry=audit[dataset][label];reference=entry['source'];origin=entry['source_kind']
        if isinstance(reference.get('source_evaluations'),dict):
            paths=reference['source_evaluations']
        elif isinstance(reference.get('evaluation_files_sha256'),dict):
            paths=reference['evaluation_files_sha256']
        elif origin=='first_batch_selected':
            from experiments.bidir.param_batch1_protocol import complete,folder
            root=Path(reference['source_root']);manifest=json.loads((root/'final_manifest.json').read_text())
            selected=[s for s in manifest['jobs'] if (s['pair'],s['dataset'])==(pair,dataset)]
            if any(s['profile']!=p['parameter_profile'] or not complete(root,s) for s in selected):
                raise ValueError('First-batch selection is not a complete locked final cohort')
            paths={str(folder(root,s)/'evaluation.json'):sha(folder(root,s)/'evaluation.json') for s in selected}
            if digest(paths)!=reference['evaluation_files_sha256']:raise ValueError('First-batch preserved source digest differs')
        else:raise ValueError('Unsupported locked recipe provenance: '+origin)
        cohort={}
        for path,expected in paths.items():
            if sha(path)!=expected:raise ValueError('Locked evaluation changed')
            doc=json.loads(Path(path).read_text());identity=doc['identity']
            if doc.get('method',identity.get('condition',identity.get('kind')))!='dml_ds':
                raise ValueError('Registered source is not full DML-DS')
            if doc.get('evaluation_scope','test')!='test':raise ValueError('Validation is not a final result')
            address=doc.get('job',identity)
            if address['dataset']!=dataset or address.get('pair',pair)!=pair:
                raise ValueError('Registered source has a different dataset or model pair')
            check_recipe(identity,p);key=(int(address['subject']),int(address['seed']))
            if key in cohort:raise ValueError('Duplicate locked final subject/seed')
            cohort[key]=dict(path=path,sha256=expected)
        required={(s,z) for s in range(subjects[dataset]) for z in seeds}
        if set(cohort)!=required:raise ValueError('Missing locked final subjects or seeds')
        result[pair,dataset]=dict(parameters=p,origin=origin,profile=p['parameter_profile'],sources=cohort)
    if len(result)!=45:raise ValueError('Expected all 45 registered recipes')
    from experiments.bidir.repair_eight_publish import accepted
    result.update(accepted())
    from experiments.bidir.repair_cv_publish import accepted as cv_accepted
    result.update(cv_accepted())
    return result
