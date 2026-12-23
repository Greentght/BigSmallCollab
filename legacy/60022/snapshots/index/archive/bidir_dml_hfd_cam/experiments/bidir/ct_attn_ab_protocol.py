"""Frozen three-cell attention experiment, baseline audit and completion gates."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import all45_nocam_vs_kd_protocol as old
from experiments.bidir.all45_nocam_vs_kd_protocol import read, ref_key, prediction, metrics, source_record, verify_record, frozen_hash, THREAD_KEYS, DIAGNOSTIC_EPOCHS
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT/'bidir/ct_attn_ab_v1')
REPORT = require_report_output(REPORTS_ROOT/'ct_attn_ab_100_v1/summary.json').parent
PARAMETERS = f.ROOT/'configs/methods/ct_attn_ab.yaml'
CASES = (('cbramod_ifnet','BNCI2014001'), ('cbramod_eegnet','BNCI2014001'), ('cbramod_eegnet','BNCI2014004'))
SEEDS = (666,667,668)
ARMS = ('route_a_real','route_b_real','route_a_uniform','route_a_shuffled','route_b_uniform','route_b_shuffled')
CODE = ('collab/ct_attn_kd.py','configs/methods/ct_attn_ab.yaml','experiments/bidir/ct_attn_ab_protocol.py','experiments/bidir/run_ct_attn_ab.py','experiments/bidir/queue_ct_attn_ab.py','experiments/bidir/report_ct_attn_ab.py','tests/test_ct_attn_ab.py')
DECISION = ('Prespecified, no tuning on outer tests. Signed static weights test cancellation capacity; dynamic gate plus joint KL test input-dependent teacher-map transfer. '
            'Real must exceed both uniform and shuffled controls, and relevant frozen CE/no_cam baselines, in paired subject accuracy after seed averaging (unadjusted t 95% lower CI >0) to support retention. '
            'Upper CI <0 supports removal for that comparison; other cases remain inconclusive. Three post-hoc-selected litmus cells and multiple endpoints limit generalization. '
            'Dynamic route changes capacity and joint loss together: no attribution to either alone; extra-head and loss-scale explanations remain. No temporal-localization claim.')


def job(pair, dataset, arm, subject, seed, parity=False):
    if ((pair,dataset) not in CASES or arm not in ARMS or subject not in range(9) or seed not in SEEDS
            or (parity and (subject,seed,arm) not in ((0,666,'route_a_real'),(0,666,'route_b_real')))):
        raise ValueError('Outside authorized three-cell grid')
    return dict(pair=pair,dataset=dataset,arm=arm,subject=subject,seed=seed,parity=parity)


def all_jobs():
    # All 162 real jobs precede every control, across all three cells.
    return [job(pair,ds,arm,s,z) for arms in (ARMS[:2],ARMS[2:])
            for pair,ds in CASES for s in range(9) for z in SEEDS for arm in arms]


def parity_jobs():
    return [job(pair,ds,arm,0,666,True) for pair,ds in CASES for arm in ARMS[:2]]


def folder(spec):
    return ROOT/('parity' if spec['parity'] else 'runs')/spec['pair']/spec['dataset']/spec['arm']/f's{spec["subject"]}_seed{spec["seed"]}'


def entry_for(frozen,spec):
    return frozen['parameters'][spec['dataset']][spec['pair']][spec['arm']]


def expected_module(frozen,spec):
    result = dict(entry_for(frozen,spec)['module'])
    if spec['parity']:
        result['kd_weight'] = 0.
    return result


def parameter_entries(anchor):
    result = {}
    for pair,ds in CASES:
        base = anchor['parameters'][ds][pair]['wcc_no_cam_folded']
        for arm in ARMS:
            route,mode = arm.split('_')[1:]
            module = dict(base['module'],route=route,target_mode=mode,joint_ct_weight=.5 if route=='b' else 0.)
            module.update(receiver='factorized_ct_attn_folded' if route=='a' else 'dynamic_ct_attn_kd')
            result.setdefault(ds,{}).setdefault(pair,{})[arm] = dict(teacher=deepcopy(base['teacher']),student=deepcopy(base['student']),epochs=100,seeds=list(SEEDS),module=module)
    return result


def prepare():
    anchor = read(old.ROOT/'frozen.json')
    old.verify_frozen(anchor)
    params = f.parameter_yaml(PARAMETERS)
    if params != parameter_entries(anchor):
        raise ValueError('Independent fixed entries differ from frozen native CE recipes')
    refs = {}
    for pair,ds in CASES:
        for s in range(9):
            for z in SEEDS:
                key = ref_key(pair,ds,s,z)
                ce = deepcopy(anchor['references'][key]['ce'])
                for n,ref in ce.items():
                    verify_record(ref)
                    u,y,pred = prediction(ref['path'],n)
                    if len(set(u)) != len(u) or f.uid_hash(list(u)) != ref['identity']['test_uid_sha256']:
                        raise ValueError('Frozen CE ordered UID identity differs')
                records = {}
                for arm in old.ARMS:
                    spec = old.job(pair,ds,arm,s,z)
                    if not old.validate_job(anchor,spec):
                        raise ValueError('Missing frozen baseline: '+str(spec))
                    reused = old.reuse_record(anchor,spec)
                    path = Path(reused['path']) if reused else old.folder(spec)/'evaluation.json'
                    doc = verify_record(source_record(path))
                    student = pair.split('_')[1]
                    endpoint = student
                    if arm != 'direct_fc_kd_gated':
                        endpoint += '_reparam' if reused and arm=='wcc_no_cam_folded' else '_folded'
                    with np.load(path.with_name('predictions.npz'),allow_pickle=False) as data:
                        if endpoint not in data.files:
                            raise ValueError('Missing exact retained inference endpoint')
                    for name in pair.split('_'):
                        a,b,pred = prediction(path,name)
                        u,y,baseline = prediction(ce[name]['path'],name)
                        if (not np.array_equal(a,u) or not np.array_equal(b,y)
                                or doc['identity']['parameters'][name] != ce[name]['parameters']):
                            raise ValueError('Baseline recipe or ordered trials mismatch')
                        if name=='cbramod' and not np.array_equal(pred,baseline):
                            raise ValueError('Baseline teacher left CE')
                    records[arm] = dict(source_record(path),endpoint=endpoint,identity_sha256=f.digest(doc['identity']))
                refs[key] = dict(ce=ce,baselines=records)
    # Native dependencies match immutable all45 source; dispatch-only amendments
    # are deliberately excluded from the new training dependency list.
    deps = {r for r in anchor['code_sha256'] if 'all45' not in r and not r.startswith('tests/')}
    for r in deps:
        if f.sha(f.ROOT/r) != anchor['code_sha256'][r]:
            raise ValueError('Native dependency differs: '+r)
    deps.update(CODE)
    frozen = dict(parameters=params,protocol=anchor['protocol'],references=refs,weights=anchor['weights'],
                  code_sha256={r:f.sha(f.ROOT/r) for r in sorted(deps)},parameters_sha256=f.sha(PARAMETERS),
                  ce_registry_sha256=anchor['ce_registry_sha256'],anchor_sha256=f.sha(old.ROOT/'frozen.json'),
                  total_jobs=486,parity_jobs=6,decision=DECISION)
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'frozen.json').exists() and read(ROOT/'frozen.json') != frozen:
        raise ValueError('Frozen attention experiment changed')
    verify_frozen(frozen)
    f.write_json(ROOT/'frozen.json',frozen)
    f.write_json(ROOT/'manifest.json',dict(jobs=all_jobs(),parity_jobs=parity_jobs(),total=486,priority1=162,priority2=324,frozen_sha256=frozen_hash(frozen)))
    return frozen


def verify_frozen(frozen):
    for r,sha in frozen['code_sha256'].items():
        if f.sha(f.ROOT/r) != sha:
            raise ValueError('Frozen attention dependency changed: '+r)
    if f.sha(old.ROOT/'frozen.json') != frozen['anchor_sha256'] or f.sha(old.REGISTRY) != frozen['ce_registry_sha256']:
        raise ValueError('Frozen baseline manifest/registry changed')
    for rec in frozen['weights'].values():
        st = Path(rec['path']).stat()
        if (st.st_size,st.st_mtime_ns) != (rec['bytes'],rec['mtime_ns']):
            raise ValueError('Official weights changed')


def validate_result(frozen,spec):
    if spec != job(**spec):
        raise ValueError('Invalid job')
    path = folder(spec)/'evaluation.json'
    doc = read(path); ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test'
            or doc['module'] != expected_module(frozen,spec) or ident['module'] != doc['module']
            or ident['frozen_sha256'] != frozen_hash(frozen) or ident['protocol'] != frozen['protocol']
            or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_ct_attn_ab.py']
            or (ident['CPU_threads'],ident['interop_threads'],ident['dataloader_workers']) != (1,1,0)
            or ident['effective_nice'] != 10 or ident['environment'] != dict(torch='2.1.0+cu118',cuda='11.8')
            or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS)):
        raise ValueError('Run identity/resources differ')
    refs = frozen['references'][ref_key(spec['pair'],spec['dataset'],spec['subject'],spec['seed'])]['ce']
    for i,name in enumerate(spec['pair'].split('_')):
        ref = refs[name]; verify_record(ref)
        if ident['parameters'][name] != ref['parameters']:
            raise ValueError('Native CE parameters differ')
        for k in ('source_manifest_sha256','train_uid_sha256','test_uid_sha256'):
            if ident[k] != ref['identity'][k]:
                raise ValueError('Broadband source/split differs')
        validate_initial_trace(ident['initial'][name],name,ref)
        u,y,pred = prediction(path,name); a,b,base = prediction(ref['path'],name)
        if not np.array_equal(u,a) or not np.array_equal(y,b) or len(set(u)) != len(u):
            raise ValueError('Ordered test trials/labels differ')
        measured = metrics(y,pred); differing = int(np.count_nonzero(pred != base))
        if ({k:doc['models'][name][k] for k in measured} != measured
                or doc['verification'][name] != dict(differing_predictions_vs_ce=differing,delta_vs_ce=measured['accuracy']-metrics(y,base)['accuracy'])):
            raise ValueError('Metric/parity evidence differs')
        if (i==0 or spec['parity']) and differing:
            raise ValueError('Teacher or zero-KD student left exact frozen CE')
    s = spec['pair'].split('_')[1]
    with np.load(path.with_name('predictions.npz'),allow_pickle=False) as z:
        for suffix in ('aux','avg_head') + (('folded',) if doc['module']['route']=='a' else ()):
            if metrics(z['y'],z[s+'_'+suffix]) != doc['models'][s][suffix]:
                raise ValueError('Inference endpoint metric differs')
        if float((z[s]==z[s+'_aux']).mean()*100) != doc['models'][s]['agree']:
            raise ValueError('Main/aux agreement differs')
        if doc['module']['route']=='a' and not np.array_equal(z[s+'_folded'],z[s+'_avg_head']):
            raise ValueError('Folded/average predictions differ')
    a = doc['architecture']
    if not a['rng_unchanged_by_head_initialization'] or a['main_extra_parameters'] != 0 or a['main_extra_inference_flops'] != 0:
        raise ValueError('Head RNG or native inference cost differs')
    if doc['module']['route']=='a':
        r = doc['reparameterization']
        if (r['alpha'] != .5 or not 0 <= r['max_abs_logit_diff'] < 1e-4 or r['differing_predictions'] != 0
                or r['extra_parameters'] != 0 or r['extra_inference_flops'] != 0 or r['hooks'] != 0
                or r['native_parameters'] != r['folded_parameters'] or not r['native_module_types_preserved']):
            raise ValueError('Literal static folding failed')
        if doc['temporal_statistics'] is None:
            raise ValueError('Missing signed temporal-weight statistics')
    if [d['epoch'] for d in doc['diagnostics']] != list(DIAGNOSTIC_EPOCHS):
        raise ValueError('Calibration diagnostics incomplete')
    return doc


def validate_job(frozen,spec):
    path = folder(spec)/'evaluation.json'; done = path.with_name('completion.json')
    if not done.exists():
        if path.exists():
            raise ValueError('Evaluation without completion: '+str(path))
        return False
    if read(done) != dict(evaluation_sha256=f.sha(path),predictions_sha256=f.sha(path.with_name('predictions.npz')),job=spec):
        raise ValueError('Completion hash differs')
    validate_result(frozen,spec)
    path.with_name('training_state.pt').unlink(missing_ok=True)
    return True
