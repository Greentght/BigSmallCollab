"""Frozen 45-cell matrix, audited reuse, and strict ordered prediction gates."""
from __future__ import annotations
import json
from copy import deepcopy
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output

ROOT = require_external_output(RESULTS_ROOT / 'bidir/all45_nocam_vs_kd_v1')
REPORT = require_report_output(REPORTS_ROOT / 'all45_nocam_vs_kd_100_v1/summary.json').parent
PARAMETERS = f.ROOT / 'configs/methods/all45_nocam_vs_kd.yaml'
REGISTRY = REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'
CE_PARAMETERS = f.ROOT / 'configs/experiments/fewshot_ce_fixed.yaml'
TEACHERS = ('cbramod', 'mirepnet', 'neurogpt')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
DATASETS = {'BNCI2014001': 9, 'BNCI2014001-4': 9, 'BNCI2014004': 9, 'BNCI2015001': 12, 'AlexMI': 8}
SEEDS = (666, 667, 668)
ARMS = ('wcc_no_cam_folded', 'aux_fc_kd_folded', 'direct_fc_kd_gated')
CASES = tuple((t+'_'+s, ds) for t in TEACHERS for s in STUDENTS for ds in DATASETS)
REUSE_CASES = (('cbramod_ifnet', 'BNCI2014001'), ('cbramod_eegnet', 'BNCI2014004'), ('mirepnet_eegnet', 'BNCI2014004'))
DIAGNOSTIC_EPOCHS = (1, 10, 20, 50, 100)
THREAD_KEYS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS')
CODE = ('collab/all45_nocam_vs_kd.py', 'experiments/bidir/all45_nocam_vs_kd_protocol.py', 'experiments/bidir/run_all45_nocam_vs_kd.py', 'experiments/bidir/queue_all45_nocam_vs_kd.py', 'experiments/bidir/report_all45_nocam_vs_kd.py', 'tests/test_all45_nocam_vs_kd.py')
DECISION = ('Fixed arms; no test-based tuning. Paired subject deltas average seeds first; unadjusted two-sided t 95% CI. Lower bound >0 supports gain, upper <0 degradation, otherwise inconclusive. No causal claim for temporal localization or teacher superiority; multiplicity unadjusted.')


def read(path):
    return json.loads(Path(path).read_text())


def ref_key(pair, dataset, subject, seed):
    return f'{pair}:{dataset}:{subject}:{seed}'


def metrics(y, pred):
    if len(y) == 0 or np.asarray(y).shape != np.asarray(pred).shape:
        raise ValueError('Nonempty matching labels/predictions required')
    return dict(accuracy=float(np.mean(y == pred)*100), balanced_accuracy=float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)])*100))


def prediction(path, name):
    with np.load(Path(path).with_name('predictions.npz'), allow_pickle=False) as z:
        key = name if name in z.files else ('big' if name in TEACHERS else 'small')
        return z['uids'].astype(str), z['y'], z[key]


def source_record(path):
    path = Path(path)
    return dict(path=str(path), evaluation_sha256=f.sha(path), predictions_sha256=f.sha(path.with_name('predictions.npz')))


def verify_record(record):
    if any(record[k] != v for k,v in source_record(record['path']).items()):
        raise ValueError('Source changed: '+record['path'])
    return read(record['path'])


def job(pair, dataset, arm, subject, seed, parity=False):
    if ((pair, dataset) not in CASES or arm not in ARMS or subject not in range(DATASETS[dataset]) or seed not in SEEDS or (parity and (subject,seed) != (0,666))):
        raise ValueError('Outside authorized 45-cell matrix')
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=parity)


def all_jobs():
    return [job(pair,ds,arm,s,z) for pair,ds in CASES for s in range(DATASETS[ds]) for z in SEEDS for arm in ARMS]


def parity_jobs():
    # One dataset per pair, all three arms. Covers every architecture and dataset.
    representatives = ('BNCI2014001-4','BNCI2014004','AlexMI','BNCI2015001','AlexMI','BNCI2014001','BNCI2014001','BNCI2014001-4','BNCI2014004')
    pairs = [t+'_'+s for t in TEACHERS for s in STUDENTS]
    return [job(pair,ds,arm,0,666,True) for pair,ds in zip(pairs,representatives) for arm in ARMS]


def folder(spec):
    return ROOT / ('parity' if spec['parity'] else 'runs') / spec['pair'] / spec['dataset'] / spec['arm'] / f's{spec["subject"]}_seed{spec["seed"]}'


def entry_for(frozen, spec):
    return frozen['parameters'][spec['dataset']][spec['pair']][spec['arm']]


def expected_module(frozen, spec):
    result = dict(entry_for(frozen,spec)['module'])
    if spec['parity']:
        result['kd_weight'] = 0.
    return result


def parameter_entries(ce):
    result = {}
    for pair,ds in CASES:
        t,s = pair.split('_')
        for arm in ARMS:
            module = dict(kd_weight=.5, warmup_epochs=10, ramp_epochs=10, temperature=4., use_entropy_gate=True)
            if arm != 'direct_fc_kd_gated':
                module.update(aux_ce_weight=0., head_seed_offset=910007, alpha=.5)
            if arm == 'wcc_no_cam_folded':
                module.update(target_steps=4, probe_lr=.001, probe_wd=.01, probe_clip=1., probe_head_seed_offset=920003, probe_scheduler='epoch_cosine')
            result.setdefault(ds,{}).setdefault(pair,{})[arm] = dict(teacher=deepcopy(ce[ds][f.NAMES[t]]), student=deepcopy(ce[ds][f.NAMES[s]]), epochs=100, seeds=list(SEEDS), module=module)
    return result


def _audit_ce(registry, ce):
    if registry['parameter_sha256'] != f.digest(ce):
        raise ValueError('CE registry/parameters differ')
    result = {}
    for rec in registry['records']:
        ds,name,s,z = (rec[k] for k in ('dataset','model','subject','seed'))
        if ds not in DATASETS or name not in TEACHERS+STUDENTS:
            continue
        key = (ds,name,s,z)
        if key in result:
            raise ValueError('Duplicate CE registry record')
        doc = verify_record(rec)
        params = ce[ds][f.NAMES[name]]
        if (rec['parameter_sha256'] != f.digest(params) or params['epochs'] != 100 or params['seeds'] != list(SEEDS) or params['train_percentage'] != .3 or params['test_percentage'] != .7):
            raise ValueError('CE recipe/budget mismatch')
        u,y,pred = prediction(rec['path'],name)
        if len(set(u)) != len(u) or f.uid_hash(list(u)) != doc['identity']['test_uid_sha256']:
            raise ValueError('CE ordered UID identity differs')
        measured = metrics(y,pred)
        reported = doc.get('accuracy_percent', doc.get('big_accuracy' if name in TEACHERS else 'small_accuracy'))
        if isinstance(reported,dict):
            reported = reported[name]
        if measured['accuracy'] != reported:
            raise ValueError('CE accuracy differs from predictions')
        result[key] = dict(rec, parameters=params, identity=doc['identity'])
    expected = {(ds,n,s,z) for ds in DATASETS for n in TEACHERS+STUDENTS for s in range(DATASETS[ds]) for z in SEEDS}
    if set(result) != expected:
        raise ValueError('Missing/extra CE subjects or seeds')
    return result


def _reuse(references, protocol):
    from experiments.bidir import wcc_no_cam_protocol as w
    from experiments.bidir import wcc_no_cam_validation as wv
    from experiments.bidir import aux_fc_kd_folded_protocol as a
    from experiments.bidir import direct_fc_kd_protocol as d
    modules = {'wcc_no_cam_folded': (w,wv,'window_cam_kd'), 'aux_fc_kd_folded': (a,a,'aux_fc_kd_folded_t4'), 'direct_fc_kd_gated': (d,d,'direct_fc_kd_gated')}
    result, evidence = {}, {}
    for arm,(p,validator,old_arm) in modules.items():
        old = read(p.ROOT/'frozen.json')
        evidence[str(p.ROOT/'frozen.json')] = f.sha(p.ROOT/'frozen.json')
        if old['protocol'] != protocol:
            raise ValueError('Historical protocol mismatch')
        for pair,ds in REUSE_CASES:
            for subject in range(DATASETS[ds]):
                for seed in SEEDS:
                    spec = job(pair,ds,arm,subject,seed)
                    old_spec = p.job(pair,ds,old_arm,subject,seed)
                    path = p.folder(old_spec)/'evaluation.json'
                    doc = validator.validate_result(old,old_spec)
                    w.verify_completion(path)
                    if path.with_name('training_state.pt').exists():
                        raise ValueError('Historical completed job retains temporary state')
                    mod = doc['module']
                    if any(mod[k] != v for k,v in dict(kd_weight=.5,temperature=4.,use_entropy_gate=True,warmup_epochs=10,ramp_epochs=10).items()):
                        raise ValueError('Historical module mismatch')
                    if arm == 'wcc_no_cam_folded' and mod['cam_weight'] != 0:
                        raise ValueError('Historical WCC is not no_cam')
                    if arm == 'aux_fc_kd_folded' and mod['aux_ce_weight'] != 0:
                        raise ValueError('Historical aux is not teacher-only')
                    refs = references[ref_key(pair,ds,subject,seed)]['ce']
                    for n in pair.split('_'):
                        if doc['identity']['parameters'][n] != refs[n]['parameters']:
                            raise ValueError('Historical native recipe mismatch')
                        u,y,_ = prediction(path,n)
                        v,labels,_ = prediction(refs[n]['path'],n)
                        if not np.array_equal(u,v) or not np.array_equal(y,labels):
                            raise ValueError('Historical ordered trials mismatch')
                    record = source_record(path)
                    record.update(spec=spec, historical_job=old_spec, historical_frozen_sha256=f.digest(old))
                    result[ref_key(pair,ds,subject,seed)+':'+arm] = record
    if len(result) != 243:
        raise ValueError('Expected exactly 81 reused jobs per arm')
    return result,evidence


def reuse_record(frozen,spec):
    return None if spec['parity'] else frozen['reuse'].get(ref_key(spec['pair'],spec['dataset'],spec['subject'],spec['seed'])+':'+spec['arm'])


def prepare():
    ce = f.parameter_yaml(CE_PARAMETERS)
    parameters = f.parameter_yaml(PARAMETERS)
    if parameters != parameter_entries(ce):
        raise ValueError('Independent arm recipes differ from declared frozen CE values')
    registry = read(REGISTRY)
    records = _audit_ce(registry,ce)
    protocol, refs = f.load_protocol(), {}
    for spec in all_jobs()[::3]:
        pair,ds,s,z = (spec[k] for k in ('pair','dataset','subject','seed'))
        ce_refs = {n:records[(ds,n,s,z)] for n in pair.split('_')}
        u,y,_ = prediction(next(iter(ce_refs.values()))['path'],pair.split('_')[0])
        for n,rec in ce_refs.items():
            a,b,_ = prediction(rec['path'],n)
            if not np.array_equal(u,a) or not np.array_equal(y,b):
                raise ValueError('Teacher/student CE splits differ')
        refs[ref_key(pair,ds,s,z)] = dict(ce=ce_refs)
    reuse,evidence = _reuse(refs,protocol)
    # Hash only native dependencies actually used by this experiment.
    dependency = set(CODE) | {'collab/temporal_cam.py','collab/window_class_cam_kd.py','collab/aux_fc_kd_folded.py','collab/direct_fc_kd.py','experiments/storage.py','experiments/bidir/fixed_fewshot.py','experiments/bidir/ce_rng_replay.py','experiments/bidir/wcc_no_cam_validation.py','experiments/bidir/mirepnet_preprocessing.py','experiments/finetune/run_neurogpt_loso.py','config.py','models/__init__.py','models/base.py','data/loso_source.py','data/split.py','data/channels.py','data/preproc.py','data/eeg_dataset.py','experiments/distill/run_fewshot_structure_kd.py','experiments/finetune/labram_alexmi_broadband.py','configs/protocols/fewshot_fixed.yaml','configs/experiments/fewshot_ce_fixed.yaml'}
    for n in TEACHERS+STUDENTS:
        dependency.update(str(x.relative_to(f.ROOT)) for x in (f.ROOT/'models'/n).rglob('*.py'))
        dependency.add('configs/models/'+n+'.yaml')
    for ds in DATASETS:
        dependency.add('configs/datasets/'+ds+'.yaml')
    old = read(RESULTS_ROOT/'bidir/wcc_no_cam_v1/frozen.json')
    weights = deepcopy(old['weights'])
    import config
    weight = Path(config.weight_path('neurogpt'))
    st = weight.stat()
    weights['neurogpt'] = dict(path=str(weight), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    frozen = dict(parameters=parameters,protocol=protocol,references=refs,reuse=reuse,weights=weights,
        code_sha256={x:f.sha(f.ROOT/x) for x in sorted(dependency)}, parameters_sha256=f.sha(PARAMETERS), ce_registry_sha256=f.sha(REGISTRY), historical_evidence_sha256=evidence,
        total_jobs=3807,reused_jobs=243,new_jobs=3564,decision=DECISION,
        adfcnn_equivalence='alpha=.5 exact raw Conv2d logit folding, plus native LogSoftmax output equivalence to normalized score average; native Conv2d/LogSoftmax types retained; log-prob outputs are not raw logits')
    ROOT.mkdir(parents=True,exist_ok=True)
    path = ROOT/'frozen.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('Frozen 45-cell experiment changed')
    verify_frozen(frozen)
    f.write_json(path,frozen)
    f.write_json(ROOT/'manifest.json',dict(jobs=all_jobs(),parity_jobs=parity_jobs(),new_jobs=3564,reused_jobs=243,total_jobs=3807,frozen_sha256=frozen_hash(frozen)))
    return frozen


def verify_frozen(frozen, allow_historical=False):
    from experiments.bidir.protocol_utils import verify_code_hashes
    resource_paths = {'experiments/bidir/queue_all45_nocam_vs_kd.py',
                      'experiments/bidir/all45_nocam_vs_kd_protocol.py',
                      'tests/test_all45_nocam_vs_kd.py'}
    compatibility_paths = {'experiments/bidir/all45_nocam_vs_kd_protocol.py',
                           'collab/temporal_cam.py'}
    code_hashes = frozen['code_sha256']
    verify_code_hashes(
        {rel: expected for rel, expected in code_hashes.items() if rel not in resource_paths},
        allow_historical=allow_historical, changed_paths=compatibility_paths,
    )
    for rel,expected in code_hashes.items():
        if allow_historical and rel in compatibility_paths:
            continue
        if rel in resource_paths:
            actual = f.sha(f.ROOT / rel)
            if actual == expected:
                continue
            # Explicit resource-only amendment: immutable training manifest/identities
            # stay unchanged, including completed folds and retained predictions.
            amendment = read(ROOT/'resource_policy_amendment.json')
            change = amendment.get('files', {}).get(rel, {})
            if (amendment.get('frozen_sha256') != frozen_hash(frozen)
                    or amendment.get('training_identity_changed') is not False
                    or change != dict(before=expected, after=actual)):
                raise ValueError('Frozen dependency changed: '+rel)
    if f.sha(PARAMETERS) != frozen['parameters_sha256'] or f.sha(REGISTRY) != frozen['ce_registry_sha256']:
        raise ValueError('Frozen parameters/CE registry changed')
    for path,expected in frozen['historical_evidence_sha256'].items():
        if f.sha(path) != expected:
            raise ValueError('Historical evidence changed: '+path)
    for rec in frozen['weights'].values():
        st = Path(rec['path']).stat()
        if (st.st_size,st.st_mtime_ns) != (rec['bytes'],rec['mtime_ns']):
            raise ValueError('Official pretrained weights changed')


def validate_result(frozen,spec):
    if spec != job(**spec):
        raise ValueError('Invalid job')
    path = folder(spec)/'evaluation.json'
    doc = read(path)
    ident = doc['identity']
    if (doc['job'] != spec or doc['epochs'] != 100 or doc['evaluation_scope'] != 'test' or doc['module'] != expected_module(frozen,spec) or ident['module'] != doc['module'] or ident['frozen_sha256'] != frozen_hash(frozen) or ident['protocol'] != frozen['protocol'] or ident['runner_sha256'] != frozen['code_sha256']['experiments/bidir/run_all45_nocam_vs_kd.py'] or (ident['CPU_threads'],ident['interop_threads'],ident['dataloader_workers']) != (1,1,0) or ident['effective_nice'] != 10 or any(ident['thread_environment'].get(k) != '1' for k in THREAD_KEYS) or ident['environment'] != dict(torch='2.1.0+cu118',cuda='11.8')):
        raise ValueError('Job identity/resource mismatch')
    refs = frozen['references'][ref_key(spec['pair'],spec['dataset'],spec['subject'],spec['seed'])]['ce']
    for i,n in enumerate(spec['pair'].split('_')):
        ref = refs[n]
        verify_record(ref)
        if ident['parameters'][n] != ref['parameters']:
            raise ValueError('Native CE recipe mismatch')
        for k in ('source_manifest_sha256','train_uid_sha256','test_uid_sha256'):
            if ident[k] != ref['identity'][k]:
                raise ValueError('Source/split mismatch')
        validate_initial_trace(ident['initial'][n],n,ref)
        u,y,pred = prediction(path,n)
        a,b,baseline = prediction(ref['path'],n)
        if not np.array_equal(u,a) or not np.array_equal(y,b):
            raise ValueError('Ordered test predictions mismatch')
        measured = metrics(y,pred)
        differing = int(np.count_nonzero(pred != baseline))
        if measured != {k:doc['models'][n][k] for k in measured} or doc['verification'][n] != dict(differing_predictions_vs_ce=differing,delta_vs_ce=measured['accuracy']-metrics(y,baseline)['accuracy']):
            raise ValueError('Metric/parity evidence mismatch')
        if (i == 0 or spec['parity']) and differing:
            raise ValueError('Teacher/zero-KD native predictions left frozen CE')
    if not doc['architecture']['rng_unchanged_by_head_initialization']:
        raise ValueError('Head initialization changed native RNG')
    if spec['arm'] != 'direct_fc_kd_gated':
        r = doc['reparameterization']
        if (r['alpha'] != .5 or not 0 <= r['max_abs_logit_diff'] < 1e-4 or r['differing_predictions'] != 0 or r['extra_parameters'] != 0 or r['extra_inference_flops'] != 0 or r['hooks'] != 0 or r['native_parameters'] != r['folded_parameters'] or not r['native_module_types_preserved'] or not 0 <= r['max_abs_native_output_diff'] < 1e-4):
            raise ValueError('Literal folding failed')
        with np.load(path.with_name('predictions.npz'),allow_pickle=False) as z:
            s = spec['pair'].split('_')[1]
            if not np.array_equal(z[s+'_folded'],z[s+'_avg_head']):
                raise ValueError('Folded/ensemble predictions differ')
            for head in ('aux','folded'):
                if metrics(z['y'],z[s+'_'+head]) != doc['models'][s][head]:
                    raise ValueError('Auxiliary/folded metric mismatch')
            if float((z[s]==z[s+'_aux']).mean()*100) != doc['models'][s]['agree']:
                raise ValueError('Agreement mismatch')
    if [d['epoch'] for d in doc['diagnostics']] != list(DIAGNOSTIC_EPOCHS):
        raise ValueError('Missing calibration diagnostics')
    return doc


def validate_job(frozen,spec):
    rec = reuse_record(frozen,spec)
    if rec:
        verify_record(rec)
        return True
    path = folder(spec)/'evaluation.json'
    completion = path.with_name('completion.json')
    if not completion.exists():
        if path.exists():
            raise ValueError('Evaluation without completion: '+str(path))
        return False
    if read(completion) != dict(evaluation_sha256=f.sha(path),predictions_sha256=f.sha(path.with_name('predictions.npz')),job=spec):
        raise ValueError('Completion hash mismatch')
    validate_result(frozen,spec)
    # Crash recovery: only this new job's temporary state; never historical files.
    path.with_name('training_state.pt').unlink(missing_ok=True)
    return True


_FROZEN_HASH_CACHE = {}


def frozen_hash(frozen):
    """Frozen dictionaries are immutable after prepare; avoid rehashing per row."""
    key = id(frozen)
    if key not in _FROZEN_HASH_CACHE:
        _FROZEN_HASH_CACHE[key] = (frozen,f.digest(frozen))
    return _FROZEN_HASH_CACHE[key][1]
