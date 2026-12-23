"""Frozen identities and authorized grid for the physiological-head experiment."""
from __future__ import annotations

import os
THREAD_KEYS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
    'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS',
    'BIGSMALLCOLLAB_CPU_THREADS')
for _k in THREAD_KEYS:os.environ[_k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

import json
from pathlib import Path
import config
from experiments.storage import RESULTS_ROOT,REPORTS_ROOT,require_external_output,require_report_output
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import all45_nocam_vs_kd_protocol as historical

ROOT=require_external_output(RESULTS_ROOT/'diagnostics/physio_head_kd_v1')
REPORT=require_report_output(REPORTS_ROOT/'physio_head_kd_v1/summary.json').parent
PARAMETERS=f.ROOT/'configs/methods/physio_head_kd_v1.yaml'
DATASETS=('BNCI2014001','BNCI2014001-4')
SEEDS=(666,667,668)
TEACHERS=('mirepnet','cbramod','neurogpt','mirepnet_rand_B1','cbramod_rand_B3')
BLOCKS={'mirepnet':0,'cbramod':2,'neurogpt':0}
CASES=(('cbramod_ifnet','BNCI2014001'),('cbramod_eegnet','BNCI2014001'),
       ('cbramod_adfcnn','BNCI2014001'),('cbramod_ifnet','BNCI2014001-4'),
       ('mirepnet_ifnet','BNCI2014001-4'),('mirepnet_eegnet','BNCI2014001-4'))
ARMS=('student_ce','physio_only_form1_folded','frozen_fm_only_folded','form1_oof_folded',
      'form1_insample_folded','form2_oof_folded','form2_insample_folded')
CODE=('collab/physio_head_kd.py','diagnostics/physio_head_kd_lib.py',
      'experiments/bidir/physio_head_kd_protocol.py','experiments/bidir/run_physio_head_kd.py',
      'experiments/bidir/queue_physio_head_kd.py','experiments/bidir/report_physio_head_kd.py',
      'tests/test_physio_head_kd.py','configs/methods/physio_head_kd_v1.yaml',
      'configs/protocols/fewshot_fixed.yaml','experiments/bidir/ce_rng_replay.py',
      'experiments/bidir/fixed_fewshot.py','diagnostics/physio_projection_lib.py',
      'diagnostics/teacher_all_blocks_probe.py','experiments/storage.py')


def read(path):return json.loads(Path(path).read_text())


def folder(stage,dataset,subject,seed,pair=None):
    if stage not in ('stepA','stepB','parity') or dataset not in DATASETS or subject not in range(9) or seed not in SEEDS:
        raise ValueError('Outside authorized experiment')
    if stage!='stepA' and (pair,dataset) not in CASES:raise ValueError('Outside six decisive cells')
    return ROOT/stage/dataset/(pair or 'teachers')/f's{subject}_seed{seed}'


def reference(frozen,name,dataset,subject,seed):
    return frozen['references'][f'{dataset}:{name}:{subject}:{seed}']


def validate_parameters(parameters):
    expected=dict(seeds=list(SEEDS),epochs=100,outer_folds=5,beta_align=1.,beta_feat=1.,
        joint_lambda_grid=[.01,.1,1.],joint_max_iter=60,selection_nll_min_gain=.01,
        selection_allow_accuracy_loss=False,form2_residual=False,form1_band_pca_components=16,
        form2_joint_riem_pca_components=16,erd_pca_components=8,fbcsp_pairs_per_class=2,
        joint_lambda_selection='per_form_train_oof_nll')
    if {k:v for k,v in parameters.items() if k!='entries'}!=expected:
        raise ValueError('Fixed physiological-head solver parameters changed')
    if set(parameters['entries'])!=set(DATASETS):raise ValueError('Dataset entries changed')
    for ds,pairs in parameters['entries'].items():
        if set(pairs)!={pair for pair,data in CASES if data==ds}:raise ValueError('Decisive cells changed')
        for entry in pairs.values():
            if set(entry['arms'])!=set(ARMS[1:]):raise ValueError('Student arms changed')
            for arm,module in entry['arms'].items():
                recipe=dict(kd_weight=.5,temperature=4.,warmup_epochs=5,ramp_epochs=5,aux_ce_weight=0.,
                    alpha=.5,head_lr_multiplier=1.,head_seed_offset=910007,feature_loss='smooth_l1',
                    feature_loss_weight=1.,column_gate='simplex_pi',native_max_norm=True)
                if arm=='frozen_fm_only_folded':recipe['target_logit_scaling']='inner_oof_unit_std'
                if arm.startswith('form2'):recipe['projection_parameterization']='train_readout_conditioned_affine_v1'
                if module!=recipe:raise ValueError('Fixed student module parameters changed: '+arm)


def verify_target_identity(frozen,stored,dataset,subject,seed,teacher):
    identity=stored['identity'];ref=reference(frozen,'ifnet',dataset,subject,seed)['identity']
    expected=dict(dataset=dataset,subject=subject,seed=seed,
        **{k:ref[k] for k in ('source_manifest_sha256','train_uid_sha256','test_uid_sha256')})
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('Teacher target source/split identity differs')
    if (stored['teacher']['architecture']!=teacher or not stored['teacher']['parameter_immutability'] or
            stored['teacher'].get('block')!=BLOCKS[teacher]+1 or
            stored['teacher'].get('random_init') is not False or
            stored['teacher'].get('teacher_optimizer') is not False):
        raise ValueError('Teacher target frozen architecture differs')
    if identity['protocol']!=frozen['protocol']:raise ValueError('Teacher target protocol differs')
    if identity['frozen_sha256']!=f.digest(frozen):
        path=ROOT/'stepA_compatibility.json'
        if not path.exists():raise ValueError('Unregistered prior Step A identity; refusing silent retraining')
        registry=read(path)
        if (registry['compatible_to_frozen_sha256']!=f.digest(frozen) or
                identity['frozen_sha256'] not in registry['compatible_ancestors']):
            raise ValueError('Unregistered prior Step A identity; refusing silent retraining')


def verify_student_record(frozen,doc,pair,dataset,subject,seed,arm,parity=False):
    identity=doc['identity'];ref=reference(frozen,pair.split('_')[1],dataset,subject,seed)
    module=dict(frozen['parameters']['entries'][dataset][pair]['arms'][arm])
    if parity:module.update(kd_weight=0.,alpha=0.)
    expected=dict(pair=pair,dataset=dataset,subject=subject,seed=seed,arm=arm,parity=parity,
        module=module,student_parameters=ref['parameters'],protocol=frozen['protocol'],
        **{k:ref['identity'][k] for k in ('source_manifest_sha256','train_uid_sha256','test_uid_sha256')})
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('Completed student recipe or identity differs')
    if identity['frozen_sha256']!=f.digest(frozen):
        path=ROOT/'student_compatibility.json'
        if not path.exists():raise ValueError('Unregistered completed student identity; refusing silent retraining')
        registry=read(path)
        allowed=registry.get('compatible_ancestors',{}).get(identity['frozen_sha256'],{}).get('arms',[])
        if registry['compatible_to_frozen_sha256']!=f.digest(frozen) or arm not in allowed:
            raise ValueError('Unregistered completed student identity; refusing silent retraining')


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    old=read(historical.ROOT/'frozen.json')
    parameters=f.parameter_yaml(PARAMETERS)
    validate_parameters(parameters)
    refs={}
    for ds in DATASETS:
        for subject in range(9):
            for seed in SEEDS:
                for name in ('mirepnet','cbramod','neurogpt','ifnet','eegnet','adfcnn'):
                    pair=name+'_ifnet' if name in BLOCKS else 'cbramod_'+name
                    rec=old['references'][historical.ref_key(pair,ds,subject,seed)]['ce'][name]
                    historical.verify_record(rec)
                    refs[f'{ds}:{name}:{subject}:{seed}']=rec
    for pair,ds in CASES:
        entry=parameters['entries'][ds][pair]
        for subject in range(9):
            for seed in SEEDS:
                rec=refs[f'{ds}:{pair.split("_")[1]}:{subject}:{seed}']
                if entry['student']!=rec['parameters']:raise ValueError('Independent student recipe differs from frozen CE')
    dependencies=set(CODE)|{'config.py','data/loso_source.py','data/split.py','data/preproc.py',
        'experiments/bidir/run_mirepnet_fewshot_8_30.py','experiments/finetune/run_neurogpt_loso.py',
        'collab/all45_nocam_vs_kd.py','collab/direct_fc_kd.py','diagnostics/wcc_step2_metrics.py'}
    for name in ('mirepnet','cbramod','neurogpt','ifnet','eegnet','adfcnn'):
        dependencies.add('configs/models/'+name+'.yaml')
        dependencies.update(str(x.relative_to(f.ROOT)) for x in (f.ROOT/'models'/name).rglob('*.py'))
    dependencies.update('configs/datasets/'+name+'.yaml' for name in DATASETS)
    weights={}
    for name in BLOCKS:
        path=Path(config.weight_path(name)).resolve()
        if not path.is_relative_to('/data1/llx/pre_weight'):raise ValueError('Official weights must remain canonical')
        weights[name]=dict(path=str(path),sha256=f.sha(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
    frozen=dict(protocol=f.load_protocol(),parameters=parameters,references=refs,pretrained_weights=weights,
        code_sha256={name:f.sha(f.ROOT/name) for name in sorted(dependencies)},
        historical_frozen_sha256=f.sha(historical.ROOT/'frozen.json'),
        reporting_sources={str(path):f.sha(path) for path in (
            REPORTS_ROOT/'physio_projection_audit_v1/summary.json',
            REPORTS_ROOT/'wcc_no_cam_tuned_all45_100_v1/summary.json',
            REPORTS_ROOT/'all45_nocam_vs_kd_100_v1/summary.json')})
    path=ROOT/'frozen.json'
    if path.exists() and read(path)!=frozen:raise ValueError('Frozen experiment changed; do not overwrite or relabel')
    f.write_json(path,frozen)
    return frozen


def verify_frozen(frozen):
    for name,sha in frozen['code_sha256'].items():
        if f.sha(f.ROOT/name)!=sha:raise ValueError('Frozen dependency changed: '+name)
    for item in frozen['pretrained_weights'].values():
        stat=Path(item['path']).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(item['bytes'],item['mtime_ns']):
            raise ValueError('Official pretrained weight changed')


def completed(out):
    path=out/'completion.json'
    if not path.exists():return False
    doc=read(path)
    for name,sha in doc['files'].items():
        if not (out/name).is_file() or f.sha(out/name)!=sha:
            raise ValueError('Completed artifact missing/changed; refusing silent rerun: '+str(out/name))
    return True


def complete(out,names):
    f.write_json(out/'completion.json',dict(files={name:f.sha(out/name) for name in names}))
