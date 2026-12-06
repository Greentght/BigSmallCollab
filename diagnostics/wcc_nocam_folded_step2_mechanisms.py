"""Step 2: exact checkpoint replay, calibration-only controls and cohort analysis.

Run as a module. Frozen production files are read only. Resource controls never
terminate jobs. Failed prediction parity is terminal and suppresses final export.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
             'OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/wcc-step2-mpl')

import argparse
import ast
import copy
import fcntl
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types

from diagnostics import wcc_step2_metrics as metrics
torch = metrics.configure_torch()
import numpy as np
from experiments.storage import (PROJECT_ROOT, REPORTS_ROOT, RESULTS_ROOT, DATA_CACHE_ROOT,
                                 require_external_output, require_report_output)

ARTIFACT = require_external_output(RESULTS_ROOT/'diagnostics/wcc_nocam_folded_step2_v1')
REPORT = REPORTS_ROOT/'wcc_nocam_folded_interpretability_step2_v1'
CELLS = (('cbramod_ifnet','BNCI2014001'), ('cbramod_ifnet','BNCI2014001-4'),
         ('cbramod_eegnet','BNCI2014001'))
SEEDS = (666,667,668)
ARMS = ('wcc_no_cam_folded','direct_fc_kd_gated','aux_fc_kd_folded','student_ce')
REPRESENTATIVES = (6,0,4)
LOCK = RESULTS_ROOT/'bidir/tuning_resource_dispatch.lock'
ANALYSIS_VERSION = 2


def analysis_identity():
    return {name: sha(PROJECT_ROOT/'diagnostics'/name) for name in
            ('wcc_step2_metrics.py','wcc_step2_analysis.py')}


def verify_parity_record(row):
    if row['status']!='exact' or not row['comparisons'] or any(r['differing_predictions'] for r in row['comparisons']):
        raise ValueError('Completed analysis has nonexact parity')
    if sha(row['reference'])!=row['reference_sha256'] or sha(Path(row['reference']).with_name('predictions.npz'))!=row['reference_predictions_sha256']:
        raise ValueError('Retained prediction source changed')
    folding=row.get('folding')
    if folding is not None:
        verify_folding(folding)


def verify_folding(folding):
    if (folding is None or not np.isfinite(folding['max_abs_logit_diff']) or
        folding['max_abs_logit_diff']>=1e-4 or
        any(folding[k]!=0 for k in ('differing_predictions','extra_parameters','extra_inference_flops','hooks')) or
        not folding['native_module_types_preserved']):
        raise ValueError('Native folding parity mismatch')


def validated_record(pair, dataset, subject, seed):
    path = records_path(pair,dataset,subject,seed)
    if not path.exists():
        return False
    seal = path.with_suffix('.validated.json')
    if not seal.exists() or json.loads(seal.read_text()).get('sha256') != sha(path):
        raise ValueError('Unsealed or changed completed analysis: '+str(path))
    value = json.loads(path.read_text())
    if (value.get('status')!='complete' or value.get('analysis_identity')!=analysis_identity()
        or (value['pair'],value['dataset'],value['subject'],value['seed'])!=(pair,dataset,subject,seed)
        or set(value['parity'])!=set(ARMS)):
        raise ValueError('Completed analysis identity mismatch: '+str(path))
    for arm,row in value['parity'].items():
        verify_parity_record(row)
        if arm in ('wcc_no_cam_folded','aux_fc_kd_folded'):
            verify_folding(row['folding'])
    for section in ('confidence','geometry','representation','neurophysiology','temporal','faithfulness'):
        if not value.get(section):
            raise ValueError('Incomplete analysis module: '+section)
    diagnostic_arms={'Student CE','Direct fc KD','Aux-FC Folded','WCC Main','s_cam','WCC Folded','Teacher CE'}
    for section,kind,expected in [('neurophysiology','spatial_ig',7),('neurophysiology','spectral',70),
                                  ('neurophysiology','haufe',5),('temporal','occlusion',28),
                                  ('temporal','shift',63),('faithfulness','faithfulness',7)]:
        rows=[r for r in value[section] if r['kind']==kind]
        if len(rows)!=expected:
            raise ValueError(f'Incomplete {section}/{kind}: {len(rows)}/{expected}')
        if kind in ('spatial_ig','faithfulness') and {r['arm'] for r in rows}!=diagnostic_arms:
            raise ValueError('Missing required diagnostic arm')
    if subject in REPRESENTATIVES and seed==666:
        if len(value['embeddings'])!=9 or any(np.shape(v)!=(value['test_trials'],2) for v in value['embeddings'].values()):
            raise ValueError('Incomplete representative t-SNE coverage')
    return True


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, value, report=False):
    path = require_report_output(path) if report else require_external_output(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temporary.replace(path)


def save_tensor(path, value):
    path = require_external_output(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pt.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


def group_key(pair, dataset, subject, seed):
    return f'{pair}/{dataset}/s{subject}_seed{seed}'


def records_path(pair, dataset, subject, seed):
    return ARTIFACT/'records'/pair/dataset/f's{subject}_seed{seed}.json'


def frozen_matrix():
    from experiments.bidir import all45_nocam_vs_kd_protocol as p
    frozen=p.read(p.ROOT/'frozen.json')
    p.verify_frozen(frozen)
    return p,frozen


def source_for(p, frozen, pair, ds, arm, subject, seed):
    spec=p.job(pair,ds,arm,subject,seed)
    rec=p.reuse_record(frozen,spec)
    return Path(rec['path']) if rec else p.folder(spec)/'evaluation.json'


def inventory():
    p,frozen=frozen_matrix()
    rows=[]
    for pair,ds in CELLS:
        for subject in range(9):
            for seed in SEEDS:
                refs=frozen['references'][p.ref_key(pair,ds,subject,seed)]['ce']
                for arm in ARMS:
                    path=Path(refs[pair.split('_')[1]]['path']) if arm=='student_ce' else source_for(p,frozen,pair,ds,arm,subject,seed)
                    doc=json.loads(path.read_text())
                    if doc['identity']['source_manifest_sha256']!=refs[pair.split('_')[1]]['identity']['source_manifest_sha256']:
                        raise ValueError('Source manifest differs')
                    if doc.get('epochs',doc['identity'].get('epochs'))!=100:
                        raise ValueError('Frozen training budget differs')
                    files=[str(x) for pattern in ('*.pt','*.pth') for x in path.parent.glob(pattern)]
                    rows.append(dict(pair=pair,dataset=ds,subject=subject,seed=seed,arm=arm,
                        evaluation=str(path),evaluation_sha256=sha(path),
                        predictions_sha256=sha(path.with_name('predictions.npz')),retained_model_candidates=files))
    packages={}
    for name in ('matplotlib','scipy','mne','sklearn','PIL'):
        try: packages[name]=getattr(importlib.import_module(name),'__version__','available')
        except ImportError: packages[name]=None
    manifest=Path('/data1/llx/BNCI2014001/wide_fre_band/manifest.json')
    metadata=json.loads(manifest.read_text())
    from data.channels import BNCI2014001_chn_names
    if [x.upper() for x in metadata['channels']]!=BNCI2014001_chn_names:
        raise ValueError('Source channel order differs from code')
    result=dict(status='inventoried',records=rows,arm_runs=len(rows),packages=packages,
        channels=metadata['channels'],class_map=metadata['class_map'],source_manifest=str(manifest),
        source_manifest_sha256=sha(manifest),frozen_sha256=p.frozen_hash(frozen),
        model_checkpoint_candidates=sum(len(r['retained_model_candidates']) for r in rows),
        resource_policy=dict(workers=2,poll_seconds=10,min_free_mb=8192,full_utilization_process_limit=3,
            cpu_threads=1,interop_threads=1,dataloader_workers=0,nice=10),
        code_sha256={str(x.relative_to(PROJECT_ROOT)):sha(x) for x in
            (Path(__file__),PROJECT_ROOT/'diagnostics/wcc_step2_metrics.py',
             PROJECT_ROOT/'diagnostics/wcc_step2_analysis.py',PROJECT_ROOT/'diagnostics/wcc_step2_report.py')})
    json_write(REPORT/'inventory.json',result,report=True)
    return result


def parity_file(actual, reference):
    """Compare every retained head, not just the final folded argmax."""
    comparisons=[]
    with np.load(actual,allow_pickle=False) as a, np.load(reference,allow_pickle=False) as b:
        for key in b.files:
            if key in ('uids','y'):
                continue
            if key not in a:
                raise ValueError('Parity mismatch: missing reproduced head '+key)
            metrics.verify_predictions(a['uids'],a['y'],a[key],b['uids'],b['y'],b[key])
            comparisons.append(dict(head=key,differing_predictions=0,trials=len(a['y'])))
    return comparisons


class ReplayInstrumentation(ast.NodeTransformer):
    """Keep every numerical statement; wrap teacher epoch work and save states.

    Compilation is in memory; never overwrite frozen runner bytes. Teacher
    outputs are replayed bit-for-bit with row checks; student RNG is independent.
    """
    def visit_ImportFrom(self,node):
        if any(a.asname=='p' for a in node.names):
            return ast.copy_location(ast.Assign(targets=[ast.Name(id='p',ctx=ast.Store())],
                                               value=ast.Name(id='_step2_protocol',ctx=ast.Load())),node)
        return node

    def visit_For(self,node):
        node=self.generic_visit(node)
        text=ast.unparse(node.iter)
        if text=='order.split(batches[0])':
            check=ast.parse('if not _step2_replay(locals()):\n    pass\n').body[0]
            check.body=[node,ast.parse('_step2_record_teacher(locals())').body[0]]
            return ast.copy_location(check,node)
        return node

    def visit_Assign(self,node):
        # Insert after all training, immediately before prediction evaluation.
        if any(isinstance(t,ast.Tuple) and t.elts and isinstance(t.elts[0],ast.Name)
               and t.elts[0].id=='predictions' for t in node.targets):
            return [ast.copy_location(ast.parse('_step2_capture(locals())').body[0],node),node]
        return node


def instrumented_runner(module, facade, replay, record_teacher, capture):
    tree=ast.parse(inspect.getsource(module.run_job))
    tree=ReplayInstrumentation().visit(tree)
    ast.fix_missing_locations(tree)
    namespace=dict(vars(module),_step2_protocol=facade,p=facade,
                   _step2_replay=replay,_step2_record_teacher=record_teacher,_step2_capture=capture)
    exec(compile(tree,module.__file__,'exec'),namespace)
    return namespace['run_job'],hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def reproduce(pair,ds,arm,subject,seed,gpu):
    """Execute the exact original numerical runner with isolated output routing."""
    p,matrix=frozen_matrix()
    refs=matrix['references'][p.ref_key(pair,ds,subject,seed)]['ce']
    student=pair.split('_')[1]
    if arm=='student_ce':
        protocol=p
        module=importlib.import_module('experiments.bidir.run_all45_nocam_vs_kd')
        spec=dict(p.job(pair,ds,'direct_fc_kd_gated',subject,seed),parity=True)
        reference=Path(refs[student]['path'])
    else:
        reference=source_for(p,matrix,pair,ds,arm,subject,seed)
        historical=json.loads(reference.read_text())
        runner_name=next(k for k,v in historical['identity'].items() if k=='runner_sha256')
        # Identity of retained source chooses the runner, never current defaults.
        candidates={'wcc_no_cam_folded':('run_window_class_cam_kd','wcc_no_cam_protocol'),
                    'direct_fc_kd_gated':('run_direct_fc_kd','direct_fc_kd_protocol'),
                    'aux_fc_kd_folded':('run_aux_fc_kd_folded','aux_fc_kd_folded_protocol')}
        if reference.is_relative_to(p.ROOT):
            module=importlib.import_module('experiments.bidir.run_all45_nocam_vs_kd');protocol=p
        else:
            runner,proto=candidates[arm]
            module=importlib.import_module('experiments.bidir.'+runner)
            protocol=importlib.import_module('experiments.bidir.'+proto)
        if sha(module.__file__)!=historical['identity'][runner_name]:
            raise ValueError('Frozen numerical runner hash changed')
        spec=historical['job']
    frozen=protocol.read(protocol.ROOT/'frozen.json')
    protocol.verify_frozen(frozen)
    output=ARTIFACT/'reproductions'/group_key(pair,ds,subject,seed)/arm
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'model.pt'
    validation_path=output/'step2_parity.json'
    if checkpoint.exists() and validation_path.exists():
        validation=json.loads(validation_path.read_text())
        if validation['reference_sha256']!=sha(reference) or validation['checkpoint_sha256']!=sha(checkpoint):
            raise ValueError('Reproduced checkpoint provenance changed')
        return checkpoint,validation
    pending_model=output/'pending_model.pt'
    if (output/'evaluation.json').exists() and not pending_model.exists():
        raise RuntimeError('Completed numerical output lacks captured state; refusing silent retraining: '+str(output))
    json_write(output/'job.json',spec)
    facade=types.SimpleNamespace(**vars(protocol))
    facade.folder=lambda unused:output
    facade.reuse_record=lambda *args:None
    facade.validate_job=lambda *args:False
    if arm=='student_ce':
        # Production parity jobs cover s0/666 only. This authorized suite
        # extends the identical zero-KD numerical branch to the full cohort.
        facade.job=lambda **kwargs:dict(kwargs)
    comparisons=[]
    def validate(_frozen,_spec):
        comparisons.extend(parity_file(output/'predictions.npz',reference.with_name('predictions.npz'))
                           if arm!='student_ce' else [])
        # Independent fixed CE source can contain its original peer as well.
        with np.load(output/'predictions.npz') as a:
            for name in ('cbramod',student) if arm=='student_ce' else ('cbramod',):
                _,_,baseline=p.prediction(refs[name]['path'],name)
                u,y,_=p.prediction(refs[name]['path'],name)
                metrics.verify_predictions(a['uids'],a['y'],a[name],u,y,baseline)
                comparisons.append(dict(head=name+'_vs_fixed_ce',differing_predictions=0,trials=len(y)))
        doc=json.loads((output/'evaluation.json').read_text())
        r=doc.get('reparameterization')
        if r is not None or arm in ('wcc_no_cam_folded','aux_fc_kd_folded'):
            verify_folding(r)
        return doc
    facade.validate_result=validate
    teacher_dir=require_external_output(DATA_CACHE_ROOT/'diagnostics/wcc_nocam_folded_step2_v1/teacher_replay'/ds/f's{subject}_seed{seed}')
    teacher_dir.mkdir(parents=True,exist_ok=True)
    terminal_path=ARTIFACT/'teacher_terminals'/ds/f's{subject}_seed{seed}.pt'
    teacher_identity=hashlib.sha256(json.dumps(refs['cbramod'],sort_keys=True).encode()).hexdigest()
    def replay(state):
        epoch=state['epoch'];path=teacher_dir/f'epoch{epoch:03d}.pt'
        if not path.exists():
            return False
        cached=torch.load(path,map_location='cpu',weights_only=False)
        if cached['teacher_identity']!=teacher_identity or not torch.equal(cached['order'],state['order']):
            raise ValueError('Teacher replay source/order mismatch')
        for key in ('epoch_logits','epoch_maps','probe_predictions'):
            if key in state and state[key] is not None:
                if key not in cached:
                    raise ValueError('WCC teacher targets were not captured first')
                state[key].copy_(cached[key].to(state[key].device))
        if epoch==99:
            terminal=torch.load(terminal_path,map_location='cpu',weights_only=False)
            state['models'][0].load_state_dict(terminal['teacher'])
            if state.get('probe') is not None:
                state['probe'].load_state_dict(terminal['probe'])
        return True
    def record_teacher(state):
        record=dict(teacher_identity=teacher_identity,order=state['order'].cpu())
        for key in ('epoch_logits','epoch_maps','probe_predictions'):
            if key in state and state[key] is not None:
                record[key]=state[key].detach().cpu()
        # Historical WCC records probe predictions; newer runner does not use them.
        save_tensor(teacher_dir/f'epoch{state["epoch"]:03d}.pt',record)
        if state['epoch']==99:
            save_tensor(terminal_path,dict(teacher=state['models'][0].state_dict(),
                probe=None if state.get('probe') is None else state['probe'].state_dict()))
    captured={}
    def capture(state):
        head=state.get('head',state.get('s_cam',state.get('auxiliary')))
        captured.update(student={k:v.detach().cpu().clone() for k,v in state['models'][1].state_dict().items()},
            head=None if head is None else {k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
            source_identity=state['identity'],spec=spec,arm=arm,
            reference=str(reference),reference_sha256=sha(reference),
            teacher_terminal=str(terminal_path))
        save_tensor(pending_model,captured)
    execute,ast_hash=instrumented_runner(module,facade,replay,record_teacher,capture)
    with (teacher_dir/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        started=time.monotonic()
        if (output/'evaluation.json').exists():
            captured.update(torch.load(pending_model,map_location='cpu',weights_only=False))
            validate(frozen,spec)
        elif module.__name__.endswith('run_window_class_cam_kd'):
            execute(pair,ds,subject,seed,gpu,output,recipe='no_cam',cam_weight=0.)
        else:
            execute(spec,gpu,output)
    if not captured or not comparisons:
        raise RuntimeError('Instrumentation did not capture/check the terminal checkpoint')
    captured['instrumented_ast_sha256']=ast_hash
    save_tensor(checkpoint,captured)
    validation=dict(status='exact',comparisons=comparisons,reference=str(reference),
        reference_sha256=sha(reference),reference_predictions_sha256=sha(reference.with_name('predictions.npz')),
        checkpoint_sha256=sha(checkpoint),original_runner_sha256=sha(module.__file__),
        instrumented_ast_sha256=ast_hash,wall_seconds=time.monotonic()-started,
        folding=json.loads((output/'evaluation.json').read_text()).get('reparameterization'),
        teacher_replay='bitwise epoch targets; identical ordered rows; independent student CUDA replay')
    json_write(validation_path,validation)
    pending_model.unlink(missing_ok=True)
    (output/'training_state.pt').unlink(missing_ok=True)
    return checkpoint,validation


def worker(pair,ds,subject,seed,gpu,parity_only=False):
    if os.getpriority(os.PRIO_PROCESS,0)!=10 or torch.__version__!='2.1.0+cu118':
        raise RuntimeError('Exact nice=10 and torch 2.1.0+cu118 required')
    if not parity_only and validated_record(pair,ds,subject,seed):
        print('skip validated '+group_key(pair,ds,subject,seed),flush=True)
        return
    torch.cuda.set_device(gpu)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    folder=ARTIFACT/'reproductions'/group_key(pair,ds,subject,seed)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checkpoints,parity={},{}
        for arm in ARMS:
            checkpoints[arm],parity[arm]=reproduce(pair,ds,arm,subject,seed,gpu)
            print(f'parity exact {pair}/{ds} s{subject} seed{seed} {arm}',flush=True)
        json_write(folder/'gate.json',dict(status='exact',parity=parity))
        if parity_only:
            return
        if validated_record(pair,ds,subject,seed):
            print('skip validated '+group_key(pair,ds,subject,seed),flush=True)
            return
        from diagnostics.wcc_step2_analysis import analyze_group
        result=analyze_group(pair,ds,subject,seed,gpu,checkpoints)
        result.update(parity=parity,status='complete',pair=pair,dataset=ds,subject=subject,seed=seed,
                      analysis_identity=analysis_identity(),analysis_version=ANALYSIS_VERSION)
        path=records_path(pair,ds,subject,seed)
        json_write(path,result)
        json_write(path.with_suffix('.validated.json'),dict(sha256=sha(path)))
        validated_record(pair,ds,subject,seed)
        print('analysis validated '+group_key(pair,ds,subject,seed),flush=True)


def eligible(records,active,shared_workers):
    if shared_workers>=10:
        return []
    candidates=[]
    for row in records:
        util=row['utilization_percent'];pids=set(row['pids'])
        reserved=any(r['gpu']==row['gpu'] and pid not in pids for pid,r in active.items())
        if util is None or not 0<=util<=100 or row['free_mb']<8192 or reserved:
            continue
        if util==100 and len(pids)+sum(r['gpu']==row['gpu'] and pid not in pids for pid,r in active.items())>=3:
            continue
        candidates.append(row)
    return sorted(candidates,key=lambda r:(r['utilization_percent'],-r['free_mb'],r['gpu']))


def dispatch(workers=2,poll_seconds=10,parity_only=False):
    if not 1<=workers<=2 or poll_seconds<10:
        raise ValueError('Require --workers 1..2 and poll interval >=10s')
    from experiments.bidir.queue_all45_nocam_vs_kd import snapshot,shared_reservations,reserve_shared,pid_token,pid_uid
    from experiments.bidir.queue_nine_tuning import workers as shared_training_workers
    ARTIFACT.mkdir(parents=True,exist_ok=True)
    with (ARTIFACT/'controller.lock').open('a') as controller_lock:
        fcntl.flock(controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inventory()
        # Do not resubmit a previous controller's still-running workers.
        previous=ARTIFACT/'controller.json'
        if previous.exists():
            old=json.loads(previous.read_text())
            if any(pid_token(int(pid))==r['pid_token'] for pid,r in old.get('active',{}).items()):
                raise RuntimeError('Existing Step 2 workers still active; no duplicate dispatch')
        active={}
        gate_specs=[(pair,ds,0,666) for pair,ds in CELLS]
        full_specs=[(pair,ds,s,z) for pair,ds in CELLS
                    for s in REPRESENTATIVES+tuple(s for s in range(9) if s not in REPRESENTATIVES) for z in SEEDS]
        for phase,specs in [('fast_parity',gate_specs)]+([] if parity_only else [('analysis',full_specs)]):
            pending=[]
            for pair,ds,s,z in specs:
                if phase=='fast_parity':
                    if not (ARTIFACT/'reproductions'/group_key(pair,ds,s,z)/'gate.json').exists():
                        pending.append((pair,ds,s,z))
                elif not validated_record(pair,ds,s,z):
                    pending.append((pair,ds,s,z))
            while pending or active:
                for pid,row in list(active.items()):
                    code=row['process'].poll()
                    if code is None:
                        continue
                    done=(ARTIFACT/'reproductions'/group_key(row['pair'],row['dataset'],row['subject'],row['seed'])/'gate.json').exists() if phase=='fast_parity' else validated_record(row['pair'],row['dataset'],row['subject'],row['seed'])
                    if code!=0 or not done:
                        # Existing workers finish naturally; never signal them.
                        json_write(ARTIFACT/'failure.json',dict(pid=pid,exit_code=code,log=row['log']))
                        raise RuntimeError('Step 2 worker failed; no further dispatch: '+row['log'])
                    del active[pid]
                if pending and len(active)<workers:
                    with LOCK.open('a') as resource_lock:
                        fcntl.flock(resource_lock,fcntl.LOCK_EX)
                        records=snapshot()
                        reservations=shared_reservations()
                        shared={**shared_training_workers(),**reservations,**active}
                        # Include all own CUDA compute workers, even other controller schemas.
                        own_cuda={pid for row in records for pid in row['pids'] if pid_uid(pid)==os.getuid()}
                        shared_count=len(set(shared)|own_cuda)
                        choices=eligible(records,shared,shared_count)
                        event=dict(unix=time.time(),records=records,shared_workers=shared_count,
                                   eligible_gpus=[r['gpu'] for r in choices])
                        json_write(ARTIFACT/'dispatch_snapshot.json',event)
                        if choices:
                            pair,ds,subject,seed=pending.pop(0);gpu=choices[0]['gpu']
                            out=ARTIFACT/'reproductions'/group_key(pair,ds,subject,seed)
                            out.mkdir(parents=True,exist_ok=True)
                            log=out/'worker.log'
                            # nice is inherited from the nice=10 controller;
                            # applying nice -n 10 again would produce nice=20.
                            cmd=[sys.executable,'-u','-B','-m',
                                 'diagnostics.wcc_nocam_folded_step2_mechanisms','--worker',
                                 '--pair',pair,'--dataset',ds,'--subject',str(subject),'--seed',str(seed),
                                 '--gpu',str(gpu)]
                            if phase=='fast_parity':cmd.append('--parity-only')
                            with log.open('a') as stream:
                                process=subprocess.Popen(cmd,cwd=PROJECT_ROOT,env=os.environ.copy(),
                                    stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                            row=dict(process=process,gpu=gpu,subject=subject,seed=seed,pair=pair,dataset=ds,
                                     pid_token=pid_token(process.pid),log=str(log))
                            active[process.pid]=row
                            reserve_shared(process.pid,row,ARTIFACT)
                            event.update(pid=process.pid,selected=choices[0],command=cmd)
                            with (ARTIFACT/'dispatch_events.jsonl').open('a') as stream:
                                stream.write(json.dumps(event)+'\n')
                            print(f'dispatch {pair}/{ds} s{subject} seed{seed} gpu={gpu} pid={process.pid}',flush=True)
                json_write(ARTIFACT/'controller.json',dict(pid=os.getpid(),phase=phase,
                    pending=len(pending),updated_unix=time.time(),active={str(pid):{k:v for k,v in row.items() if k!='process'}
                    for pid,row in active.items()},workers=workers,poll_seconds=poll_seconds))
                if pending or active:
                    print(f'{phase}: pending={len(pending)} active={len(active)}',flush=True)
                    time.sleep(poll_seconds)
            if phase=='fast_parity':
                gates=[]
                for pair,ds,s,z in gate_specs:
                    gate=json.loads((ARTIFACT/'reproductions'/group_key(pair,ds,s,z)/'gate.json').read_text())
                    for arm in ARMS:
                        validation=gate['parity'][arm]
                        verify_parity_record(validation)
                        gates.append(validation)
                json_write(ARTIFACT/'fast_parity_gate.json',dict(status='exact',arm_runs=12,records=gates))
                print('FAST PARITY GATE PASSED: 3 cells x 4 arms, zero mismatches',flush=True)
        if parity_only:return
        from diagnostics.wcc_step2_report import export
        export()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inventory',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--worker',action='store_true')
    mode.add_argument('--report',action='store_true')
    parser.add_argument('--parity-only',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--poll-seconds',type=float,default=10)
    parser.add_argument('--pair',choices=[c[0] for c in CELLS])
    parser.add_argument('--dataset',choices=[c[1] for c in CELLS])
    parser.add_argument('--subject',type=int,choices=range(9))
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--gpu',type=int)
    args=parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS,0)!=10:
        raise RuntimeError('Launch every suite process with nice -n 10')
    if args.inventory:
        result=inventory(); print(json.dumps({k:result[k] for k in ('arm_runs','model_checkpoint_candidates','packages')}))
    elif args.worker:
        try: worker(args.pair,args.dataset,args.subject,args.seed,args.gpu,args.parity_only)
        except BaseException:
            folder=ARTIFACT/'reproductions'/group_key(args.pair,args.dataset,args.subject,args.seed)
            json_write(folder/'failure.json',dict(error=traceback.format_exc(),pid=os.getpid(),unix=time.time()))
            raise
    elif args.run:
        dispatch(args.workers,args.poll_seconds,args.parity_only)
    else:
        from diagnostics.wcc_step2_report import export
        export()


if __name__=='__main__':
    main()
