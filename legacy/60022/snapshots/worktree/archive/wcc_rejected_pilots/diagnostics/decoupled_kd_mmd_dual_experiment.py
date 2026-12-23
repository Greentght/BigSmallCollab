"""Fixed, label-free mimic + native CE ensemble pilot; no model files are saved.

Run with the mirepnet interpreter, -B, and nice -n 10. See
docs/decoupled_kd_mmd_dual_v1.md for the predeclared design and commands.
"""
from __future__ import annotations

import os
THREAD_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'BIGSMALLCOLLAB_CPU_THREADS',
)
for _key in THREAD_KEYS:
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import copy
import csv
import fcntl
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import t as student_t

import config
from collab.distill import _mmd_rbf
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

NAME = 'decoupled_kd_mmd_dual_v1'
TEACHERS = ('cbramod', 'mirepnet')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
DATASETS = ('BNCI2014001', 'BNCI2014001-4')
SEEDS = (666, 667, 668)
EPOCHS = 100
SECOND_SEED_OFFSET = 100003
EXT_ROOT = require_external_output(RESULTS_ROOT / 'diagnostics' / NAME)
REPORT_DIR = require_report_output(REPORTS_ROOT / NAME / 'summary.json').parent
FUSIONS = ('raw_sum', 'cal_rms_sum', 'unit_norm_sum', 'prob_avg', 'ent_prob')
ARMS = {
    'S_ce': dict(ce=1., kd=0., mmd=0., target=None, independent=False),
    'S_ce2': dict(ce=1., kd=0., mmd=0., target=None, independent=True),
    'S_joint_final': dict(ce=1., kd=.5, mmd=.5, target='final', independent=False),
    'S_mimic_kd_final': dict(ce=0., kd=1., mmd=0., target='final', independent=True),
    'S_mimic_kdmmd_final': dict(ce=0., kd=1., mmd=.5, target='final', independent=True),
    'S_mimic_kd_online': dict(ce=0., kd=1., mmd=0., target='online', independent=True),
    'S_mimic_kdmmd_online': dict(ce=0., kd=1., mmd=.5, target='online', independent=True),
}
PEERS = tuple(a for a in ARMS if a != 'S_ce') + ('Teacher',)


def centered(z: torch.Tensor) -> torch.Tensor:
    """Class-constant offsets, including ADFCNN's LogSoftmax, cancel exactly."""
    return z - z.mean(dim=-1, keepdim=True)


def rms(z: torch.Tensor) -> torch.Tensor:
    return z.square().mean().sqrt()


def fusion_scores(z_ce, z_x, z_ce_cal, z_x_cal, operator):
    """No labels accepted. All scale fitting uses calibration logits only."""
    a, b = centered(z_ce), centered(z_x)
    if operator == 'raw_sum':
        return .5 * a + .5 * b
    if operator == 'cal_rms_sum':
        scale = rms(centered(z_ce_cal)) / rms(centered(z_x_cal)).clamp_min(1e-8)
        return .5 * a + .5 * b * scale
    if operator == 'unit_norm_sum':
        return .5 * F.normalize(a, dim=-1) + .5 * F.normalize(b, dim=-1)
    pa, pb = F.softmax(a, -1), F.softmax(b, -1)
    if operator == 'prob_avg':
        return .5 * pa + .5 * pb
    if operator == 'ent_prob':
        def confidence(p):
            return (1 + (p * p.clamp_min(1e-30).log()).sum(-1, keepdim=True) / math.log(p.shape[-1])).clamp(0, 1)
        wa, wb = confidence(pa), confidence(pb)
        total = wa + wb
        return torch.where(total > 0, (wa * pa + wb * pb) / total.clamp_min(1e-30), .5 * (pa + pb))
    raise ValueError(f'Unknown fusion {operator}')


def isolated_projector(d_s, d_t, seed, device):
    # Same full-feature linear map used in collab.distill, including d_t > 1024.
    # CPU initialization followed by .to() does not draw any CUDA randomness.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return nn.Linear(d_s, d_t).to(device)


def objective(z_s, h_s, z_t=None, h_t=None, projector=None, labels=None,
              *, ce_weight=0., kd_weight=1., mmd_weight=0., label_smoothing=0.):
    """Zero CE means CE is never evaluated and labels need not exist."""
    loss = z_s.sum() * 0.
    if ce_weight:
        if labels is None:
            raise ValueError('CE requires calibration labels')
        loss = loss + ce_weight * F.cross_entropy(z_s, labels, label_smoothing=label_smoothing)
    if kd_weight:
        loss = loss + kd_weight * 16. * F.kl_div(
            F.log_softmax(z_s / 4., dim=-1), F.softmax(z_t.detach() / 4., dim=-1), reduction='batchmean')
    if mmd_weight:
        loss = loss + mmd_weight * _mmd_rbf(
            projector(h_s.flatten(1)), h_t.detach().flatten(1),
            sigmas=(.5, 1., 2., 4.), normalize=True, labels=None)
    return loss


def optimizer(model, native, projector=None):
    if native['lr_scheduler'] != 'epoch_cosine' or native['scheduler_update'] != 'epoch_end' or native['warmup_epochs'] != 0:
        raise ValueError('Unsupported native scheduler')
    params = list(model.parameters()) + ([] if projector is None else list(projector.parameters()))
    cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
    return cls(params, lr=float(native['lr']), weight_decay=float(native['weight_decay']),
               eps=float(native['optimizer_eps']), betas=tuple(native['optimizer_betas']))


def cosine(opt, native, ep):
    for group in opt.param_groups:
        group['lr'] = float(native['lr']) * .5 * (1. + np.cos(np.pi * (ep + 1) / EPOCHS))


@torch.no_grad()
def evaluate(adapter, model, values, batch, device, features=False):
    model.eval()
    hs, zs = [], []
    for chunk in values.split(batch):
        h, z = adapter.forward(model, chunk.to(device))
        if features:
            hs.append(h.detach().flatten(1))
        zs.append(z.detach())
    return (torch.cat(hs) if features else None), torch.cat(zs)


def parity(z, reference, name, split):
    uid, y, pred = p45.prediction(reference['path'], name)
    if not np.array_equal(uid, np.asarray(split['trial_uid_test']).astype(str)) or not np.array_equal(y, split['y_test']):
        raise ValueError('Ordered reference split mismatch')
    mismatches = int(np.count_nonzero(z.argmax(-1).cpu().numpy() != pred))
    if mismatches:
        raise ValueError(f'{name} CE parity failed: {mismatches} argmax differences')
    return dict(argmax_mismatches=0, reference=reference['path'])


def prepare():
    """Audit registry-selected CE records, freeze recipe, code and source identities."""
    registry = p45.read(p45.REGISTRY)
    old = p45.read(p45.ROOT / 'frozen.json')
    import yaml
    ce = yaml.safe_load(p45.CE_PARAMETERS.read_text())
    if registry['parameter_sha256'] != f.digest(ce):
        raise ValueError('Registry CE parameters changed')
    records = {}
    for rec in registry['records']:
        if rec['dataset'] not in DATASETS or rec['model'] not in TEACHERS + STUDENTS:
            continue
        key = f"{rec['dataset']}:{rec['model']}:{rec['subject']}:{rec['seed']}"
        if key in records:
            raise ValueError('Duplicate registry record')
        ev = p45.verify_record(rec)
        native = ce[rec['dataset']][f.NAMES[rec['model']]]
        if rec['parameter_sha256'] != f.digest(native) or native['epochs'] != EPOCHS or native['seeds'] != list(SEEDS):
            raise ValueError('CE parameters/budget differ')
        records[key] = dict(rec, parameters=native, identity=ev['identity'])
    expected = {f'{d}:{n}:{s}:{z}' for d in DATASETS for n in TEACHERS + STUDENTS for s in range(9) for z in SEEDS}
    if set(records) != expected:
        raise ValueError('Incomplete CE registry')
    # Ensure frozen historical comparisons use the same registry-selected controls.
    for t in TEACHERS:
        for st in STUDENTS:
            for ds in DATASETS:
                for s in range(9):
                    for z in SEEDS:
                        prior = old['references'][p45.ref_key(t+'_'+st, ds, s, z)]['ce']
                        for n in (t, st):
                            current = records[f'{ds}:{n}:{s}:{z}']
                            if any(prior[n][k] != current[k] for k in ('path', 'predictions_sha256', 'evaluation_sha256', 'parameters')):
                                raise ValueError('Historical control identity differs')
    paths = {Path(__file__).resolve(), p45.REGISTRY, p45.CE_PARAMETERS, f.PROTOCOL,
             f.ROOT/'experiments/bidir/ce_rng_replay.py', f.ROOT/'experiments/bidir/fixed_fewshot.py',
             f.ROOT/'experiments/bidir/run_mirepnet_fewshot_8_30.py', f.ROOT/'collab/distill.py',
             f.ROOT/'data/loso_source.py'}
    for directory in ('models', 'configs/models', 'configs/datasets'):
        paths.update(p for p in (f.ROOT/directory).rglob('*') if p.suffix in ('.py', '.yaml'))
    doc = dict(name=NAME, protocol=old['protocol'], records=records, arms=ARMS,
               epochs=EPOCHS, seeds=SEEDS, second_seed_offset=SECOND_SEED_OFFSET,
               code_sha256={str(p.relative_to(f.ROOT)): f.sha(p) for p in sorted(paths)},
               source_registry_sha256=f.sha(p45.REGISTRY),
               pretrained_sha256={n: f.sha(config.weight_path(n)) for n in TEACHERS},
               fusion_operators=FUSIONS, feature_policy='full adapter penultimate flattened; Linear(d_s,d_t), no pooling',
               decision='Predeclared primary: final KD+MMD prob_avg vs 2xCE; positive lower CI supports gain, negative upper CI supports removal, otherwise inconclusive. Online and other fusions are fixed exploratory comparisons; no test selection. Unadjusted two-sided t CI, seeds averaged within subject first.')
    # JSON round trip makes tuples stable when comparing with a retained manifest.
    doc = json.loads(json.dumps(doc))
    path = require_external_output(EXT_ROOT/'manifest.json')
    if path.exists() and p45.read(path) != doc:
        raise ValueError('Existing experiment manifest changed; preserve it and use a new experiment version')
    f.write_json(path, doc)
    return doc


def manifest():
    doc = p45.read(EXT_ROOT/'manifest.json')
    if any(f.sha(f.ROOT/path) != digest for path, digest in doc['code_sha256'].items()):
        raise ValueError('Experiment source/configuration changed after freeze')
    return doc


def reference(doc, dataset, model, subject, seed):
    return doc['records'][f'{dataset}:{model}:{subject}:{seed}']


def unit_path(teacher, dataset, subject, seed, parity_only=False):
    return require_external_output(EXT_ROOT/('parity' if parity_only else 'units')/f'{teacher}_{dataset}_s{subject}_seed{seed}.json')


def all_units(parity_only=False):
    return [(t, ds, s, z) for t in TEACHERS for ds in DATASETS
            for s in (range(1) if parity_only else range(9)) for z in ((666,) if parity_only else SEEDS)]


def validated_unit(unit, doc, parity_only=False):
    path = unit_path(*unit, parity_only)
    if not path.exists():
        return None
    result = p45.read(path)
    if result['manifest_sha256'] != f.digest(doc) or tuple(result[k] for k in ('teacher','dataset','subject','seed')) != tuple(unit):
        raise ValueError('Completed unit identity differs; never silently retrain')
    logits = require_external_output(path.with_suffix('.npz'))
    if f.sha(logits) != result['logits_sha256']:
        raise ValueError('Completed logits changed/missing; never silently retrain')
    return result


def train_teacher(name, dataset, split, classes, seed, device, ref, protocol, orders, capture):
    started = time.monotonic()
    adapter, model, stream, initial = build_ce_replay(name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, x_test, preprocessing = f.prepare_input(name, dataset, split, adapter)
    native = ref['parameters']
    opt = optimizer(model, native)
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long, device=device)
    # Full FP32 trajectory, calibration-index ordered, retained in worker memory only.
    features, logits = None, None
    for ep, order in enumerate(orders):
        model.train()
        for rows in order.split(int(native['batch_size'])):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                h, z = adapter.forward(model, x_cal[rows].to(device))
            if capture:
                if features is None:
                    features = torch.empty(EPOCHS, len(labels), h.flatten(1).shape[1], device=device)
                    logits = torch.empty(EPOCHS, len(labels), classes, device=device)
                features[ep, rows] = h.detach().flatten(1)
                logits[ep, rows] = z.detach()
            loss = F.cross_entropy(z, labels[rows], label_smoothing=float(native['label_smoothing']))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), native['clip_grad_norm'])
            opt.step()
        cosine(opt, native, ep)
    feat_cal, z_cal = evaluate(adapter, model, x_cal, int(native['batch_size']), device, features=capture)
    _, z_test = evaluate(adapter, model, x_test, int(native['batch_size']), device)
    check = parity(z_test, ref, name, split)
    details = dict(initial=initial, preprocessing=preprocessing, native=native, parity=check,
                   feature_dim=None if feat_cal is None else feat_cal.shape[1],
                   parameters=sum(p.numel() for p in model.parameters()), wall_seconds=time.monotonic()-started)
    # No teacher weights, optimizer states, or targets are persisted.
    return dict(online=(features, logits), final=(feat_cal, z_cal), test=z_test), details


def build_student_initial(name, dataset, split, classes, seed, device, ref, protocol, independent):
    modified = copy.deepcopy(ref)
    if independent:
        # Independent seed is a declared control, so the retained seed's initial hash cannot apply.
        modified['identity'].pop('initial_hashes', None)
    return build_ce_replay(name, dataset, split, classes,
                           seed + (SECOND_SEED_OFFSET if independent else 0), device, modified, protocol)


def train_student(adapter, base, initial_stream, x_cal, x_test, labels, orders, native, arm, targets, seed, device):
    started = time.monotonic()
    model, stream = copy.deepcopy(base), copy.deepcopy(initial_stream)
    settings = ARMS[arm]
    # IFNet/ADFCNN constrained layers can mutate weights even in eval. Probe a
    # disposable copy so native CE sees exactly the retained initial state.
    with torch.no_grad():
        probe_model = copy.deepcopy(model).eval()
        h_probe, _ = adapter.forward(probe_model, x_cal[:2].to(device))
        del probe_model
    projector = None
    if settings['mmd']:
        projector = isolated_projector(h_probe.flatten(1).shape[1], targets['final'][0].shape[1], seed+910007, device)
    opt = optimizer(model, native, projector)
    # Mimics are never given labels, even though CE controls share this loop.
    y = torch.as_tensor(labels, dtype=torch.long, device=device) if settings['ce'] else None
    for ep, order in enumerate(orders):
        model.train()
        ht, zt = (targets['online'][0][ep], targets['online'][1][ep]) if settings['target'] == 'online' else targets['final']
        for rows in order.split(int(native['batch_size'])):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                h, z = adapter.forward(model, x_cal[rows].to(device))
            loss = objective(z, h, zt[rows] if settings['kd'] else None,
                             ht[rows] if settings['mmd'] else None, projector,
                             labels=None if y is None else y[rows], ce_weight=settings['ce'],
                             kd_weight=settings['kd'], mmd_weight=settings['mmd'],
                             label_smoothing=float(native['label_smoothing']))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {arm} loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], native['clip_grad_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError(f'Nonfinite {arm} gradient')
            opt.step()
        cosine(opt, native, ep)
    _, cal = evaluate(adapter, model, x_cal, int(native['batch_size']), device)
    _, test = evaluate(adapter, model, x_test, int(native['batch_size']), device)
    details = dict(wall_seconds=time.monotonic()-started, feature_dim=h_probe.flatten(1).shape[1],
                   model_parameters=sum(p.numel() for p in model.parameters()),
                   projector_parameters=0 if projector is None else sum(p.numel() for p in projector.parameters()),
                   projector_inference_parameters=0, loss=settings,
                   final_stream=stream.save() if hasattr(stream, 'offset') else dict(steps=len(orders)*math.ceil(len(labels)/native['batch_size'])))
    return dict(cal=centered(cal).cpu(), test=centered(test).cpu()), details


def accuracy(z, y):
    return float(np.mean(z.argmax(-1).cpu().numpy() == y)*100.)


def diagnostics(ce, peer, teacher, y):
    a, b, t = [v.argmax(-1).cpu().numpy() for v in (ce, peer, teacher)]
    return dict(teacher_agreement_percent=float(np.mean(b == t)*100),
                disagreement_with_ce_percent=float(np.mean(a != b)*100),
                rescue_count=int(np.sum((a != y) & (b == y))),
                corruption_count=int(np.sum((a == y) & (b != y))),
                logit_rms_ratio=float(rms(centered(peer))/rms(centered(ce)).clamp_min(1e-8)))


def run_unit(teacher, dataset, subject, seed, gpu, parity_only=False):
    started = time.monotonic()
    doc = manifest()
    unit = (teacher, dataset, subject, seed)
    retained = validated_unit(unit, doc, parity_only)
    if retained:
        return retained
    if unit not in all_units(parity_only):
        raise ValueError('Outside fixed experiment scope')
    if torch.__version__ != '2.1.0+cu118' or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError('Requires torch 2.1.0+cu118 and nice>=10')
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, doc['protocol'])
    if source.source_path.resolve() != Path('/data1/llx/BNCI2014001/wide_fre_band').resolve():
        raise ValueError('Pilot requires the canonical verified broadband source')
    refs = {n: reference(doc, dataset, n, subject, seed) for n in (teacher,)+STUDENTS}
    for n, ref in refs.items():
        p45.verify_record(ref)
        for field, value in (('source_manifest_sha256',source.source_manifest_sha256),
                             ('train_uid_sha256',f.uid_hash(cal_uids)),('test_uid_sha256',f.uid_hash(test_uids))):
            if ref['identity'][field] != value:
                raise ValueError(f'{n}: {field} differs from reference')
    gen = torch.Generator().manual_seed(seed+int(doc['protocol']['shuffle_seed_offset']))
    orders = [torch.randperm(len(split['y_cal']), generator=gen) for _ in range(EPOCHS)]
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    targets, teacher_details = train_teacher(teacher,dataset,split,classes,seed,device,refs[teacher],doc['protocol'],orders,not parity_only)
    teacher_logits = dict(cal=centered(targets['final'][1]).cpu(), test=centered(targets['test']).cpu())
    arrays = dict(cal_uids=np.asarray(cal_uids,dtype=str), test_uids=np.asarray(test_uids,dtype=str), y_test=split['y_test'],
                  Teacher_cal=teacher_logits['cal'].numpy(), Teacher_test=teacher_logits['test'].numpy())
    students = {}
    for st in STUDENTS:
        ref = refs[st]
        scores, details, initials = {'Teacher':teacher_logits}, {}, {}
        chosen = ('S_ce',) if parity_only else tuple(ARMS)
        for independent in (False, True):
            names = [a for a in chosen if ARMS[a]['independent'] == independent]
            if not names:
                continue
            adapter, base, stream, init = build_student_initial(st,dataset,split,classes,seed,device,ref,doc['protocol'],independent)
            x_cal, x_test, preprocessing = f.prepare_input(st,dataset,split,adapter)
            for arm in names:
                scores[arm], details[arm] = train_student(adapter,base,stream,x_cal,x_test,split['y_cal'],orders,
                                                        ref['parameters'],arm,targets,seed,device)
                initials[arm] = init
                if arm == 'S_ce':
                    details[arm]['parity'] = parity(scores[arm]['test'],ref,st,split)
                for partition, value in scores[arm].items():
                    arrays[f'{st}__{arm}__{partition}'] = value.numpy()
                print(f'[ARM] {teacher}/{st}/{dataset}/s{subject}/{seed} {arm} {details[arm]["wall_seconds"]:.1f}s',flush=True)
            del base, adapter, stream, x_cal, x_test
        result = dict(standalone={a:accuracy(z['test'],split['y_test']) for a,z in scores.items()},
                      details=details, initial=initials, native=ref['parameters'], preprocessing=preprocessing)
        if not parity_only:
            result['fusions'], result['mechanism'] = {}, {}
            ce = scores['S_ce']
            for peer in ('S_ce',)+PEERS:
                result['mechanism'][peer] = diagnostics(ce['test'],scores[peer]['test'],teacher_logits['test'],split['y_test'])
            for peer in PEERS:
                result['fusions'][peer] = {}
                for op in FUSIONS:
                    z = fusion_scores(ce['test'],scores[peer]['test'],ce['cal'],scores[peer]['cal'],op)
                    result['fusions'][peer][op] = dict(accuracy=accuracy(z,split['y_test']),
                        **diagnostics(ce['test'],z,teacher_logits['test'],split['y_test']))
        students[st] = result
    out = unit_path(*unit,parity_only)
    out.parent.mkdir(parents=True,exist_ok=True)
    npz = require_external_output(out.with_suffix('.npz'))
    tmp = npz.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(npz)
    result = dict(teacher=teacher,dataset=dataset,subject=subject,seed=seed,parity_only=parity_only,
                  manifest_sha256=f.digest(doc),logits_sha256=f.sha(npz),teacher_details=teacher_details,students=students,
                  source_manifest_sha256=source.source_manifest_sha256,train_uid_sha256=f.uid_hash(cal_uids),test_uid_sha256=f.uid_hash(test_uids),
                  wall_seconds=time.monotonic()-started, resources=dict(cpu_threads=torch.get_num_threads(),
                      interop_threads=torch.get_num_interop_threads(),dataloader_workers=0,nice=os.getpriority(os.PRIO_PROCESS,0),
                      thread_environment={k:os.environ[k] for k in THREAD_KEYS},gpu=gpu,torch=torch.__version__,cuda=torch.version.cuda))
    f.write_json(out,result)
    return result


def paired_ci(deltas):
    if len(deltas) != 9:
        raise ValueError('Paired inference requires exactly nine seed-averaged subjects')
    m = mean(deltas)
    hw = float(student_t.ppf(.975,8))*stdev(deltas)/3.
    return dict(mean=m,ci95=[m-hw,m+hw],df=8,subjects=9,
                win=sum(d>1e-10 for d in deltas),tie=sum(abs(d)<=1e-10 for d in deltas),loss=sum(d< -1e-10 for d in deltas),
                subject_deltas=deltas)


def aggregate(rows):
    if len(rows) != 27 or {(r['subject'],r['seed']) for r in rows} != {(s,z) for s in range(9) for z in SEEDS}:
        raise ValueError('Missing/duplicate subjects or seeds')
    seeds = {str(z):mean(r['accuracy'] for r in rows if r['seed']==z) for z in SEEDS}
    subjects = [mean(r['accuracy'] for r in rows if r['subject']==s) for s in range(9)]
    return dict(accuracy=mean(seeds.values()),by_seed=seeds,by_subject=subjects)


def gpu_snapshot():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True)
    processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    pids = {}
    for line in processes.splitlines():
        if ',' in line:
            uuid,pid = [v.strip() for v in line.split(',')]
            pids.setdefault(uuid,set()).add(int(pid))
    return [dict(index=int(i),uuid=u.strip(),util=int(v),free=int(m),pids=pids.get(u.strip(),set()))
            for i,u,v,m in (line.split(',') for line in rows.splitlines())]


def training_reservations():
    """Include unregistered CUDA workers, without changing any live process."""
    out = {}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            parts = path.read_bytes().decode().split('\0')
            if '--gpu' not in parts or not any('experiments.' in x or 'diagnostics.' in x for x in parts):
                continue
            if '--mode' in parts and parts[parts.index('--mode')+1] != 'unit':
                continue
            out[int(path.parent.name)] = int(parts[parts.index('--gpu')+1])
        except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeDecodeError,ValueError,IndexError):
            continue
    return out


def eligible_gpus(snapshot, reservations, active):
    registered = set().union(*(g['pids'] for g in snapshot)) if snapshot else set()
    # docs/gpu_dispatch_policy.md: ten workers shared across project queues.
    # Other users' compute PIDs govern GPU eligibility, not that project budget.
    if len(reservations) >= 10:
        return []
    used = {g for _,g,_,_ in active}  # one local worker/GPU also enforces CUDA registration wait
    eligible = []
    for g in snapshot:
        pending = sum(gpu==g['index'] and pid not in registered for pid,gpu in reservations.items())
        if g['index'] in used or g['free'] < 8192 or pending:
            continue
        if g['util'] < 100 or len(g['pids'])+pending < 3:
            eligible.append(g)
    return [g['index'] for g in sorted(eligible,key=lambda g:(g['util'], -g['free'],g['index']))]


def run_queue(workers=4,poll_seconds=10.,parity_only=False):
    if not 1 <= workers <= 4 or poll_seconds < 10 or poll_seconds > 60:
        raise ValueError('Requires 1..4 workers and 10..60 second polling')
    doc = prepare()
    if not parity_only and any(validated_unit(u,doc,True) is None for u in all_units(True)):
        raise RuntimeError('Run --parity-only first: four representative s0/666 units must pass')
    # Reject overlapping controllers for this experiment. Cross-controller resource lock
    # serializes the live snapshot and spawn with the existing shared tuning queue.
    queue_lock = require_external_output(EXT_ROOT/'queue.lock').open('a')
    fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending = [u for u in all_units(parity_only) if validated_unit(u,doc,parity_only) is None]
    active = []
    logdir = require_external_output(EXT_ROOT/'logs')
    logdir.mkdir(parents=True,exist_ok=True)
    queue_started = time.time()
    print(f'[QUEUE] pending={len(pending)} workers={workers} parity={parity_only}',flush=True)
    try:
        while pending or active:
            still = []
            for u,gpu,proc,lp in active:
                code = proc.poll()
                if code is None:
                    still.append((u,gpu,proc,lp))
                elif code != 0:
                    raise RuntimeError(f'Unit {u} failed ({code}):\n{lp.read_text()[-4000:]}')
                elif validated_unit(u,doc,parity_only) is None:
                    raise RuntimeError(f'Unit {u} exited without completion')
                else:
                    print(f'[COMPLETE] {u} remaining={len(pending)}',flush=True)
            active = still
            while pending and len(active)<workers:
                lockpath = require_external_output(RESULTS_ROOT/'bidir/tuning_resource_dispatch.lock')
                lockpath.parent.mkdir(parents=True,exist_ok=True)
                with lockpath.open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    snap,res = gpu_snapshot(),training_reservations()
                    choices = eligible_gpus(snap,res,active)
                    if not choices:
                        break
                    gpu = choices[0]
                    u = pending.pop(0)
                    lp = require_external_output(logdir/(('parity_' if parity_only else '')+'_'.join(map(str,u))+'.log'))
                    command = ['nice','-n','10',sys.executable,'-u','-B','-m',
                               'diagnostics.decoupled_kd_mmd_dual_experiment','--mode','unit',
                               '--teacher',u[0],'--dataset',u[1],'--subject',str(u[2]),'--seed',str(u[3]),'--gpu',str(gpu)]
                    if parity_only:
                        command.append('--parity-only')
                    with lp.open('w') as log:
                        proc = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=f.ROOT)
                    active.append((u,gpu,proc,lp))
                    # Record PID reservations immediately, prior to CUDA registration.
                    f.write_json(require_external_output(EXT_ROOT/'dispatch.json'),dict(time=time.time(),
                                 active=[dict(unit=a,gpu=b,pid=c.pid) for a,b,c,_ in active],
                                 snapshot=[{**g,'pids':sorted(g['pids'])} for g in snap]))
                    print(f'[LAUNCH] {u} cuda:{gpu} pid={proc.pid}',flush=True)
            if pending or active:
                time.sleep(poll_seconds)
    finally:
        # Only our own subprocesses, never unrelated jobs.
        for _,_,proc,_ in active:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        queue_lock.close()
    f.write_json(require_external_output(EXT_ROOT/('parity_queue.json' if parity_only else 'sweep_queue.json')),
                 dict(started_unix=queue_started,wall_seconds=time.time()-queue_started,workers=workers,poll_seconds=poll_seconds))
    if not parity_only:
        export_report()


def historical_cell(teacher,student,dataset,doc):
    """Verify retained predictions/UIDs, never substitute summary values for missing folds."""
    from experiments.bidir import wcc_fixed_kdw050_all45_protocol as w
    pair = teacher+'_'+student
    basepath = REPORTS_ROOT/'all45_nocam_vs_kd_100_v1/summary.json'
    fixedpath = REPORTS_ROOT/'wcc_fixed_kdw050_all45_100_v1/summary.json'
    basemap = {(c['pair'],c['dataset']):c for c in p45.read(basepath)['cells']} if basepath.exists() else {}
    result = {}
    for label,arm in (('Direct fc KD','direct_fc_kd_gated'),('Aux-FC Folded','aux_fc_kd_folded'),('WCC Fixed (K×T)',w.ARM)):
        rows,sources = [],[]
        for s in range(9):
            for z in SEEDS:
                sr = reference(doc,dataset,student,s,z)
                if label.startswith('WCC'):
                    path = w.folder(w.job(pair,dataset,w.ARM,s,z,False))/'evaluation.json'
                    rec = p45.source_record(path) if path.exists() else None
                else:
                    prior = [r for r in basemap.get((pair,dataset),{}).get('rows',{}).get(arm,[]) if (r['subject'],r['seed'])==(s,z)]
                    if len(prior)>1:
                        raise ValueError('Duplicate historical fold')
                    rec = prior[0]['source'] if prior else None
                if rec is None:
                    continue
                ev = p45.verify_record(rec)
                uid,y,pred = p45.prediction(rec['path'],student)
                if label != 'Direct fc KD':
                    with np.load(Path(rec['path']).with_name('predictions.npz'),allow_pickle=False) as saved:
                        # Native student and folded output coexist; comparing the
                        # main head here would silently mislabel the baseline.
                        pred = saved[student+'_folded']
                measured = ev['models'][student]
                expected_accuracy = (measured['accuracy'] if label == 'Direct fc KD' else
                                     measured['folded']['accuracy'] if 'folded' in measured else measured['folded_acc'])
                if float(np.mean(y==pred)*100) != expected_accuracy:
                    raise ValueError('Historical metric differs from retained output predictions')
                ru,ry,_ = p45.prediction(sr['path'],student)
                if not np.array_equal(uid,ru) or not np.array_equal(y,ry):
                    raise ValueError('Historical ordered test split mismatch')
                identity = ev['identity']
                for field in ('source_manifest_sha256','train_uid_sha256','test_uid_sha256'):
                    if identity[field] != sr['identity'][field]:
                        raise ValueError('Historical source/split differs')
                actual = identity['parameters'].get(student, identity['parameters'].get('student'))
                if actual != sr['parameters']:
                    raise ValueError('Historical student native recipe differs')
                rows.append(dict(subject=s,seed=z,accuracy=float(np.mean(y==pred)*100)))
                sources.append(rec)
        result[label] = dict(available=len(rows)==27,completed=len(rows),sources=sources,
                             stats=aggregate(rows) if len(rows)==27 else None)
    result['report_sources'] = {str(p):f.sha(p) for p in (basepath,fixedpath) if p.exists()}
    return result


def export_report():
    doc = manifest()
    units = [validated_unit(u,doc) for u in all_units()]
    if any(u is None for u in units):
        raise RuntimeError(f'Incomplete sweep: {sum(u is not None for u in units)}/108 units; no incomplete averages published')
    cells, csv_rows = [],[]
    for teacher in TEACHERS:
        for student in STUDENTS:
            for dataset in DATASETS:
                cohort = [d for d in units if (d['teacher'],d['dataset'])==(teacher,dataset)]
                historical = historical_cell(teacher,student,dataset,doc)
                stats = {}
                for arm in ('Teacher',)+tuple(ARMS):
                    stats[arm] = aggregate([dict(subject=d['subject'],seed=d['seed'],accuracy=d['students'][student]['standalone'][arm]) for d in cohort])
                for peer in PEERS:
                    for op in FUSIONS:
                        stats[f'S_ce+{peer}/{op}'] = aggregate([dict(subject=d['subject'],seed=d['seed'],accuracy=d['students'][student]['fusions'][peer][op]['accuracy']) for d in cohort])
                for label in ('Direct fc KD','Aux-FC Folded','WCC Fixed (K×T)'):
                    if historical[label]['available']:
                        stats[label] = historical[label]['stats']
                paired = {}
                for timing in ('final','online'):
                    for op in FUSIONS:
                        key = f'S_ce+S_mimic_kdmmd_{timing}/{op}'
                        comparisons = {'vs_ce':'S_ce','vs_2xce':f'S_ce+S_ce2/{op}',
                            'vs_joint':'S_joint_final','vs_kd':f'S_ce+S_mimic_kd_{timing}/{op}',
                            'vs_wcc':'WCC Fixed (K×T)','vs_teacher_ensemble':f'S_ce+Teacher/{op}'}
                        paired[key] = {label:paired_ci([a-b for a,b in zip(stats[key]['by_subject'],stats[other]['by_subject'])]) if other in stats else None for label,other in comparisons.items()}
                mechanisms = {arm:{k:mean(d['students'][student]['mechanism'][arm][k] for d in cohort)
                                   for k in cohort[0]['students'][student]['mechanism'][arm]} for arm in ('S_ce',)+PEERS}
                stability = {key:dict(seed_deltas={str(z):stats[key]['by_seed'][str(z)]-stats['S_ce']['by_seed'][str(z)] for z in SEEDS}) for key in paired}
                costs = {arm:{k:mean(d['students'][student]['details'][arm][k] for d in cohort)
                              for k in ('wall_seconds','model_parameters','projector_parameters')} for arm in ARMS}
                cell = dict(teacher=teacher,student=student,dataset=dataset,stats=stats,paired=paired,
                            mechanisms=mechanisms,stability=stability,costs=costs,historical=historical)
                cells.append(cell)
                for key,value in stats.items():
                    csv_rows.append(dict(teacher=teacher,student=student,dataset=dataset,method=key,accuracy_percent=value['accuracy']))
    common = set.intersection(*(set(c['stats']) for c in cells))
    overall = {key:mean(c['stats'][key]['accuracy'] for c in cells) for key in sorted(common)}
    # Same subjects recur in all 12 cells: average cell deltas within each subject,
    # then use n=9. Do not claim 108 independent subjects.
    overall_paired = {key:{cmp:paired_ci([mean(c['paired'][key][cmp]['subject_deltas'][s] for c in cells) for s in range(9)])
                                if all(c['paired'][key][cmp] is not None for c in cells) else None
                          for cmp in cells[0]['paired'][key]} for key in cells[0]['paired']}
    summary = dict(name=NAME,complete_cells=12,teacher_units=108,student_training_runs=2268,
                   aggregation='Accuracy (%): equal subjects within seed, then seeds 666,667,668. Overall equal 12 cells. Paired deltas seed-average within subject; t(df=8), unadjusted 95% CI.',
                   manifest_sha256=f.digest(doc),manifest_path=str(EXT_ROOT/'manifest.json'),
                   overall=overall,overall_paired=overall_paired,
                   overall_mechanisms={arm:{k:mean(c['mechanisms'][arm][k] for c in cells) for k in cells[0]['mechanisms'][arm]} for arm in ('S_ce',)+PEERS},
                   compute=dict(worker_wall_seconds=sum(u['wall_seconds'] for u in units),
                                teacher_wall_seconds=sum(u['teacher_details']['wall_seconds'] for u in units),
                                student_wall_seconds=sum(c['costs'][a]['wall_seconds']*27 for c in cells for a in ARMS),
                                queue=p45.read(EXT_ROOT/'sweep_queue.json') if (EXT_ROOT/'sweep_queue.json').exists() else None),
                   cells=cells,decision=doc['decision'])
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    f.write_json(require_report_output(REPORT_DIR/'summary.json'),summary)
    with require_report_output(REPORT_DIR/'summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=('teacher','student','dataset','method','accuracy_percent'))
        writer.writeheader()
        writer.writerows({**r,'accuracy_percent':f"{r['accuracy_percent']:.2f}"} for r in csv_rows)
    lines = ['# Decoupled KD + MMD dual-student pilot','',summary['aggregation'],'',
        'All teacher and native student CE replays passed 0 argmax mismatch. Full FP32 teacher training trajectories were captured before each optimizer update, indexed by calibration row. Final targets use eval/no_grad. No trained weights, projectors, optimizer states or teacher targets were saved.',
        '', 'CBraMod adapter features are 17,600-D; MIRepNet 256-D. Student dimensions: IFNet 512, EEGNet 496, ADFCNN 552. Full Linear(d_s,d_t) matches collab/distill.py; no pooling or test-fitted projection. Projector initialization uses a separate RNG fork. ADFCNN scores are class-centered LogSoftmax, equivalent to centered pre-LogSoftmax logits.',
        '', 'Mimics receive no calibration labels; CE is never evaluated. All five operators are fixed, use no test labels, and only cal_rms_sum fits a calibration RMS scalar. Every operator is applied identically to 2xCE and teacher ensembles. Test diagnostics below are post-hoc descriptions, not selection criteria.',
        '', 'Primary comparison: final KD+MMD prob_avg versus 2xCE. Other comparisons are exploratory; CIs are unadjusted. The teacher ensemble is a large+small reference, not a guaranteed upper bound. 2xCE matches two student backbones and updates, but KD+MMD additionally costs a training-only projector and teacher preparation.',
        '', '## Overall accuracy (%)','', '| Method | Accuracy |','|---|---:|']
    for key in ['Teacher',*ARMS,'Direct fc KD','Aux-FC Folded','WCC Fixed (K×T)']:
        if key in overall:
            lines.append(f'| {key} | {overall[key]:.2f} |')
    lines += ['', '| Peer added to S_ce | raw_sum | cal_rms_sum | unit_norm_sum | prob_avg | ent_prob |','|---|---:|---:|---:|---:|---:|']
    for peer in PEERS:
        lines.append('| '+peer+' | '+' | '.join(f'{overall[f"S_ce+{peer}/{op}"]:.2f}' for op in FUSIONS)+' |')
    for c in [None]+cells:
        title = 'Overall: cells averaged within each repeated subject (n=9)' if c is None else f"{c['teacher']} / {c['student']} / {c['dataset']}"
        pairs = overall_paired if c is None else c['paired']
        lines += ['', '## '+title,'', '| Timing / fusion | vs CE | vs 2xCE | vs joint | MMD vs KD | vs WCC | vs teacher ensemble |','|---|---|---|---|---|---|---|']
        for timing in ('final','online'):
            for op in ('prob_avg','cal_rms_sum','raw_sum'):
                values=pairs[f'S_ce+S_mimic_kdmmd_{timing}/{op}']
                def fmt(v):
                    return 'unavailable' if v is None else f"{v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]; {v['win']}/{v['tie']}/{v['loss']}"
                lines.append('| '+timing+' / '+op+' | '+' | '.join(fmt(values[k]) for k in ('vs_ce','vs_2xce','vs_joint','vs_kd','vs_wcc','vs_teacher_ensemble'))+' |')
        if c is not None:
            lines += ['', '| Standalone/reference | Accuracy (%) |','|---|---:|']
            for key in ['Teacher',*ARMS,'Direct fc KD','Aux-FC Folded','WCC Fixed (K×T)']:
                lines.append(f"| {key} | {c['stats'][key]['accuracy']:.2f} |" if key in c['stats'] else f'| {key} | unavailable |')
    lines += ['', '## Mechanism diagnostics (12-cell means)','',
              '| Arm | Teacher agreement (%) | Disagreement with CE (%) | Rescue / unit | Corruption / unit | Test RMS / CE |',
              '|---|---:|---:|---:|---:|---:|']
    for arm,d in summary['overall_mechanisms'].items():
        lines.append(f"| {arm} | {d['teacher_agreement_percent']:.2f} | {d['disagreement_with_ce_percent']:.2f} | {d['rescue_count']:.2f} | {d['corruption_count']:.2f} | {d['logit_rms_ratio']:.3f} |")
    primary=overall_paired['S_ce+S_mimic_kdmmd_final/prob_avg']['vs_2xce']
    verdict = 'supports a gain over 2xCE' if primary['ci95'][0]>0 else ('supports removal relative to 2xCE' if primary['ci95'][1]<0 else 'is inconclusive versus 2xCE')
    lines += ['', '## Predeclared decision and limits','',f'The primary comparison {verdict}. No fusion or target timing was selected using test scores. Positive ensemble gains alone do not establish transferred knowledge: compare 2xCE, pure KD, joint training, teacher agreement, rescue/corruption, and compute. RBF MMD matches marginal feature distributions and does not establish samplewise feature alignment.',
              '', 'Intervals are unadjusted and use nine repeated subjects. Teacher/student targets and features are not standardized beyond the requested MMD L2 normalization; projector/backbone share gradient clipping, an alternative explanation for MMD differences. Seed deltas, all five fusions, full paired comparisons, costs, sources and fold identities are in summary.json and external unit records.',
              '', f"Measured worker wall time: {summary['compute']['worker_wall_seconds']:.1f}s (sum over workers). Manifest: `{EXT_ROOT/'manifest.json'}`. Compact calibration/test logits and unit metrics are external; reports remain unstaged."]
    require_report_output(REPORT_DIR/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'[REPORT] {REPORT_DIR}',flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('prepare','unit','queue','report'),default='queue')
    parser.add_argument('--parity-only',action='store_true')
    parser.add_argument('--teacher',choices=TEACHERS)
    parser.add_argument('--dataset',choices=DATASETS)
    parser.add_argument('--subject',type=int)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--poll-seconds',type=float,default=10.)
    args=parser.parse_args()
    if args.mode=='prepare':
        prepare()
    elif args.mode=='unit':
        run_unit(args.teacher,args.dataset,args.subject,args.seed,args.gpu,args.parity_only)
    elif args.mode=='queue':
        run_queue(args.workers,args.poll_seconds,args.parity_only)
    else:
        export_report()


if __name__=='__main__':
    main()
