"""Fixed-rule teacher-timescale worker on the run_repair_eight DML-DS kernel.

Modes (big model = index 0):
  none            : unchanged kernel (with parameter overrides such as big_ce_joint).
  converge_gate   : once the big model's epoch training accuracy reaches the threshold for
                    N consecutive epochs, its DS and student->big KL weights become 0 from
                    the next epoch on (it keeps its main CE).
  converge_freeze : same trigger, then the big model is frozen (eval mode, no optimizer step);
                    the small model keeps learning from the fixed teacher.
  cos_gate        : every batch, the big model's DS+KL objective is scaled by
                    max(0, cos(g_CE, g_aux)) measured on its trainable backbone (stop-grad).
Until a trigger fires, converge_* are bit-identical to the original kernel (checked by smoke parity).
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score

import config
from collab.dml_ds_heads import build_heads
from collab.post_at_pilot import backbone_parameters
from experiments.bidir import teacher_gate_protocol as protocol
from experiments.bidir.nine_tuning_protocol import digest, sha, write_json
from experiments.bidir.repair_eight_losses import losses as repair_losses, linear_ramp
from experiments.bidir.run_repair_eight import hash_state, check_initial, inner_split, make_adapter
from experiments.bidir.run_dml_dynamics_diag import gradient_probe, _flat, _cosine
from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    ModelRNG, STUDENT_OFFSET, atomic_torch, data_for, prepare_teacher, uid_hash)
from experiments.storage import require_external_output


def big_objective(outputs, labels, alpha, weight, temperature):
    """Explicit big-side DML-DS objective: CE, and the auxiliary DS+KL part."""
    own, peer = outputs[0], outputs[1]
    ce = F.cross_entropy(own[0], labels)
    ds = torch.stack([F.cross_entropy(z, labels) for z in own[1:]]).mean()
    kl = F.kl_div(F.log_softmax(own[0] / temperature, dim=-1),
                  F.softmax(peer[0].detach() / temperature, dim=-1), reduction='batchmean') * temperature ** 2
    return ce, alpha * ds + weight * kl


def run(spec, cfg, frozen, gpu, out, smoke=False, stop_after=None, force_trigger_after=None):
    p = spec['parameters']; legacy = p['training_implementation'] in ('pair', 'attention_all', 'repair_legacy')
    mode, rule = spec['mode'], spec['trigger']
    if p['method'] != 'dml_ds': raise ValueError('The pilot covers DML-DS recipes only')
    if mode not in protocol.MODES: raise ValueError('Unknown mode')
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        raise RuntimeError('Expected one intra-op and inter-op CPU thread')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed = spec['seed']
    random.seed(seed); np.random.seed(seed)
    big, small = spec['pair'].split('_')
    for item in frozen['weights'].values():
        stat = Path(item['path']).stat()
        if stat.st_size != item['bytes'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError('Official pretrained weights changed')
    source, outer, cal_uid, test_uid = data_for(spec['dataset'], spec['subject'], seed, cfg)
    context = frozen['references'][f"{spec['pair']}:{spec['dataset']}:{spec['subject']}:{seed}"]
    reference = context['source_identity']
    if (source.source_manifest_sha256 != reference['source_manifest_sha256'] or
            uid_hash(cal_uid) != reference['train_uid_sha256'] or uid_hash(test_uid) != reference['test_uid_sha256']):
        raise ValueError('Outer source or calibration/test split differs from the matched historical result')
    if smoke and spec['phase'] != 'search': raise ValueError('Smoke runs must stay inside calibration data')
    split = inner_split(outer, seed, cfg, spec['phase'])
    classes = int(config.load_dataset_config(spec['dataset'])['num_classes'])
    channels = split['x_cal_raw'].shape[1]
    bt, st = dict(cfg['teacher_training'][big]), dict(cfg['student_training'][small])
    batch = int(bt['batch_size']) if spec.get('batch_size', 'native') == 'native' else int(spec['batch_size'])
    bt['batch_size'] = batch
    st['lr'] = float(spec.get('student_lr', st['lr']))
    st['weight_decay'] *= float(spec.get('student_wd_scale', 1.))
    alphas = (spec.get('alpha_big', spec['alpha']), spec['alpha'])
    weights = (spec.get('weight_big', spec['weight']), spec['weight'])
    names = (big, small)
    probe_epochs = set(spec['probe_epochs'])
    models, adapters, heads, model_rng, head_rng, inputs, evaluation, preprocessing = [], [], [], [], [], [], [], []
    try:
        if legacy:
            from experiments.bidir.run_dml_ds_cross_hfd_all import make_models
            adapters,models,heads,unused,legacy_opts=make_models(spec['dataset'],spec['pair'],channels,classes,cfg,seed,device)
            unused.close()
            for opt in legacy_opts:opt.param_groups.pop()
            inputs=[adapters[0].preprocess(split['x_cal_raw']),adapters[1].preprocess(split['x_cal_raw'])]
            evaluation=[adapters[0].preprocess(split['x_test_raw']),adapters[1].preprocess(split['x_test_raw'])]
            preprocessing=[dict(policy='configured_native_adapter_no_EA')]*2
        else:
            for name in names:
                model_seed = seed if name == big else seed + STUDENT_OFFSET[name]
                adapter = make_adapter(name, spec['dataset'], channels, device)
                torch.manual_seed(model_seed); torch.cuda.manual_seed_all(model_seed)
                model = adapter.build(classes)
                models.append(model); adapters.append(adapter)
                model_rng.append(ModelRNG(model_seed + 40001, device))
                torch.manual_seed(model_seed + 50021); torch.cuda.manual_seed_all(model_seed + 50021)
                heads.append(build_heads(model, name, classes).to(device))
                head_rng.append(ModelRNG(model_seed + 60013, device))
                if name == 'mirepnet':
                    a, b, ea = prepare_teacher(spec['dataset'], split, adapter)
                    preprocessing.append({'policy': '8_30Hz_train_only_EA_pad45', 'ea_sha256': ea})
                else:
                    a, b = split['x_cal_raw'], split['x_test_raw']
                    preprocessing.append({'policy': 'configured_native_adapter_no_EA'})
                inputs.append(adapter.preprocess(a)); evaluation.append(adapter.preprocess(b))
        if small == 'ifnet':
            model = models[1]
            if (not model.use_filter_bank or model.radix != 2 or len(model.stem.tconv) != 2 or
                    inputs[1].shape[1] != channels*2 or model.stem.sconv.conv.groups != 2):
                raise ValueError('IFNet must retain both complete frequency branches')
        backbones = [[x for x in backbone_parameters(m, n) if x.requires_grad] for m, n in zip(models, names)]
        identity = {'source_manifest_sha256': source.source_manifest_sha256,
            'outer_calibration_uid_sha256': uid_hash(cal_uid), 'outer_test_uid_sha256': uid_hash(test_uid),
            'train_uid_sha256': uid_hash(split['trial_uid_cal'].tolist()),
            'evaluation_uid_sha256': uid_hash(split['trial_uid_test'].tolist()),
            'train_count': len(split['y_cal']), 'evaluation_count': len(split['y_test']),
            'channels': channels, 'classes': classes, 'batch_size': batch,
            'big_training': bt, 'small_training': st, 'preprocessing': preprocessing,
            'directional_loss_parameters': {'big_DS': alphas[0], 'small_DS': alphas[1],
                'big_from_small_KL': weights[0], 'small_from_big_KL': weights[1], 'temperature': spec['temperature']},
            'initial_model_sha256': [hash_state(m,legacy) for m in models],
            'initial_head_sha256': [hash_state(h,legacy) for h in heads],
            'resolved_model_config': [json.loads(json.dumps(a.cfg, default=str)) for a in adapters],
            'input_shapes': [list(x.shape) for x in inputs], 'cpu_threads': 1, 'num_workers': 0,
            'test_data_used_for_selection': False, 'per_epoch_test_evaluation': False,
            'smoke': smoke, 'selection': 'fixed_terminal_epoch'}
        check_initial(identity,context,legacy)
        identity.update(repair_parameters=p, condition=spec['condition'], mode=mode, trigger=rule,
                        force_trigger_after=force_trigger_after,
                        initialization_path='legacy_global_rng' if legacy else 'native_independent_rng',
                        independent_model_and_head_rng=not legacy)
        result_path = out / 'evaluation.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result.get('runtime_job',result['job']) != spec or result['identity'] != identity or result['predictions_sha256'] != sha(out/'predictions.npz'):
                raise ValueError('Retained result identity differs')
            return
        opts = legacy_opts if legacy else []
        if not legacy:
            for side,(model,head,training) in enumerate(zip(models,heads,(bt,st))):
                cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[training['optimizer']]
                multiplier=p['student_head_lr_multiplier'] if side==1 else 1.
                if multiplier==1.:
                    groups=list(model.parameters())+list(head.parameters())
                else:
                    groups=[dict(params=list(model.parameters()),lr_scale=1.),
                            dict(params=list(head.parameters()),lr=float(training['lr'])*multiplier,lr_scale=multiplier)]
                opts.append(cls(groups,lr=float(training['lr']),weight_decay=float(training['weight_decay'])))
        epochs = 2 if smoke else 100
        generator = torch.Generator().manual_seed(seed + 100003)
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        start, history, dynamics, triggered, streak = 0, [], [], None, 0
        state_path = out/'training_state.pt'
        if state_path.exists():
            saved = torch.load(state_path, map_location='cpu', weights_only=False)
            if saved['job'] != spec or saved['identity'] != identity:
                raise ValueError('Resume identity differs')
            for objects, key in ((models,'models'), (heads,'heads'), (opts,'optimizers')):
                for obj, value in zip(objects, saved[key]): obj.load_state_dict(value)
            for objects, key in ((model_rng,'model_rng'), (head_rng,'head_rng')):
                for obj, value in zip(objects, saved[key]): obj.load(value)
            generator.set_state(saved['sampler_rng'])
            random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'],device)
            start, history, dynamics = saved['epoch'], saved['history'], saved['dynamics']
            triggered, streak = saved['triggered'], saved['streak']
        for epoch in range(start, epochs):
            gated = mode == 'converge_gate' and triggered is not None
            frozen_big = mode == 'converge_freeze' and triggered is not None
            active_p = dict(p, alpha_teacher=0., lambda_teacher_from_student=0.) if gated else p
            active_alphas = (0. if gated else alphas[0], alphas[1])
            for module in models + heads: module.train()
            if frozen_big: models[0].eval(); heads[0].eval()
            sums, seen = np.zeros(2), 0
            loss_epoch=31 if smoke else epoch+1
            train_correct, train_entropy = np.zeros(2), np.zeros(2)
            clip_norms, gates = [[], []], []
            probe = None
            order = torch.randperm(len(labels), generator=generator)
            for index, rows in enumerate(order.split(batch)):
                y = labels[rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
                outputs = []
                if legacy:
                    logits=[]
                    for i,(adapter,model,x) in enumerate(zip(adapters,models,inputs)):
                        with torch.no_grad() if (frozen_big and i == 0) else nullcontext():
                            logits.append(adapter.forward(model,x[rows].to(device))[1])
                    outputs=[]
                    for i,z in enumerate(logits):
                        with torch.no_grad() if (frozen_big and i == 0) else nullcontext():
                            outputs.append([z]+heads[i](len(rows)))
                else:
                    for i, (adapter, model, x) in enumerate(zip(adapters, models, inputs)):
                        with torch.no_grad() if (frozen_big and i == 0) else nullcontext():
                            with model_rng[i].use(): _, z = adapter.forward(model, x[rows].to(device))
                            with head_rng[i].use(): outputs.append([z]+heads[i](len(rows)))
                if any(len(side)!=3 or any(z.shape!=(len(rows),classes) for z in side) for side in outputs):
                    raise ValueError('Main/DS classifiers must output one prediction per full trial')
                losses = repair_losses(outputs,y,active_p,loss_epoch)
                if smoke and epoch == 0 and index == 0 and spec['weight']:
                    for i in range(2):
                        grad = torch.autograd.grad(losses[i], outputs[1-i][0], retain_graph=True, allow_unused=True)[0]
                        if grad is not None: raise RuntimeError('Peer prediction target was not detached')
                with torch.no_grad():
                    for i in range(2):
                        logp = F.log_softmax(outputs[i][0].float(), dim=-1)
                        train_correct[i] += float((outputs[i][0].argmax(1) == y).sum()); train_entropy[i] += float(-(logp.exp()*logp).sum())
                scale = linear_ramp(loss_epoch,p['kl_warmup_epochs'],p['kl_ramp_epochs'])
                if index == 0 and (smoke or epoch+1 in probe_epochs) and p['student_aux_weights']==[1,1] and not frozen_big:
                    probe = [gradient_probe(outputs, y, i, backbones[i], active_alphas[i] if i == 0 else alphas[i],
                                            (0. if gated and i == 0 else weights[i])*scale, spec['temperature']) for i in range(2)]
                if mode == 'cos_gate':
                    ce0, aux0 = big_objective(outputs, y, alphas[0], weights[0]*scale, spec['temperature'])
                    if aux0.requires_grad:
                        g_ce = _flat(torch.autograd.grad(ce0, backbones[0], retain_graph=True, allow_unused=True), backbones[0])
                        g_aux = _flat(torch.autograd.grad(aux0, backbones[0], retain_graph=True, allow_unused=True), backbones[0])
                        c = _cosine(g_ce, g_aux); gate = max(0., c) if c is not None else 0.
                    else:
                        gate = 0.
                    gates.append(gate)
                    losses = [ce0 + gate * aux0, losses[1]]
                loss = losses[1] if frozen_big else sum(losses)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite DML-DS loss')
                loss.backward()
                for head, alpha in zip(heads, active_alphas):
                    if not alpha:
                        for parameter in head.parameters(): parameter.grad = None
                for side, opt in enumerate(opts):
                    if side == 0 and frozen_big:
                        clip_norms[side].append(0.); continue
                    norm = torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g['params']], 1.)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                    clip_norms[side].append(float(norm))
                    opt.step()
                sums += np.asarray([float(x.detach()) for x in losses])*len(rows); seen += len(rows)
                if smoke and index == 1: break
            for opt, training in zip(opts, (bt, st)):
                for group in opt.param_groups:
                    group['lr'] = float(training['lr'])*group.get('lr_scale',1.)*.5*(1+np.cos(np.pi*(epoch+1)/epochs))
            big_train_acc = train_correct[0]/seen*100
            streak = streak + 1 if big_train_acc >= rule['train_accuracy_percent'] else 0
            if mode in ('converge_gate', 'converge_freeze') and triggered is None:
                if streak >= rule['consecutive_epochs'] or (smoke and force_trigger_after == epoch+1):
                    triggered = epoch + 1  # takes effect from the next epoch
            record = {'epoch': epoch+1, 'gated': gated, 'frozen_big': frozen_big, 'triggered_after_epoch': triggered,
                'train': [{'accuracy': train_correct[i]/seen*100, 'entropy': train_entropy[i]/seen,
                           'mean_objective': float(sums[i]/seen)} for i in range(2)],
                'preclip_grad_norm': [{'mean': float(np.mean(v)), 'clipped_fraction': float(np.mean(np.asarray(v) > 1.))} for v in clip_norms],
                'cos_gate': {'mean': float(np.mean(gates)), 'zero_fraction': float(np.mean(np.asarray(gates) == 0.))} if gates else None,
                'gradient_probe': probe}
            if smoke:
                record['model_sha256'] = [hash_state(m,legacy) for m in models]
                record['head_sha256'] = [hash_state(h,legacy) for h in heads]
            dynamics.append(record)
            history.append({'epoch':epoch+1, 'mean_losses':(sums/seen).tolist(),
                            'learning_rates':[[g['lr'] for g in opt.param_groups] for opt in opts],
                            'optimizer_updates': int(np.ceil(len(labels)/batch)) if not smoke else index+1})
            if (epoch+1)%cfg['checkpoint_interval']==0 or epoch+1==epochs or stop_after==epoch+1:
                atomic_torch(state_path, {'job':spec,'identity':identity,'epoch':epoch+1,
                    'models':[m.state_dict() for m in models], 'heads':[h.state_dict() for h in heads],
                    'optimizers':[o.state_dict() for o in opts], 'model_rng':[r.save() for r in model_rng],
                    'head_rng':[r.save() for r in head_rng], 'sampler_rng':generator.get_state(),
                    'history':history,'dynamics':dynamics,'triggered':triggered,'streak':streak,
                    'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                    'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)})
            write_json(out/'progress.json', {'epoch':epoch+1,'epochs':epochs,'gpu':gpu,'job':spec})
            print(f"{spec['pair']} {spec['dataset']} {spec['condition']} subject={spec['subject']} seed={seed} "
                  f"epoch={epoch+1}/{epochs} big_train={big_train_acc:.1f} triggered={triggered}", flush=True)
            if stop_after and epoch+1 >= stop_after: return
        hashes = [hash_state(m,legacy) for m in models]
        head_hashes = [hash_state(h,legacy) for h in heads]
        for head in heads: head.close()
        predictions = {}
        for name, adapter, model, x in zip(names, adapters, models, evaluation):
            model.eval(); parts = []
            with torch.no_grad():
                for pos in range(0,len(x),batch):
                    parts.append(adapter.forward(model,x[pos:pos+batch].to(device))[1].argmax(1).cpu())
            predictions[name] = torch.cat(parts).numpy()
        tmp = out/'predictions.tmp.npz'
        np.savez_compressed(tmp, uids=np.asarray(split['trial_uid_test'],dtype=str), y=split['y_test'], **predictions)
        tmp.replace(out/'predictions.npz')
        result = {'job':spec,'identity':identity,'epochs':epochs,
            'evaluation_scope':'validation' if spec['phase']=='search' else 'test',
            'method':spec['condition'], 'teacher_trigger_epoch': triggered, 'predictions_sha256':sha(out/'predictions.npz'),
            'final_model_sha256':hashes,'final_head_sha256':head_hashes,'models':{name:{'accuracy':float(np.mean(v==split['y_test'])*100),
                'balanced_accuracy':float(balanced_accuracy_score(split['y_test'],v)*100)} for name,v in predictions.items()}}
        write_json(out/'training.json', {'job':spec,'identity':identity,'history':history,'dynamics':dynamics})
        write_json(result_path,result)
        state_path.unlink(missing_ok=True)
    finally:
        for h in heads: h.close()


def parity(spec, cfg, frozen, gpu, out):
    """Two calibration-only epochs without a trigger must equal run_repair_eight.run bit for bit."""
    from experiments.bidir.run_repair_eight import run as original
    reference = out/'original_reference'; reference.mkdir(exist_ok=True)
    original(spec, cfg, frozen, gpu, reference, True)
    a, b = [json.loads((d/'evaluation.json').read_text()) for d in (out, reference)]
    for key in ('final_model_sha256', 'final_head_sha256', 'models'):
        if a[key] != b[key]: raise ValueError('Teacher-gate kernel differs from the original before any trigger: ' + key)
    with np.load(out/'predictions.npz', allow_pickle=False) as x, np.load(reference/'predictions.npz', allow_pickle=False) as y:
        for name in x.files: np.testing.assert_array_equal(x[name], y[name])
    write_json(out/'baseline_parity.json', dict(status='passed', condition=spec['condition'], mode=spec['mode'],
        checks=['identical final model weights', 'identical DS-head weights', 'identical predictions'],
        reference_kernel='experiments.bidir.run_repair_eight.run'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True); parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--stop-after', type=int)
    parser.add_argument('--baseline-parity', action='store_true'); parser.add_argument('--force-trigger-after', type=int)
    parser.add_argument('--resource-marker', default='')
    args = parser.parse_args(); c = protocol.settings(); root, report = protocol.roots(c)
    out = require_external_output(args.folder)
    s = json.loads((out/'job.json').read_text()); frozen = json.loads((root/'frozen.json').read_text())
    if protocol.fingerprint()[0] != frozen['runtime_sha256'] or s['frozen_hash'] != digest(frozen):
        raise ValueError('Frozen teacher-gate identity changed')
    if digest({k: v for k, v in s.items() if k != 'id'}) != s['id']: raise ValueError('Job digest changed')
    if not args.smoke:
        if s not in json.loads((report/'manifest.json').read_text())['jobs']: raise ValueError('Outside the teacher-gate manifest')
        if protocol.complete(root, s): return
    if (args.stop_after or args.baseline_parity or args.force_trigger_after) and not args.smoke:
        parser.error('Diagnostic switches are smoke-only')
    cfg, spec = protocol.runtime(s, frozen)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(spec, cfg, frozen, args.gpu, out, args.smoke, args.stop_after, args.force_trigger_after)
        if args.stop_after: return
        doc = json.loads((out/'evaluation.json').read_text()); doc['job'] = s; doc['runtime_job'] = spec
        write_json(out/'evaluation.json', doc)
        if not args.smoke:
            write_json(out/'completion.json', dict(job_id=s['id'], evaluation_sha256=sha(out/'evaluation.json'),
                                                   predictions_sha256=sha(out/'predictions.npz')))
        if args.baseline_parity: parity(spec, cfg, frozen, args.gpu, out)


if __name__ == '__main__': main()
