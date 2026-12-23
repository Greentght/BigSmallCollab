"""Step-0 diagnosis worker: the run_repair_eight DML-DS kernel plus read-only dynamics logging.

Additions never touch parameters, gradients used for the update, optimizer state or any RNG
stream: (1) per-batch training accuracy/entropy/agreement from logits already computed,
(2) pre-clip gradient norms already returned by clip_grad_norm_, (3) torch.autograd.grad
probes of CE/DS/KL backbone gradients on the first minibatch of probe epochs, and
(4) a no-grad eval-mode pass over the inner-validation split after every epoch.
Calibration-only smoke parity checks this claim against run_repair_eight.run bit for bit.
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
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score

import config
from collab.dml_ds_heads import build_heads
from collab.post_at_pilot import backbone_parameters
from experiments.bidir import dml_dynamics_diag_protocol as protocol
from experiments.bidir.nine_tuning_protocol import digest, sha, write_json
from experiments.bidir.repair_eight_losses import losses as repair_losses, linear_ramp
from experiments.bidir.run_repair_eight import hash_state, check_initial, inner_split, make_adapter
from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    ModelRNG, STUDENT_OFFSET, atomic_torch, data_for, prepare_teacher, uid_hash)
from experiments.storage import require_external_output


def _flat(grads, params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)])


def _cosine(a, b):
    den = a.norm() * b.norm()
    return float((a @ b / den).item()) if den > 1e-20 else None


def gradient_probe(outputs, labels, side, params, alpha, weight, temperature):
    """Raw and scheduled-weight CE/DS/KL gradients on one model's backbone (read-only)."""
    own, peer = outputs[side], outputs[1 - side]
    ce = F.cross_entropy(own[0], labels)
    ds = torch.stack([F.cross_entropy(z, labels) for z in own[1:]]).mean()
    kl = F.kl_div(F.log_softmax(own[0] / temperature, dim=-1),
                  F.softmax(peer[0].detach() / temperature, dim=-1), reduction='batchmean') * temperature ** 2
    g_ce, g_ds, g_kl = [_flat(torch.autograd.grad(term, params, retain_graph=True, allow_unused=True), params)
                        for term in (ce, ds, kl)]
    g_wds, g_wkl = alpha * g_ds, weight * g_kl
    total = g_ce + g_wds + g_wkl
    n_ce = float(g_ce.norm())
    return {'losses': {'main_ce': float(ce.detach()), 'ds_ce': float(ds.detach()), 'kl_T2': float(kl.detach())},
            'scheduled_weights': {'ds': float(alpha), 'kl': float(weight)},
            'norm_main_ce': n_ce, 'norm_ds_raw': float(g_ds.norm()), 'norm_kl_raw': float(g_kl.norm()),
            'norm_ds_weighted': float(g_wds.norm()), 'norm_kl_weighted': float(g_wkl.norm()),
            'norm_total_backbone': float(total.norm()),
            'ratio_ds_weighted_to_ce': float(g_wds.norm()) / max(n_ce, 1e-20),
            'ratio_kl_weighted_to_ce': float(g_wkl.norm()) / max(n_ce, 1e-20),
            'ratio_kl_raw_to_ce': float(g_kl.norm()) / max(n_ce, 1e-20),
            'cos_ce_ds': _cosine(g_ce, g_ds), 'cos_ce_kl': _cosine(g_ce, g_kl), 'cos_ds_kl': _cosine(g_ds, g_kl),
            'parameters': int(g_ce.numel())}


@torch.no_grad()
def evaluate(adapters, models, arrays, truth, batch, device):
    result, predictions = [], []
    y = torch.as_tensor(truth, dtype=torch.long)
    for adapter, model, x in zip(adapters, models, arrays):
        model.eval(); parts = []
        for pos in range(0, len(x), batch):
            parts.append(adapter.forward(model, x[pos:pos+batch].to(device))[1].float().cpu())
        logits = torch.cat(parts); logp = F.log_softmax(logits, dim=-1); pred = logits.argmax(1)
        predictions.append(pred)
        result.append({'accuracy': float((pred == y).float().mean() * 100),
                       'balanced_accuracy': float(balanced_accuracy_score(truth, pred.numpy()) * 100),
                       'nll': float(F.nll_loss(logp, y)), 'entropy': float(-(logp.exp() * logp).sum(1).mean())})
    b, s = predictions[0] == y, predictions[1] == y
    quadrants = {'big_right_small_wrong': float((b & ~s).float().mean()), 'small_right_big_wrong': float((s & ~b).float().mean()),
                 'both_right': float((b & s).float().mean()), 'both_wrong': float((~b & ~s).float().mean())}
    return result, quadrants


def run(spec, cfg, frozen, gpu, out, smoke=False, stop_after=None):
    p = spec['parameters']; legacy = p['training_implementation'] in ('pair', 'attention_all', 'repair_legacy')
    if p['method'] != 'dml_ds': raise ValueError('The diagnosis covers DML-DS recipes only')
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
    if spec['phase'] != 'search': raise ValueError('Diagnosis must evaluate inner validation only')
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
        # Probe only trainable backbone tensors (CBraMod keeps some frozen buffers-as-parameters).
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
            'test_data_used_for_selection': False, 'outer_test_evaluated': False,
            'smoke': smoke, 'selection': 'none_diagnosis_only'}
        check_initial(identity,context,legacy)
        identity.update(repair_parameters=p, condition=spec['condition'],
                        initialization_path='legacy_global_rng' if legacy else 'native_independent_rng',
                        independent_model_and_head_rng=not legacy,
                        probe_backbone_parameters=[sum(x.numel() for x in b) for b in backbones])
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
        start, history, dynamics = 0, [], []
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
        for epoch in range(start, epochs):
            for module in models + heads: module.train()
            sums, seen = np.zeros(2), 0
            loss_epoch=31 if smoke else epoch+1
            train_correct, train_entropy, quadrant = np.zeros(2), np.zeros(2), np.zeros(4)
            clip_norms = [[], []]
            probe = None
            order = torch.randperm(len(labels), generator=generator)
            for index, rows in enumerate(order.split(batch)):
                y = labels[rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
                outputs = []
                if legacy:
                    logits=[adapter.forward(model,x[rows].to(device))[1] for adapter,model,x in zip(adapters,models,inputs)]
                    outputs=[[z]+heads[i](len(rows)) for i,z in enumerate(logits)]
                else:
                    for i, (adapter, model, x) in enumerate(zip(adapters, models, inputs)):
                        with model_rng[i].use(): _, z = adapter.forward(model, x[rows].to(device))
                        with head_rng[i].use(): outputs.append([z]+heads[i](len(rows)))
                if any(len(side)!=3 or any(z.shape!=(len(rows),classes) for z in side) for side in outputs):
                    raise ValueError('Main/DS classifiers must output one prediction per full trial')
                losses = repair_losses(outputs,y,p,loss_epoch)
                if smoke and epoch == 0 and index == 0 and spec['weight']:
                    for i in range(2):
                        grad = torch.autograd.grad(losses[i], outputs[1-i][0], retain_graph=True, allow_unused=True)[0]
                        if grad is not None: raise RuntimeError('Peer prediction target was not detached')
                # ---- read-only diagnostics on already computed logits ----
                with torch.no_grad():
                    preds = [outputs[i][0].argmax(1) for i in range(2)]
                    for i in range(2):
                        logp = F.log_softmax(outputs[i][0].float(), dim=-1)
                        train_correct[i] += float((preds[i] == y).sum()); train_entropy[i] += float(-(logp.exp()*logp).sum())
                    bc, sc = preds[0] == y, preds[1] == y
                    quadrant += np.asarray([float((bc & ~sc).sum()), float((sc & ~bc).sum()),
                                            float((bc & sc).sum()), float((~bc & ~sc).sum())])
                if index == 0 and (smoke or epoch+1 in probe_epochs) and p['student_aux_weights']==[1,1]:
                    scale = linear_ramp(loss_epoch,p['kl_warmup_epochs'],p['kl_ramp_epochs'])
                    probe = [gradient_probe(outputs, y, i, backbones[i], alphas[i], weights[i]*scale, spec['temperature'])
                             for i in range(2)]
                loss = sum(losses)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite DML-DS loss')
                loss.backward()
                for head, alpha in zip(heads, alphas):
                    if not alpha:
                        for parameter in head.parameters(): parameter.grad = None
                for side, opt in enumerate(opts):
                    norm = torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g['params']], 1.)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                    clip_norms[side].append(float(norm))
                    opt.step()
                sums += np.asarray([float(x.detach()) for x in losses])*len(rows); seen += len(rows)
                if smoke and index == 1: break
            for opt, training in zip(opts, (bt, st)):
                for group in opt.param_groups:
                    group['lr'] = float(training['lr'])*group.get('lr_scale',1.)*.5*(1+np.cos(np.pi*(epoch+1)/epochs))
            validation, val_quadrants = evaluate(adapters, models, evaluation, split['y_test'], batch, device)
            dynamics.append({'epoch': epoch+1,
                'train': [{'accuracy': train_correct[i]/seen*100, 'entropy': train_entropy[i]/seen,
                           'mean_objective': float(sums[i]/seen)} for i in range(2)],
                'train_quadrants': dict(zip(('big_right_small_wrong','small_right_big_wrong','both_right','both_wrong'),
                                            (quadrant/seen).tolist())),
                'validation': validation, 'validation_quadrants': val_quadrants,
                'preclip_grad_norm': [{'mean': float(np.mean(v)), 'max': float(np.max(v)),
                                       'clipped_fraction': float(np.mean(np.asarray(v) > 1.))} for v in clip_norms],
                'gradient_probe': probe,
                'kl_scale': linear_ramp(loss_epoch,p['kl_warmup_epochs'],p['kl_ramp_epochs'])})
            history.append({'epoch':epoch+1, 'mean_losses':(sums/seen).tolist(),
                            'learning_rates':[[g['lr'] for g in opt.param_groups] for opt in opts],
                            'optimizer_updates': int(np.ceil(len(labels)/batch)) if not smoke else index+1})
            if (epoch+1)%cfg['checkpoint_interval']==0 or epoch+1==epochs or stop_after==epoch+1:
                atomic_torch(state_path, {'job':spec,'identity':identity,'epoch':epoch+1,
                    'models':[m.state_dict() for m in models], 'heads':[h.state_dict() for h in heads],
                    'optimizers':[o.state_dict() for o in opts], 'model_rng':[r.save() for r in model_rng],
                    'head_rng':[r.save() for r in head_rng], 'sampler_rng':generator.get_state(),
                    'history':history,'dynamics':dynamics,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                    'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)})
            write_json(out/'progress.json', {'epoch':epoch+1,'epochs':epochs,'gpu':gpu,'job':spec})
            print(f"{spec['pair']} {spec['dataset']} {spec['condition']} subject={spec['subject']} seed={seed} "
                  f"epoch={epoch+1}/{epochs} val_big={validation[0]['accuracy']:.2f} val_small={validation[1]['accuracy']:.2f}", flush=True)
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
        result = {'job':spec,'identity':identity,'epochs':epochs,'evaluation_scope':'validation',
            'method':spec['condition'], 'predictions_sha256':sha(out/'predictions.npz'),
            'final_model_sha256':hashes,'final_head_sha256':head_hashes,'models':{name:{'accuracy':float(np.mean(v==split['y_test'])*100),
                'balanced_accuracy':float(balanced_accuracy_score(split['y_test'],v)*100)} for name,v in predictions.items()}}
        write_json(out/'training.json', {'job':spec,'identity':identity,'history':history,'dynamics':dynamics})
        write_json(result_path,result)
        state_path.unlink(missing_ok=True)
    finally:
        for h in heads: h.close()


def parity(spec, cfg, frozen, gpu, out):
    """Two calibration-only epochs: logging must not change any weight or prediction."""
    from experiments.bidir.run_repair_eight import run as original
    reference = out/'original_reference'; reference.mkdir(exist_ok=True)
    original(spec, cfg, frozen, gpu, reference, True)
    a, b = [json.loads((d/'evaluation.json').read_text()) for d in (out, reference)]
    # Compressed NPZ bytes carry zip timestamps, so predictions are compared array by array below.
    for key in ('final_model_sha256', 'final_head_sha256', 'models'):
        if a[key] != b[key]: raise ValueError('Diagnostic logging changed the training trajectory: ' + key)
    with np.load(out/'predictions.npz', allow_pickle=False) as x, np.load(reference/'predictions.npz', allow_pickle=False) as y:
        for name in x.files: np.testing.assert_array_equal(x[name], y[name])
    write_json(out/'baseline_parity.json', dict(status='passed', condition=spec['condition'],
        checks=['identical final model weights', 'identical DS-head weights', 'identical predictions'],
        reference_kernel='experiments.bidir.run_repair_eight.run'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True); parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--stop-after', type=int)
    parser.add_argument('--baseline-parity', action='store_true'); parser.add_argument('--resource-marker', default='')
    args = parser.parse_args(); c = protocol.settings(); root, report = protocol.roots(c)
    out = require_external_output(args.folder)
    s = json.loads((out/'job.json').read_text()); frozen = json.loads((root/'frozen.json').read_text())
    if protocol.fingerprint()[0] != frozen['runtime_sha256'] or s['frozen_hash'] != digest(frozen):
        raise ValueError('Frozen diagnosis identity changed')
    if digest({k: v for k, v in s.items() if k != 'id'}) != s['id']: raise ValueError('Job digest changed')
    if not args.smoke:
        if s not in json.loads((report/'manifest.json').read_text())['jobs']: raise ValueError('Outside the diagnosis manifest')
        if protocol.complete(root, s): return
    if (args.stop_after or args.baseline_parity) and not args.smoke: parser.error('Diagnostics switches are smoke-only')
    cfg, spec = protocol.runtime(s, frozen)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(spec, cfg, frozen, args.gpu, out, args.smoke, args.stop_after)
        if args.stop_after: return
        doc = json.loads((out/'evaluation.json').read_text()); doc['job'] = s; doc['runtime_job'] = spec
        write_json(out/'evaluation.json', doc)
        if not args.smoke:
            write_json(out/'completion.json', dict(job_id=s['id'], evaluation_sha256=sha(out/'evaluation.json'),
                                                   predictions_sha256=sha(out/'predictions.npz')))
        if args.baseline_parity: parity(spec, cfg, frozen, args.gpu, out)


if __name__ == '__main__': main()
