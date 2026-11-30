"""Independent-RNG tuned DML-DS + fixed parameter-free AT worker."""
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
from sklearn.model_selection import train_test_split

import config
from collab.dcm import mutual_losses
from collab.dml_ds_heads import build_heads
from collab.attention_transfer_all import AttentionTransferAll, LAYERS
from experiments.bidir.tuned_at_protocol import (
    ROOT, complete, digest, fingerprint, folder, roots, settings, sha, write_json,
    runtime_config, check_baseline, ramp)
from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    ModelRNG, STUDENT_OFFSET, atomic_torch, data_for, prepare_teacher, state_hash, uid_hash)
from experiments.finetune.run_neurogpt_loso import _adapter_for, _load_spec, DEFAULT_CONFIG
from experiments.storage import require_external_output
from models import get_adapter


def inner_split(split, seed, cfg, phase):
    if phase == 'search':
        train, evaluation = train_test_split(np.arange(len(split['y_cal'])),
            test_size=cfg['inner_validation_fraction'],
            random_state=seed + cfg['inner_seed_offset'], stratify=split['y_cal'])
        result = {key: split[key][train] for key in ('x_cal_raw', 'y_cal', 'trial_uid_cal')}
        result.update({out: split[key][evaluation] for out, key in (
            ('x_test_raw', 'x_cal_raw'), ('y_test', 'y_cal'), ('trial_uid_test', 'trial_uid_cal'))})
    elif phase == 'final':
        result = split
    else:
        raise ValueError('Invalid evaluation phase')
    a, b = set(result['trial_uid_cal']), set(result['trial_uid_test'])
    if a & b or (phase == 'search' and (a | b) & set(split['trial_uid_test'])):
        raise ValueError('Calibration, validation or outer test trial overlap')
    return result


def make_adapter(name, dataset, channels, device):
    if name == 'neurogpt':
        exp, spec, _ = _load_spec(DEFAULT_CONFIG, dataset)
        return _adapter_for(dataset, channels, device, exp, spec)[0]
    options = config.load_model_config(name, dataset, 'fewshot')
    options.update(in_channels=45 if name == 'mirepnet' else channels,
                   samples=1000, skip_preprocess=name == 'mirepnet')
    if name == 'cbramod' and options.get('apply_EA', False):
        raise ValueError('This frozen CBraMod protocol expects no EA')
    return get_adapter(name, device=device, dataset_name=dataset, **options)


def method_name(alpha, weight):
    return 'none' if not alpha and not weight else 'ds_only' if not weight else 'dml_kl' if not alpha else 'dml_ds'


def directional_losses(outputs, labels, temperature, alphas, weights):
    """Independent positive or zero DS/KL coefficients for each receiving model."""
    return [mutual_losses(outputs, labels, 'dml_ds', temperature, alphas[i], weights[i])[i]
            for i in range(2)]


def ifnet_probe(model, outputs, labels, alpha, weight, temperature, branch_outputs):
    """Unweighted component gradients; ratios use the actual scheduled weights."""
    own, peer = outputs[1], outputs[0]
    parts = [F.cross_entropy(own[0], labels),
             F.cross_entropy(own[1], labels), F.cross_entropy(own[2], labels),
             F.kl_div(F.log_softmax(own[0] / temperature, dim=-1),
                      F.softmax(peer[0].detach() / temperature, dim=-1),
                      reduction='batchmean') * temperature ** 2]
    parameters = [model.stem.sconv.conv.weight] + [m.conv.weight for m in model.stem.tconv]
    grads = [torch.autograd.grad(p, parameters, retain_graph=True, allow_unused=True) for p in parts]
    result = {}
    for group in range(4):
        values = []
        for gradient in grads:
            value = gradient[0][group*64:(group+1)*64] if group < 2 else gradient[group-1]
            if value is None:
                value = torch.zeros_like(parameters[group-1])
            values.append(value.detach().flatten())
        ce, ds1, ds2, kl = values
        ds = alpha * (ds1 + ds2) / 2
        kd = weight * kl
        def cosine(x, y):
            den = x.norm() * y.norm()
            return float((x @ y / den).item()) if den > 1e-20 else None
        result[('spatial_band1', 'spatial_band2', 'temporal_band1', 'temporal_band2')[group]] = {
            'main_ce_grad_norm': float(ce.norm()), 'ds1_grad_norm': float(ds1.norm()),
            'ds2_grad_norm': float(ds2.norm()), 'kl_grad_norm': float(kl.norm()),
            'weighted_ds_to_main_norm_ratio': float(ds.norm() / ce.norm().clamp_min(1e-20)),
            'weighted_kl_to_main_norm_ratio': float(kd.norm() / ce.norm().clamp_min(1e-20)),
            'ds_main_cosine': cosine(ds, ce), 'kl_main_cosine': cosine(kd, ce)}
    result['losses'] = dict(zip(('main_ce', 'ds1_ce', 'ds2_ce', 'kl_T2'), [float(p.detach()) for p in parts]))
    result['branch_signal'] = []
    for value in branch_outputs:
        value = value.detach()
        power = value.square().mean()
        pooled = F.adaptive_avg_pool1d(value, 8).square().mean()
        result['branch_signal'].append({'shape': list(value.shape), 'mean_square': float(power),
            'mean_pooled_square': float(pooled), 'signed_mean_to_energy_ratio': float(pooled / power.clamp_min(1e-20))})
    return result


def run(spec, cfg, frozen, gpu, out, smoke=False, stop_after=None, zero_at=False):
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
    reference = frozen['references'][f"{spec['pair']}:{spec['dataset']}:{spec['subject']}:{seed}"]
    if (source.source_manifest_sha256 != reference['source_manifest_sha256'] or
            uid_hash(cal_uid) != reference['train_uid_sha256'] or uid_hash(test_uid) != reference['test_uid_sha256']):
        raise ValueError('Outer source or calibration/test split differs from the matched historical result')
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
    models, adapters, heads, model_rng, head_rng, inputs, evaluation, preprocessing = [], [], [], [], [], [], [], []
    handles = []
    feature = None
    capture = {'enabled': False, 'outputs': {}}
    try:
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
        feature = AttentionTransferAll(*models, big, small).to(device)
        if list(feature.parameters()): raise ValueError('AT must remain parameter-free')
        if small == 'ifnet':
            model = models[1]
            if (not model.use_filter_bank or model.radix != 2 or len(model.stem.tconv) != 2 or
                    inputs[1].shape[1] != channels*2 or model.stem.sconv.conv.groups != 2):
                raise ValueError('IFNet must retain both complete frequency branches')
            for index, module in enumerate(model.stem.tconv):
                def hook(_m, _x, output, index=index):
                    if capture['enabled']: capture['outputs'][index] = output
                handles.append(module.register_forward_hook(hook))
        identity = {'source_manifest_sha256': source.source_manifest_sha256,
            'outer_calibration_uid_sha256': uid_hash(cal_uid), 'outer_test_uid_sha256': uid_hash(test_uid),
            'train_uid_sha256': uid_hash(split['trial_uid_cal'].tolist()),
            'evaluation_uid_sha256': uid_hash(split['trial_uid_test'].tolist()),
            'train_count': len(split['y_cal']), 'evaluation_count': len(split['y_test']),
            'channels': channels, 'classes': classes, 'batch_size': batch,
            'big_training': bt, 'small_training': st, 'preprocessing': preprocessing,
            'directional_loss_parameters': {'big_DS': alphas[0], 'small_DS': alphas[1],
                'big_from_small_KL': weights[0], 'small_from_big_KL': weights[1], 'temperature': spec['temperature']},
            'initial_model_sha256': [state_hash(m) for m in models],
            'initial_head_sha256': [state_hash(h) for h in heads],
            'resolved_model_config': [json.loads(json.dumps(a.cfg, default=str)) for a in adapters],
            'input_shapes': [list(x.shape) for x in inputs], 'cpu_threads': 1, 'num_workers': 0,
            'independent_model_and_head_rng': True, 'test_data_used_for_selection': False,
            'smoke': smoke, 'reference_ce': False, 'selection': 'fixed_final_epoch'}
        check_baseline(identity, spec, smoke)
        feature_weight = 0.0 if zero_at else spec['at_weight']
        identity['attention_transfer'] = dict(weight=feature_weight, warmup_epochs=cfg['warmup_epochs'],
            ramp_epochs=cfg['ramp_epochs'], big_layers=list(LAYERS[big]), small_layers=list(LAYERS[small]),
            targets='detached_peer', pooling='min_native_axes_before_energy', layer_reduction='sum')
        identity['baseline_result_sha256'] = spec['baseline']['evaluation_sha256']
        result_path = out / 'evaluation.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result['job'] != spec or result['identity'] != identity or result['predictions_sha256'] != sha(out/'predictions.npz'):
                raise ValueError('Retained result identity differs')
            if not smoke:
                write_json(out/'completion.json', {'job_id': spec['id'], 'evaluation_sha256': sha(result_path),
                    'predictions_sha256': sha(out/'predictions.npz')})
            return
        opts = []
        for model, head, training in zip(models, heads, (bt, st)):
            cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[training['optimizer']]
            opts.append(cls(list(model.parameters())+list(head.parameters()),
                            lr=float(training['lr']), weight_decay=float(training['weight_decay'])))
        epochs = 2 if smoke else 100
        generator = torch.Generator().manual_seed(seed + 100003)
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        start, history, probes = 0, [], []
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
            start, history, probes = saved['epoch'], saved['history'], saved['probes']
        for epoch in range(start, epochs):
            for module in models + heads + [feature]: module.train()
            sums, seen = np.zeros(2), 0
            attention_sums = np.zeros(2)
            attention_ramp = ramp(epoch+1, cfg, smoke)
            attention_shapes = None
            order = torch.randperm(len(labels), generator=generator)
            for index, rows in enumerate(order.split(batch)):
                y = labels[rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
                capture['enabled'] = small == 'ifnet' and index == 0 and (smoke or epoch+1 in cfg['gradient_probe_epochs'])
                capture['outputs'].clear()
                feature.clear()
                outputs = []
                for i, (adapter, model, x) in enumerate(zip(adapters, models, inputs)):
                    with model_rng[i].use(): _, z = adapter.forward(model, x[rows].to(device))
                    with head_rng[i].use(): outputs.append([z]+heads[i](len(rows)))
                if any(len(side)!=3 or any(z.shape!=(len(rows),classes) for z in side) for side in outputs):
                    raise ValueError('Main/DS classifiers must output one prediction per full trial')
                losses = directional_losses(outputs, y, spec['temperature'], alphas, weights)
                attention = [y.new_zeros((), dtype=torch.float32) for _ in range(2)]
                if feature_weight and attention_ramp:
                    maps = feature.take(len(rows))
                    attention = [direction(maps[i], maps[1-i])[0] for i, direction in enumerate(feature.directions)]
                    attention_shapes = [[list(x.shape) for x in side] for side in maps]
                    if smoke and epoch == 0 and index == 0:
                        for side in range(2):
                            gradients = torch.autograd.grad(attention[side], maps[side]+maps[1-side], retain_graph=True, allow_unused=True)
                            if (any(g is None or not torch.isfinite(g).all() for g in gradients[:3]) or
                                    not any(g.abs().sum()>0 for g in gradients[:3]) or any(g is not None for g in gradients[3:])):
                                raise ValueError('AT peer targets are not isolated or own gradients are invalid')
                    del maps
                else:
                    feature.clear()
                if smoke and epoch == 0 and index == 0 and spec['weight']:
                    for i in range(2):
                        grad = torch.autograd.grad(losses[i], outputs[1-i][0], retain_graph=True, allow_unused=True)[0]
                        if grad is not None: raise RuntimeError('Peer prediction target was not detached')
                if capture['enabled']:
                    probes.append({'epoch': epoch+1, **ifnet_probe(models[1], outputs, y, alphas[1],
                        weights[1], spec['temperature'], [capture['outputs'][i] for i in range(2)])})
                loss = sum(losses)
                if feature_weight and attention_ramp:
                    loss = loss + feature_weight * attention_ramp * sum(attention)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite DML-DS loss')
                loss.backward()
                for head, alpha in zip(heads, alphas):
                    # Unused zero-weight heads must not change clipping reductions or
                    # accumulate optimizer state compared with direct supervised CE.
                    if not alpha:
                        for parameter in head.parameters(): parameter.grad = None
                for opt in opts:
                    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'], 1.)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                    opt.step()
                sums += np.asarray([float(x.detach()) for x in losses])*len(rows); seen += len(rows)
                attention_sums += np.asarray([float(x.detach()) for x in attention])*len(rows)
                del attention
                capture['outputs'].clear()
                if smoke and index == 1: break
            for opt, training in zip(opts, (bt, st)):
                for group in opt.param_groups:
                    group['lr'] = float(training['lr'])*.5*(1+np.cos(np.pi*(epoch+1)/epochs))
            history.append({'epoch':epoch+1, 'mean_losses':(sums/seen).tolist(),
                            'mean_AT_losses':(attention_sums/seen).tolist(), 'AT_ramp':attention_ramp,
                            'AT_shapes':attention_shapes,
                            'optimizer_updates': int(np.ceil(len(labels)/batch)) if not smoke else index+1})
            if (epoch+1)%cfg['checkpoint_interval']==0 or epoch+1==epochs or stop_after==epoch+1:
                atomic_torch(state_path, {'job':spec,'identity':identity,'epoch':epoch+1,
                    'models':[m.state_dict() for m in models], 'heads':[h.state_dict() for h in heads],
                    'optimizers':[o.state_dict() for o in opts], 'model_rng':[r.save() for r in model_rng],
                    'head_rng':[r.save() for r in head_rng], 'sampler_rng':generator.get_state(),
                    'history':history,'probes':probes})
            write_json(out/'progress.json', {'epoch':epoch+1,'epochs':epochs,'gpu':gpu,'job':spec})
            print(f"{spec['pair']} {spec['dataset']} {spec['profile']} {spec['phase']} "
                  f"subject={spec['subject']} seed={seed} epoch={epoch+1}/{epochs}", flush=True)
            if stop_after and epoch+1 >= stop_after: return
        hashes = [state_hash(m) for m in models]
        for head in heads: head.close()
        feature.close()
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
            'method':'dml_ds_at', 'predictions_sha256':sha(out/'predictions.npz'),
            'final_model_sha256':hashes,'models':{name:{'accuracy':float(np.mean(p==split['y_test'])*100),
                'balanced_accuracy':float(balanced_accuracy_score(split['y_test'],p)*100)} for name,p in predictions.items()}}
        write_json(out/'training.json', {'job':spec,'identity':identity,'history':history,'probes':probes})
        write_json(result_path,result)
        if not smoke:
            write_json(out/'completion.json', {'job_id':spec['id'],'evaluation_sha256':sha(result_path),
                                               'predictions_sha256':sha(out/'predictions.npz')})
        state_path.unlink(missing_ok=True)
    finally:
        if feature is not None: feature.close()
        for h in heads: h.close()
        for h in handles: h.remove()



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--stop-after',type=int)
    parser.add_argument('--zero-at',action='store_true');parser.add_argument('--baseline-parity',action='store_true')
    parser.add_argument('--resource-marker',default='')
    args=parser.parse_args();cfg=settings();root,report=roots(cfg);out=require_external_output(args.folder)
    spec=json.loads((out/'job.json').read_text());frozen=json.loads((root/'frozen.json').read_text())
    if fingerprint()[0]!=frozen['runtime_sha256'] or spec['frozen_hash']!=digest(frozen):raise ValueError('Frozen AT protocol changed')
    if spec not in json.loads((report/'manifest.json').read_text())['jobs']:raise ValueError('AT job is outside its fixed scope')
    if (args.zero_at or args.baseline_parity or args.stop_after) and not args.smoke:parser.error('Diagnostics are smoke-only')
    if not args.smoke and complete(root,spec):return
    working=dict(spec)
    if args.smoke:
        working['phase']='search';working['id']=digest({k:v for k,v in working.items() if k!='id'})
    resolved=runtime_config(cfg,working)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(working,resolved,frozen,args.gpu,out,args.smoke,args.stop_after,args.zero_at or args.baseline_parity)
        if args.baseline_parity:
            from experiments.bidir.run_nine_tuning import run as plain_run
            reference=out/'plain_reference';reference.mkdir(exist_ok=True)
            plain_run(working,resolved,frozen,args.gpu,reference,True)
            actual=json.loads((out/'evaluation.json').read_text());plain=json.loads((reference/'evaluation.json').read_text())
            for key in ('models','final_model_sha256','predictions_sha256'):
                if actual[key]!=plain[key]:raise ValueError('Zero AT differs from the matched original DML-DS kernel: '+key)
            clean=dict(actual['identity']);clean.pop('attention_transfer');clean.pop('baseline_result_sha256')
            if clean!=plain['identity']:raise ValueError('Zero-AT baseline input/initialization/optimizer identity differs')
            write_json(out/'baseline_parity.json',dict(status='passed',checks=['identical initial state','identical final weights','identical predictions']))


if __name__=='__main__':main()
