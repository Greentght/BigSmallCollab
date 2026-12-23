"""CE + exactly one module, with retained per-model CE update/RNG schedules."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.attention_transfer_all import LAYERS, canonical_maps
from collab.cross_domain_features import AttentionDirection, match_resolution
from collab.dml_ds_heads import build_heads
from collab.temporal_cam import TemporalCAM
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import standalone_modules_protocol as p
from experiments.bidir.ce_rng_replay import build
from experiments.bidir.run_cam_ce import save_state
from experiments.storage import require_external_output


class Capture:
    def __init__(self, model, name):
        self.name, self.values, self.handles = name, {}, []
        modules = dict(model.named_modules())
        for index, path in enumerate(LAYERS[name]):
            def hook(module, inputs, output, index=index):
                self.values[index] = output
            self.handles.append(modules[path].register_forward_hook(hook))

    def take(self, batch):
        values = [self.values[i] for i in range(len(LAYERS[self.name]))]
        self.values.clear()
        return canonical_maps(self.name, values, batch)

    def close(self):
        for h in self.handles: h.remove()
        self.values.clear()


def ramp(epoch, module):
    return min(1., max(0., (epoch - module.get('warmup_epochs', 0)) / module.get('ramp_epochs', 1)))


def kl(own, peer, temperature):
    return F.kl_div(F.log_softmax(own / temperature, -1),
                    F.softmax(peer.detach() / temperature, -1), reduction='batchmean') * temperature ** 2


def gradient_probe(main, auxiliary, model):
    name, parameter = next((n, v) for n, v in model.named_parameters() if v.requires_grad and v.ndim >= 2)
    a = torch.autograd.grad(main, parameter, retain_graph=True, allow_unused=True)[0]
    b = torch.autograd.grad(auxiliary, parameter, retain_graph=True, allow_unused=True)[0]
    if a is None or b is None:
        return dict(parameter=name, main_gradient_present=a is not None, auxiliary_gradient_present=b is not None)
    a, b = a.detach().flatten(), b.detach().flatten()
    an, bn = float(a.norm()), float(b.norm())
    return dict(parameter=name, main_gradient_norm=an, auxiliary_gradient_norm=bn,
                cosine=float(F.cosine_similarity(a[None], b[None])[0]) if an > 0 and bn > 0 else None,
                auxiliary_to_main_ratio=bn / an if an > 0 else None,
                scope='calibration_training_batch_not_validation')


def read_prediction(reference, name, role):
    path = Path(reference['path'])
    if f.sha(path) != reference['evaluation_sha256'] or f.sha(path.with_name('predictions.npz')) != reference['predictions_sha256']:
        raise ValueError('Retained prediction source changed')
    with np.load(path.with_name('predictions.npz'), allow_pickle=False) as z:
        key = name if name in z.files else ('big' if role == 'teacher' else 'small')
        return z['uids'].astype(str), z['y'], z[key]


def run(out, gpu, smoke=False):
    manifest = json.loads((p.roots()[0] / 'manifest.json').read_text())
    frozen, job = manifest['frozen'], json.loads((out / 'job.json').read_text())
    if job not in manifest['jobs'] or job['frozen_sha256'] != f.digest(frozen): raise ValueError('Frozen job mismatch')
    for relative, digest in frozen['code_sha256'].items():
        if f.sha(f.ROOT / relative) != digest: raise ValueError('Frozen code changed: ' + relative)
    if f.sha(p.CE_PARAMETERS) != frozen['ce_parameters_sha256'] or f.sha(p.CE_REGISTRY) != frozen['ce_registry_sha256']:
        raise ValueError('Current CE recipe changed during the standalone family')
    for weight in frozen['weights'].values():
        stat = Path(weight['path']).stat()
        if stat.st_size != weight['bytes'] or stat.st_mtime_ns != weight['mtime_ns']:
            raise ValueError('Official pretrained weights changed during training')
    recipe = frozen['parameters'][job['dataset']][p.label(job['pair'])][job['method']]
    if f.digest(recipe) != job['parameter_sha256']: raise ValueError('Standalone parameter entry differs')
    protocol = frozen['protocol']
    device = torch.device(f'cuda:{gpu}'); torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1: raise ValueError('Expected one CPU inter-op thread')
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    random.seed(job['seed']); np.random.seed(job['seed'])
    source, split, cal_uids, test_uids = f.data_for(job['dataset'], job['subject'], job['seed'], protocol)
    classes = int(config.load_dataset_config(job['dataset'])['num_classes'])
    names, roles = job['pair'].split('_'), ('teacher', 'student')
    models, adapters, streams, heads, captures, inputs, tests, opts = [[None, None] for _ in range(8)]
    initial, preprocessing, reused, probes, history = {}, {}, {}, [], []
    method, module = job['method'], recipe['module']
    started = time.monotonic()
    try:
        for i, (name, role) in enumerate(zip(names, roles)):
            key = p.key(job['dataset'], name, job['subject'], job['seed'])
            ref = frozen['references'][key]; rid = ref['identity']
            if (source.source_manifest_sha256 != rid['source_manifest_sha256'] or
                    f.uid_hash(cal_uids) != rid['train_uid_sha256'] or f.uid_hash(test_uids) != rid['test_uid_sha256']):
                raise ValueError('Source or trial split differs from current CE')
            prior = frozen['reused'].get(method + ':' + key)
            if prior and not smoke:
                reused[name] = prior
                continue
            a, model, stream, trace = build(name, job['dataset'], split, classes, job['seed'], device, ref, protocol)
            train, test, prep = f.prepare_input(name, job['dataset'], split, a)
            adapters[i], models[i], streams[i], inputs[i], tests[i] = a, model, stream, train, test
            initial[name], preprocessing[name] = trace, prep
            if name == 'ifnet' and (model.radix != 2 or not model.use_filter_bank or train.shape[1] != split['x_cal_raw'].shape[1] * 2):
                raise ValueError('Both IFNet frequency branches must be retained')
            if method in ('ds_only', 'cam_only'):
                offset = module['head_seed_offset'] + protocol['model_seed_offsets'][name]
                with f.initialization_rng(job['seed'] + offset, device):
                    heads[i] = (build_heads(model, name, classes) if method == 'ds_only'
                                else TemporalCAM(model, name, classes)).to(device)
                if any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in heads[i].modules()):
                    raise ValueError('A stochastic auxiliary head requires its own explicit runtime RNG')
            if method == 'at_only': captures[i] = Capture(model, name)
            t = recipe[role]
            parameters = list(model.parameters()) + (list(heads[i].parameters()) if heads[i] is not None else [])
            cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[t['optimizer_type']]
            opts[i] = cls(parameters, lr=float(t['lr']), weight_decay=float(t['weight_decay']),
                          eps=float(t['optimizer_eps']), betas=tuple(t['optimizer_betas']))
        identity = dict(method=method, parameters=recipe, parameter_sha256=job['parameter_sha256'],
                        initial=initial, preprocessing=preprocessing, reused=reused,
                        source_manifest_sha256=source.source_manifest_sha256,
                        train_uid_sha256=f.uid_hash(cal_uids), test_uid_sha256=f.uid_hash(test_uids),
                        smoke=smoke, epochs=2 if smoke else 100, CPU_threads=1, dataloader_workers=0,
                        update_order='larger_native_batch_forward; smaller_native_batches_update; larger_native_batch_update',
                        reference_choice='current_user_selected_CE',
                        environment=dict(torch=torch.__version__, cuda=torch.version.cuda))
        state_path = out / 'training_state.pt'
        generator = torch.Generator().manual_seed(job['seed'] + protocol['shuffle_seed_offset'])
        start = 0
        if state_path.exists():
            s = torch.load(state_path, map_location='cpu', weights_only=False)
            if s['identity'] != identity: raise ValueError('Resume identity changed')
            for collection, key in ((models, 'models'), (heads, 'heads'), (opts, 'optimizers')):
                for obj, value in zip(collection, s[key]):
                    if obj is not None: obj.load_state_dict(value)
            for stream, value in zip(streams, s['streams']):
                if stream is not None: stream.load(value)
            generator.set_state(s['sampler']); start, history, probes = s['epoch'], s['history'], s['probes']
        f.write_json(out / 'resolved_identity.json', identity)
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        for epoch in range(start, identity['epochs']):
            for model in models:
                if model is not None: model.train()
            for head in heads:
                if head is not None: head.train()
            order = torch.randperm(len(labels), generator=generator)
            totals = np.zeros((2, 3)); seen = np.zeros(2)
            diagnostic = smoke or epoch + 1 in (1, 10, 50, 100)
            sampled = set()

            def forward(i, rows):
                with streams[i].use(len(rows)):
                    _, z = adapters[i].forward(models[i], inputs[i][rows].to(device))
                maps = captures[i].take(len(rows)) if captures[i] is not None else None
                return z, maps

            def update(i, rows, z, auxiliary, extras):
                y = labels[rows].to(device)
                main = F.cross_entropy(z, y, label_smoothing=recipe[roles[i]]['label_smoothing'])
                weight = module[roles[i] + '_weight'] * (ramp(epoch + 1, module) if method in ('dml_only', 'at_only') else 1.)
                weighted = weight * auxiliary
                if diagnostic and i not in sampled:
                    probes.append(dict(epoch=epoch + 1, model=names[i], main_ce=float(main.detach()),
                        module_loss=float(auxiliary.detach()), effective_weight=weight,
                        **gradient_probe(main, weighted, models[i]), **extras))
                    sampled.add(i)
                loss = recipe['main_ce_weight'] * main + weighted
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite standalone loss')
                loss.backward()
                parameters = [v for group in opts[i].param_groups for v in group['params']]
                norm = torch.nn.utils.clip_grad_norm_(parameters, recipe[roles[i]]['clip_grad_norm'])
                if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                opts[i].step()
                totals[i] += np.asarray([float(main.detach()), float(auxiliary.detach()), float(loss.detach())]) * len(rows)
                seen[i] += len(rows)

            if method in ('ds_only', 'cam_only'):
                for i in range(2):
                    if models[i] is None: continue
                    for rows in order.split(recipe[roles[i]]['batch_size']):
                        opts[i].zero_grad(set_to_none=True)
                        z, _ = forward(i, rows); y = labels[rows].to(device)
                        if method == 'ds_only':
                            aux = heads[i](len(rows))
                            loss = torch.stack([F.cross_entropy(v, y) for v in aux]).mean()
                            extra = dict(auxiliary_accuracy=[float((v.argmax(-1) == y).float().mean()) for v in aux])
                        else:
                            aux, maps = heads[i].take(len(rows))
                            loss = F.cross_entropy(aux, y)
                            extra = dict(auxiliary_accuracy=float((aux.argmax(-1) == y).float().mean()),
                                         temporal_positions=maps.shape[-1],
                                         pooled_time_reversal_max_difference=float((maps.mean(-1) - maps.flip(-1).mean(-1)).abs().max().detach()))
                        update(i, rows, z, loss, extra)
            else:
                batches = [recipe[r]['batch_size'] for r in roles]
                big = int(batches[1] > batches[0]); small = 1 - big
                for block in order.split(batches[big]):
                    opts[big].zero_grad(set_to_none=True)
                    zbig, mbig = forward(big, block)
                    peer_logits, peer_maps = [], [[], [], []]
                    position = 0
                    for rows in block.split(batches[small]):
                        opts[small].zero_grad(set_to_none=True)
                        zsmall, msmall = forward(small, rows)
                        target = zbig[position:position + len(rows)].detach()
                        y = labels[rows].to(device)
                        if method == 'dml_only':
                            auxiliary = kl(zsmall, target, module['temperature'])
                            extra = dict(peer_correct_own_wrong=float(((target.argmax(-1) == y) & (zsmall.argmax(-1) != y)).float().mean()),
                                         peer_wrong_own_correct=float(((target.argmax(-1) != y) & (zsmall.argmax(-1) == y)).float().mean()))
                        else:
                            targets = [v[position:position + len(rows)].detach() for v in mbig]
                            auxiliary, diagnostics = AttentionDirection()(msmall, targets)
                            with torch.no_grad():
                                shuffled = [v.roll(1, 0) for v in targets]
                                temporal = [v.roll(max(1, v.shape[-1] // 2), -1) for v in targets]
                                shuffled_loss = float(AttentionDirection()(msmall, shuffled)[0])
                                temporal_loss = float(AttentionDirection()(msmall, temporal)[0])
                            extra = dict(layer_losses=diagnostics['layer_mse'].tolist(),
                                         source_shapes=[list(v.shape) for v in msmall],
                                         matched_axes=[list(match_resolution(a, b)[0].shape[-2:]) for a, b in zip(msmall, targets)],
                                         sample_shuffled_AT=shuffled_loss, time_shifted_AT=temporal_loss)
                            for values, value in zip(peer_maps, msmall): values.append(value.detach().clone())
                        peer_logits.append(zsmall.detach().clone())
                        update(small, rows, zsmall, auxiliary, extra)
                        position += len(rows)
                    target = torch.cat(peer_logits)
                    y = labels[block].to(device)
                    if method == 'dml_only':
                        auxiliary = kl(zbig, target, module['temperature'])
                        extra = dict(peer_correct_own_wrong=float(((target.argmax(-1) == y) & (zbig.argmax(-1) != y)).float().mean()),
                                     peer_wrong_own_correct=float(((target.argmax(-1) != y) & (zbig.argmax(-1) == y)).float().mean()))
                    else:
                        targets = [torch.cat(values) for values in peer_maps]
                        auxiliary, diagnostics = AttentionDirection()(mbig, targets)
                        extra = dict(layer_losses=diagnostics['layer_mse'].tolist(), source_shapes=[list(v.shape) for v in mbig],
                                     matched_axes=[list(match_resolution(a, b)[0].shape[-2:]) for a, b in zip(mbig, targets)])
                    update(big, block, zbig, auxiliary, extra)
            for i in range(2):
                if opts[i] is not None:
                    factor = .5 * (1 + np.cos(np.pi * (epoch + 1) / 100))
                    for group in opts[i].param_groups: group['lr'] = float(recipe[roles[i]]['lr']) * factor
            history.append(dict(epoch=epoch + 1, mean_losses=[(totals[i] / seen[i]).tolist() if seen[i] else None for i in range(2)]))
            if (epoch + 1) % 5 == 0 or epoch + 1 == identity['epochs']:
                save_state(state_path, dict(identity=identity, epoch=epoch + 1, history=history, probes=probes,
                    models=[v.state_dict() if v is not None else None for v in models],
                    heads=[v.state_dict() if v is not None else None for v in heads],
                    optimizers=[v.state_dict() if v is not None else None for v in opts],
                    streams=[v.save() if v is not None else None for v in streams], sampler=generator.get_state()))
            f.write_json(out / 'progress.json', dict(epoch=epoch + 1, epochs=identity['epochs'], gpu=gpu,
                pair=job['pair'], dataset=job['dataset'], method=method, smoke=smoke))
            print(f"{method} {job['pair']} {job['dataset']} subject={job['subject']} seed={job['seed']} epoch={epoch + 1}/{identity['epochs']}", flush=True)
        predictions = {}
        eval_y, eval_uid = (split['y_cal'], cal_uids) if smoke else (split['y_test'], test_uids)
        for i, (name, role) in enumerate(zip(names, roles)):
            if name in reused:
                uids, y, values = read_prediction(reused[name], name, role)
                if list(uids) != list(eval_uid) or not np.array_equal(y, eval_y): raise ValueError('Reused model test trials differ')
                predictions[name] = values
                continue
            models[i].eval()
            values = inputs[i] if smoke else tests[i]
            parts = []
            with torch.no_grad():
                for block in values.split(recipe[role]['batch_size']):
                    parts.append(adapters[i].forward(models[i], block.to(device))[1].argmax(-1).cpu())
            predictions[name] = torch.cat(parts).numpy()
        temporary = out / 'predictions.tmp.npz'
        np.savez_compressed(temporary, uids=np.asarray(eval_uid, dtype=str), y=eval_y, **predictions)
        temporary.replace(out / 'predictions.npz')
        result = dict(job=job, identity=identity, evaluation_scope='calibration' if smoke else 'test',
            models={name: dict(accuracy=float(np.mean(pred == eval_y) * 100),
                balanced_accuracy=float(np.mean([np.mean(pred[eval_y == c] == c) for c in np.unique(eval_y)]) * 100))
                    for name, pred in predictions.items()}, training_wall_seconds=time.monotonic() - started)
        f.write_json(out / 'diagnostics.json', dict(scope='calibration_training_batches', probes=probes,
            causal_status='mechanism_diagnostics_only; aggregate test gains and controls must also be assessed'))
        f.write_json(out / 'training.json', dict(identity=identity, history=history))
        f.write_json(out / 'evaluation.json', result)
        f.write_json(out / 'completion.json', dict(job_id=job['id'], evaluation_sha256=f.sha(out / 'evaluation.json'),
                                                 predictions_sha256=f.sha(out / 'predictions.npz')))
        state_path.unlink(missing_ok=True)
    finally:
        for obj in heads + captures:
            if obj is not None: obj.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True); parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--resource-marker')
    a = parser.parse_args(); out = require_external_output(a.folder); out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); run(out, a.gpu, a.smoke)


if __name__ == '__main__': main()
