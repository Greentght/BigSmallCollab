"""Actual C_native x 1000 sensitivity and double-backward feasibility, no test data.

Linear resampling/filtering maps are identified from basis responses; their
adjoints therefore include both IFNet bands and CBraMod resampling/filtering.
MIRepNet uses training-fold-fitted EA and the actual montage interpolation.
This diagnostic does not claim that gradient attention has improved accuracy.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key]='1'

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.bidir import alignment_pilot_protocol as p
from experiments.storage import DATA_CACHE_ROOT, require_external_output


class RawPreprocessor(nn.Module):
    def __init__(self, name, matrices=(), channel_matrix=None, scale=1., car=False):
        super().__init__()
        self.name, self.scale, self.car = name, scale, car
        for k, matrix in enumerate(matrices):
            self.register_buffer(f'time_{k}', torch.as_tensor(np.ascontiguousarray(matrix), dtype=torch.float64))
        self.count = len(matrices)
        if channel_matrix is not None:
            self.register_buffer('channel_matrix', torch.as_tensor(np.ascontiguousarray(channel_matrix), dtype=torch.float64))

    def forward(self, raw):
        x = raw.double()
        if self.name == 'neurogpt':
            mean = x.mean(-1, keepdim=True)
            std = x.std(-1, correction=0, keepdim=True).clamp_min(1e-6)
            return ((x - mean) / std).float()
        values = [x @ getattr(self, f'time_{k}') for k in range(self.count)]
        if self.name == 'ifnet':
            return torch.cat(values, dim=1).float()
        if self.name == 'cbramod':
            x = values[0]
            if self.car:
                x = x - x.mean(1, keepdim=True)
            return (x / self.scale).float().reshape(len(x), x.shape[1], 4, 200)
        if self.name == 'mirepnet':
            return torch.einsum('oc,bct->bot', self.channel_matrix, values[0]).float()
        return raw.float()


def build_preprocessor(name, dataset, adapter, split):
    from experiments.bidir.run_mirepnet_fewshot_8_30 import prepare_teacher
    from data.preproc import bandpass
    # Operator caches contain linear preprocessing matrices, never datasets.
    identity = dict(name=name, dataset=dataset, config=adapter.cfg, samples=1000,
                    numpy=np.__version__, torch=torch.__version__, implementation_sha256=p.sha(__file__))
    key = p.digest(json.loads(json.dumps(identity, default=str)))
    cache = require_external_output(DATA_CACHE_ROOT / 'alignment_input_gradient_operators' / key)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / 'operators.npz'; meta = cache / 'manifest.json'
    if path.exists():
        if not meta.exists() or json.loads(meta.read_text())['sha256'] != p.sha(path):
            raise ValueError('Preprocessing operator cache identity changed')
        with np.load(path, allow_pickle=False) as a:
            matrices = [a[k].copy() for k in sorted(a.files)]
    else:
        basis = np.eye(1000, dtype=np.float64)[:, None, :]
        if name == 'ifnet':
            values = adapter.preprocess(basis).numpy()
            matrices = [values[:, k, :].astype(np.float64) for k in range(2)]
        elif name == 'cbramod':
            values = adapter._apply_frequency_filters(adapter._resample_to_target(basis, 200), 200)
            matrices = [values[:, 0, :].astype(np.float64)]
        elif name == 'mirepnet':
            matrices = [bandpass(basis, 250, 8, 30)[:, 0, :]]
        else:
            matrices = []
        tmp = path.with_name('operators.tmp.npz')
        np.savez_compressed(tmp, **{f'time_{k}': v for k, v in enumerate(matrices)})
        tmp.replace(path)
        p.write_json(meta, dict(identity=json.loads(json.dumps(identity, default=str)), sha256=p.sha(path)))
    channels = None
    if name == 'mirepnet':
        from experiments.distill.run_fewshot_structure_kd import _fit_ea
        filtered = bandpass(np.asarray(split['x_cal_raw'], dtype=np.float64), 250, 8, 30).astype(np.float32)
        ea = _fit_ea(filtered)
        native = filtered.shape[1]
        montage = adapter._pad(np.eye(native)[None, :, :], adapter._template, adapter._src_channels[dataset])[0]
        channels = montage @ ea
        reference = prepare_teacher(dataset, split, adapter)[0][:2]
    else:
        reference = adapter.preprocess(split['x_cal_raw'][:2]).numpy()
    module = RawPreprocessor(name, matrices, channels, float(adapter.cfg.get('scale', 1.)),
                             adapter.cfg.get('norm_method') == 'car')
    return module, np.asarray(reference), dict(operator_manifest=str(meta), operator_sha256=p.sha(path))


def audit(s, c, frozen, gpu, out):
    from experiments.bidir import run_repair_eight as worker
    from experiments.bidir.repair_cv_protocol import split_calibration
    device = torch.device(f'cuda:{gpu}'); torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cfg, _ = worker.runtime(s, frozen)
    _, outer, _, _ = worker.data_for(s['dataset'], s['subject'], s['seed'], cfg)
    split = split_calibration(outer, s['seed'], c, s['inner_fold'], 'search')
    raw = torch.tensor(split['x_cal_raw'][:2], device=device, requires_grad=True)
    labels = torch.tensor(split['y_cal'][:2], dtype=torch.long, device=device)
    models, gradients, ce, details = [], [], [], []
    try:
        # Double backward is unsupported by some fused attention kernels.
        # Use the mathematical SDPA implementation only inside this diagnostic.
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            for index, name in enumerate(s['pair'].split('_')):
                torch.manual_seed(s['seed'] + index * 1009)
                adapter = worker.make_adapter(name, s['dataset'], raw.shape[1], device)
                classes = int(np.max(split['y_cal'])) + 1
                model = adapter.build(classes).to(device); model.train(); models.append(model)
                prep, expected, provenance = build_preprocessor(name, s['dataset'], adapter, split)
                prep = prep.to(device)
                actual = prep(raw)
                delta = actual.detach().cpu().numpy() - expected
                rmse = float(np.sqrt(np.mean(delta.astype(np.float64) ** 2)))
                relative = rmse / max(float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))), 1e-8)
                if relative > 2e-4:
                    raise ValueError(f'{name}: differentiable preprocessing forward parity failed ({relative})')
                _, logits = adapter.forward(model, actual)
                loss = F.cross_entropy(logits, labels)
                gradient = torch.autograd.grad(loss, raw, create_graph=True, retain_graph=True)[0]
                if not torch.isfinite(gradient).all() or gradient.abs().sum() <= 0:
                    raise ValueError('No finite sensitivity to the common raw EEG input')
                gradients.append(gradient); ce.append(loss)
                details.append(dict(model=name, common_input_shape=list(raw.shape), model_input_shape=list(actual.shape),
                    forward_rmse=rmse, forward_relative_rmse=relative,
                    raw_input_gradient_norm=float(gradient.detach().norm().item()), **provenance))
            normalized = [F.normalize(g.flatten(1), dim=1, eps=1e-12) for g in gradients]
            terms = [(normalized[i] - normalized[1 - i].detach()).square().sum(1).mean() for i in range(2)]
            for index, model in enumerate(models):
                values = torch.autograd.grad(terms[index], [v for v in model.parameters() if v.requires_grad],
                    retain_graph=True, allow_unused=True)
                norm = sum(float(v.detach().square().sum()) for v in values if v is not None) ** .5
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError('Input attention does not yield a valid second-order parameter gradient')
                details[index]['attention_second_order_parameter_gradient_norm'] = norm
            total = sum(ce) + .1 * sum(terms)
            total.backward()
            for index, model in enumerate(models):
                before = [v.detach().clone() for v in model.parameters() if v.requires_grad]
                opt = torch.optim.SGD(model.parameters(), lr=1e-5)
                opt.step()
                updated = [v for v in model.parameters() if v.requires_grad]
                change = max(float((v.detach() - old).abs().max()) for v, old in zip(updated, before))
                if not np.isfinite(change) or change <= 0:
                    raise ValueError('The diagnostic optimizer did not change any model parameter')
                details[index]['actual_parameter_update_max_abs'] = change
        result = dict(diagnostic_revision=2, diagnostic_implementation_sha256=p.sha(__file__), status='passed', method='common_raw_input_gradient_attention',
            scope='one_training_batch_feasibility_only', job=s, models=details,
            attention_losses=[float(v.detach()) for v in terms], raw_axes='native_electrode_x_1000',
            preprocessing_ea_fit='training_fold_only_and_fixed', final_test_evaluated=False,
            classification_improvement_established=False, math_sdpa_for_double_backward=True)
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        result = dict(diagnostic_revision=2, diagnostic_implementation_sha256=p.sha(__file__), status='unsupported_or_failed', method='common_raw_input_gradient_attention',
            scope='one_training_batch_feasibility_only', job=s, models=details,
            error=f'{type(exc).__name__}: {exc}', classification_improvement_established=False,
            final_test_evaluated=False)
    p.write_json(out / 'evaluation.json', result)
    p.write_json(out / 'gradient_feasibility.json', result)


def main():
    import argparse
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--resource-marker',default='')
    args=parser.parse_args()
    if not args.smoke:parser.error('This command is a calibration-only diagnostic')
    c=p.settings();root,_=p.roots(c);out=require_external_output(args.folder)
    frozen=json.loads((root/'frozen.json').read_text());s=json.loads((out/'job.json').read_text())
    if p.fingerprint()[0]!=frozen['runtime_sha256'] or p.digest(frozen)!=s['frozen_hash']:raise ValueError('Pilot source identity changed')
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit(s,c,frozen,args.gpu,out)


if __name__=='__main__':main()
