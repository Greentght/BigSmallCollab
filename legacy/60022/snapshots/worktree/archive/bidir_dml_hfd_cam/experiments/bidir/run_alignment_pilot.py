"""Add independent alignment losses without editing the frozen DML/CV worker."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key] = '1'

import argparse
import fcntl
import json
from pathlib import Path

import torch

from collab.attention_transfer_all import AttentionTransferAll
from collab.latent_alignment import LatentAlignment
from experiments.bidir import alignment_pilot_protocol as p
from experiments.bidir.repair_eight_losses import linear_ramp
from experiments.storage import require_external_output


def run(s, c, frozen, gpu, out, smoke=False, stop_after=None):
    from experiments.bidir import run_repair_eight as worker, run_repair_cv as cv_worker
    # The control entry runs the retained AT kernel without any new feature loss.
    original_heads = worker.build_heads
    original_check = worker.check_initial
    original_losses = worker.repair_losses
    models, heads = [], []
    holder = {}
    condition = s['profile']

    def build_heads(model, name, classes):
        head = original_heads(model, name, classes)
        models.append(model); heads.append(head)
        return head

    def check_initial(identity, context, legacy):
        original_check(identity, context, legacy)
        if legacy:
            raise ValueError('This first pilot covers native independent-RNG recipes only')
        if condition in ('projected_dp', 'position_relation', 'position_attention'):
            module = LatentAlignment(s['pair'].split('_'), identity['channels'], condition,
                c['dimension'], c['max_positions'], s['seed'], c['relation_temperature']).to(f'cuda:{gpu}')
            for head, receiver in zip(heads, module.receivers):
                # Existing head optimizer groups and resume state now own these weights.
                head.add_module('pilot_projection', receiver)
            holder.update(module=module, features=AttentionTransferAll(*models, *s['pair'].split('_')))
            identity['latent_alignment'] = dict(method=condition, dimension=c['dimension'],
                max_positions=c['max_positions'], layer_index=1, weights=c['directional_weight'],
                warmup_epochs=c['warmup_epochs'], ramp_epochs=c['ramp_epochs'],
                temperature=c['relation_temperature'], references='frozen_random_per_peer',
                initial_sha256=worker.state_hash(module),
                loss_normalization='mean_trial_unit_vector_squared_distance' if condition == 'projected_dp'
                    else 'mean_offdiagonal_cosine_MSE' if condition == 'position_relation'
                    else 'mean_row_KL_T_squared', physical_electrode_map=False)

    def losses(outputs, y, params, epoch):
        values = original_losses(outputs, y, params, epoch)
        if condition not in ('projected_dp', 'position_relation', 'position_attention'):
            return values
        maps = holder['features'].take(len(y))
        ramp = linear_ramp(epoch, c['warmup_epochs'], c['ramp_epochs'])
        if not ramp:
            return values
        extra, info = holder['module'](maps)
        probe_path = out / 'alignment_probe.json'
        if not probe_path.exists():
            probes = []
            for side in range(2):
                gradients = torch.autograd.grad(extra[side], [maps[side][1], maps[1 - side][1]],
                    retain_graph=True, allow_unused=True)
                own, peer = gradients
                if own is None or not torch.isfinite(own).all() or own.abs().sum() <= 0 or peer is not None:
                    raise ValueError('Alignment must update its own backbone and detach the peer')
                projection_grad = None
                if condition == 'projected_dp':
                    receiver = holder['module'].receivers[side]
                    g = torch.autograd.grad(extra[side], receiver.weight, retain_graph=True)[0]
                    if not torch.isfinite(g).all() or g.abs().sum() <= 0:
                        raise ValueError('The receiving projector has no valid gradient')
                    projection_grad = float(g.norm().item())
                probes.append(dict(own_feature_gradient_norm=float(own.norm().item()),
                    peer_gradient_is_none=True, projector_gradient_norm=projection_grad))
            p.write_json(probe_path, dict(epoch=epoch, method=condition, sides=probes,
                raw_losses=[float(v.detach()) for v in extra], **info))
        return [v + c['directional_weight'] * ramp * e for v, e in zip(values, extra)]

    worker.build_heads = build_heads
    worker.check_initial = check_initial
    worker.repair_losses = losses
    try:
        cv_worker.run(s, c, frozen, gpu, out, smoke, stop_after)
    finally:
        worker.build_heads = original_heads
        worker.check_initial = original_check
        worker.repair_losses = original_losses
        if 'features' in holder:
            holder['features'].close()
    if stop_after:
        return
    path = out / 'evaluation.json'
    doc = json.loads(path.read_text())
    doc['method'] = s['method']
    doc['pilot_reference'] = frozen['baselines'][p.address(s)]
    doc['pilot_scope'] = dict(subjects=c['subjects'], seeds=c['seeds'], inner_folds=3,
                             final_test_evaluated=False, published_recipe_updated=False)
    if (out / 'alignment_probe.json').exists():
        doc['alignment_probe'] = json.loads((out / 'alignment_probe.json').read_text())
    p.write_json(path, doc)
    if not smoke:
        p.write_json(out / 'completion.json', dict(job_id=s['id'], evaluation_sha256=p.sha(path),
            predictions_sha256=p.sha(out / 'predictions.npz')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--input-gradient-audit', action='store_true')
    parser.add_argument('--resource-marker', default='')
    args = parser.parse_args()
    c = p.settings(); root, report = p.roots(c)
    out = require_external_output(args.folder)
    s = json.loads((out / 'job.json').read_text()); frozen = json.loads((root / 'frozen.json').read_text())
    if p.fingerprint()[0] != frozen['runtime_sha256'] or s['frozen_hash'] != p.digest(frozen):
        raise ValueError('Pilot numerical identity changed')
    if p.digest({k: v for k, v in s.items() if k != 'id'}) != s['id']:
        raise ValueError('Pilot job changed')
    if not args.smoke:
        if s not in json.loads((report / 'manifest.json').read_text())['jobs']:
            raise ValueError('Outside the frozen pilot manifest')
        if p.complete(root, s):
            return
    if args.stop_after and not args.smoke:
        parser.error('Resume diagnostics are calibration-only')
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.input_gradient_audit:
            if not args.smoke:
                parser.error('Input-gradient feasibility checks are calibration-only')
            from experiments.bidir.audit_input_attention import audit
            audit(s, c, frozen, args.gpu, out)
        else:
            run(s, c, frozen, args.gpu, out, args.smoke, args.stop_after)


if __name__ == '__main__':
    main()
