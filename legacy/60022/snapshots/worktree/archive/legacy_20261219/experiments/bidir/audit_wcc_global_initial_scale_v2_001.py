"""One-batch, no-update initialization and head scale audit; calibration training only."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k] = "1"
import json
import numpy as np
import torch
from torch.nn import functional as F
from experiments.bidir import run_wcc_global_controls_001 as r

def build_cpu(frozen, split, student):
    device = torch.device('cpu')
    ref = r.old.student_ref(frozen, student, 1, 666)
    identity, recipe = ref['identity'], ref['parameters']['randomness']
    channels = int(split['x_cal_raw'].shape[1])
    if recipe['implementation'] == 'model_isolated_streams_v1':
        seed = 666 + frozen['protocol']['model_seed_offsets'][student]
        with r.fixed.initialization_rng(seed, device):
            adapter = r.replay.adapter(student, r.old.DATASET, channels, device)
            net = adapter.build(2)
    else:
        assert recipe['implementation'] == 'legacy_pair_global_stream_v1'
        names = identity['pair'].split('_')
        with r.fixed.initialization_rng(666, device):
            adapters = [r.replay.adapter(n, r.old.DATASET, channels, device) for n in names]
            models = [a.build(2) for a in adapters]
        adapter, net = adapters[names.index(student)], models[names.index(student)]
    old = r.protocol.read(r.old_folder('cbramod',1,666) / 'evaluation.json')
    assert r.fixed.state_hash(net) == old['students'][student]['arms']['B_global']['initial_model_sha256']
    train, _, _ = r.fixed.prepare_input(student, r.old.DATASET, split, adapter)
    return adapter, net, train

def main():
    torch.set_num_threads(1)
    frozen = r.load_frozen()
    split = r.old.inner_split(frozen, 1, 666)
    source = r.old_target_folder("cbramod", 1, 666) / "targets.npz"
    with np.load(source, allow_pickle=False) as z:
        targets = torch.from_numpy(z["targets"][5].copy())
    q, mass = r.global_target(targets, 4.)
    out = {}
    for student in r.old.STUDENTS:
        adapter, net, train = build_cpu(frozen, split['split'], student)
        net.eval().requires_grad_(False)
        entry = r.old.entry(frozen, "cbramod", student)
        mod = entry["module"]
        cfg = r.old.opt_config(entry["student"])
        seed = 666 + int(frozen["protocol"]["model_seed_offsets"][student]) + int(mod["head_seed_offset"])
        temp = r.receiver(net, student, "cam", 2, seed, input_samples=train.shape[-1], target_steps=4)
        full = r.FullWidthFC(net, student, temp)
        temp.eval(); full.eval()
        with torch.no_grad():
            adapter.forward(net, train[:8])
        feature_shape = list(full._feature.shape)
        raw, maps = r.take(temp, 8)
        fc, _ = r.take(full, 8)
        pooled = F.adaptive_avg_pool1d(maps, 4).mean(-1)
        def measure(head, logits):
            head.zero_grad(set_to_none=True)
            loss = r.trial_kd(logits, q[:8], mass[:8], 4.)
            loss.backward(retain_graph=True)
            return dict(parameters=sum(p.numel() for p in head.parameters()),
                        weight_l2=float(torch.sqrt(sum(p.detach().square().sum() for p in head.parameters()))),
                        gradient_l2=float(torch.sqrt(sum(p.grad.square().sum() for p in head.parameters() if p.grad is not None))),
                        centered_logit_rms=float((logits.detach()-logits.detach().mean(1,keepdim=True)).square().mean().sqrt()),
                        kd=float(loss.detach()))
        out[student] = dict(native_input_shape=feature_shape,
            native_mean_vs_fc_max=float((raw.detach()-fc.detach()).abs().max()),
            pooled_vs_fc_max=float((pooled.detach()-fc.detach()).abs().max()),
            temporal=measure(temp, pooled), full_fc=measure(full, fc),
            head_lr=cfg["lr"]*float(mod["head_lr_mult"])*max(1.,float(mod["low_shot_lr_ref_trials"])/29),
            temperature=mod["temperature"], kd_weight=mod["kd_weight"],
            note="Single initial training minibatch, eval mode, no optimizer updates; gradients of unscaled KD.")
        full.close(); temp.close()
    p = r.ROOT / "initial_scale_audit_v2.json"
    r.old.write_json(p, out)
    print(json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
