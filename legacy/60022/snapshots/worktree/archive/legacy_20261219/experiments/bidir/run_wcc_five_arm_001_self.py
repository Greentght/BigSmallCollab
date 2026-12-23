"""Self-WCC runner wrapper: pool native temporal maps into four WCC windows."""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import time
import torch
from torch.nn import functional as F

from experiments.bidir import wcc_five_arm_001 as n


def train_self_donor(frozen, student, subject, seed, inputs, orders, order_sha, device):
    cfg = n.opt_config(n.entry(frozen, "neurogpt", student)["student"])
    mod = n.entry(frozen, "neurogpt", student)["module"]
    donor_seed = seed + n.SELF_DONOR_OFFSET + int(frozen["protocol"]["model_seed_offsets"][student])
    adapter, donor, rng, init = n.fixed.build_model(
        student, n.DATASET, inputs["split"]["x_cal_raw"].shape[1], 2,
        donor_seed, device, frozen["protocol"],
    )
    train, _val, _prep = n.fixed.prepare_input(student, n.DATASET, inputs["split"], adapter)
    train = train.to(device)
    probe_seed = donor_seed + int(mod["probe_head_seed_offset"])
    head = n.receiver(
        donor, student, "cam", 2, probe_seed, input_samples=train.shape[-1],
        target_steps=int(mod["target_steps"]),
    ).to(device)
    probe_init = n.fixed.state_hash(head)
    opt = n.optimizer(donor, cfg)
    probe_lr = float(mod["probe_lr"]) * max(
        1.0, float(mod["low_shot_lr_ref_trials"]) / len(inputs["split"]["y_cal"])
    )
    probe_opt = torch.optim.AdamW(head.parameters(), lr=probe_lr, weight_decay=float(mod["probe_wd"]))
    probe_opt.param_groups[0]["base_lr"] = probe_lr
    labels = torch.as_tensor(inputs["split"]["y_cal"], dtype=torch.long, device=device)
    targets = torch.empty((100, len(labels), 2, int(mod["target_steps"])), device=device)
    updates, started = 0, time.monotonic()
    for ep, order in enumerate(orders):
        donor.train()
        for idx in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                logits = adapter.forward(donor, train[idx])[1]
            feature = getattr(head, "_feature", None)
            n.check(feature is not None, "Self probe did not capture donor features")
            head._feature = feature.detach()
            pooled, maps = n.take(head, len(idx))
            targets[ep, idx] = F.adaptive_avg_pool1d(maps.detach(), int(mod["target_steps"]))
            F.cross_entropy(logits, labels[idx], label_smoothing=cfg["label_smoothing"]).backward()
            torch.nn.utils.clip_grad_norm_(donor.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            donor.zero_grad(set_to_none=True)
            probe_opt.zero_grad(set_to_none=True)
            F.cross_entropy(pooled, labels[idx]).backward()
            n.check(all(p.grad is None for p in donor.parameters()), "Self probe gradient reached donor backbone")
            torch.nn.utils.clip_grad_norm_(head.parameters(), float(mod["probe_clip"]), error_if_nonfinite=True)
            probe_opt.step()
            updates += 1
        n.old.cross.cosine(opt, ep + 1, 100)
        n.old.cross.cosine(probe_opt, ep + 1, 100)
    torch.cuda.synchronize(device)
    trace = dict(
        donor_initial_model_sha256=init["initial_model_sha256"], donor_seed=donor_seed,
        probe_initial_sha=probe_init, probe_seed=probe_seed, probe_lr=probe_lr,
        updates=updates, train_sha=n.fixed.array_sha(train.cpu().numpy()),
        target_sha256=n.fixed.array_sha(targets.detach().cpu().numpy()),
        target_transform="adaptive_avg_pool1d native probe maps to 4 WCC windows",
        self_runner_sha256=n.fixed.sha(__file__), order_sha256=order_sha,
        train_seconds=time.monotonic() - started,
        probe_fit_scope="inner_train_labels_only", detach_verified=True,
        validation_labels_used_for_probe_fit=False,
    )
    head.close()
    return targets, trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", choices=n.STUDENTS, required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    frozen = n.get_frozen()
    n.train_self_donor = train_self_donor
    n.run_self(frozen, args.student, args.subject, args.seed, args.gpu)
    print("completed E_self", args.student, args.subject, args.seed, flush=True)


if __name__ == "__main__":
    main()
