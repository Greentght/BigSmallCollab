"""One native trainer. Methods own their heads and objectives, never the split."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import p300_ssvep_wcc_v4_protocol as erp
from experiments.bidir import wcc_final_preprocessing as prep

from .config import MI, TEACHERS, file_sha, require


@dataclass
class Task:
    plan: dict
    split: dict
    device: torch.device

    def __post_init__(self):
        self.d = self.plan["dataset"]
        self.p = self.plan["params"]
        self.method = self.plan["method"]
        self.seed = self.plan["seed"]
        self.protocol = self.plan["protocol"]
        self.classes = self.protocol["classes"]
        self.names = self.plan["key"].split("_")
        labels = np.asarray(self.split["y_cal"], dtype=np.int64).reshape(-1)
        self.y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        weighted = self.d not in MI and self.protocol["datasets"][self.d]["weighted_ce"]
        w = erp.class_weights(labels, self.classes, weighted)
        self.weight = (
            None if w is None else torch.as_tensor(w, dtype=torch.float32, device=self.device)
        )
        self.trace = {"class_weights": None if w is None else w.tolist(), "models": {}}

    def inner(self, train, hold):
        # No outer test data or labels enter the fold.
        split = {
            "y_cal": self.split["y_cal"][train],
            "x_cal_raw": self.split["x_cal_raw"][train],
            "x_test_raw": self.split["x_cal_raw"][hold],
        }
        return Task(self.plan, split, self.device)


def load_task(plan, device):
    d, s, z, pr = (plan[k] for k in ("dataset", "subject", "seed", "protocol"))
    if d in MI:
        src, sp, train, test = fixed.data_for(d, s - 1, z, pr)
        source = src.source_manifest_sha256
    else:
        src, sp = erp.load_split(dict(dataset=d, subject=s, seed=z), pr)
        train, test = sp["uids_cal"], sp["uids_test"]
        for k in ("cal", "test"):
            sp[f"x_{k}_raw"] = sp.pop(f"x_{k}")
        source = getattr(src, "source_manifest_sha256", None)
    require(len(set(train + test)) == len(train) + len(test), "duplicate or overlapping trials")
    require(
        len(train) == len(sp["y_cal"]) and len(test) == len(sp["y_test"]),
        "inconsistent trial counts",
    )
    if d == "BNCI2014001":
        require((len(train), len(test)) == (43, 101), "MI-001 split drift")
    task = Task(plan, sp, device)
    task.trace.update(
        source=source,
        calibration_uids=train,
        test_uids=test,
        arrays={k: fixed.array_sha(sp[k]) for k in ("x_cal_raw", "x_test_raw", "y_cal", "y_test")},
    )
    return task


def erp_native(t, name):
    from experiments.bidir.run_p300_ssvep_wcc_v4 import build

    sp, d, cfg = t.split, t.d, t.protocol
    seed = t.seed + cfg["model_seed_offsets"][name]
    stream = replay.IsolatedStream(
        fixed.ModelRNG(seed + cfg["model_dropout_seed_offset"], t.device)
    )
    trace = {}
    if name != "mirepnet":
        net, forward = build(name, d, t.seed, t.device, cfg)
        train, test = (erp.preprocess(sp[k], name, d, cfg) for k in ("x_cal_raw", "x_test_raw"))
    else:
        from scipy.signal import butter, resample_poly, sosfiltfilt

        from data import channels
        from experiments.distill.run_fewshot_structure_kd import _apply_ea, _fit_ea
        from models.mirepnet.adapter import MIRepNetAdapter

        with fixed.initialization_rng(seed, t.device):
            adapter = MIRepNetAdapter(device=t.device, dataset_name=d)
            net = adapter.build(t.classes)

        def forward(model, batch):
            return adapter.forward(model, batch)[1]

        def convert(x):
            x = resample_poly(np.asarray(x, dtype=np.float64), 250, 256, axis=-1)
            x = x[..., : cfg["datasets"][d]["samples_250"]]
            if t.classes == 2:
                x = sosfiltfilt(
                    butter(4, (0.5, 40), fs=250, btype="bandpass", output="sos"), x, axis=-1
                )
            return x.astype(np.float32)

        cal = convert(sp["x_cal_raw"])
        ea = _fit_ea(cal)
        names = [x.upper() for x in getattr(channels, d + "_chn_names")]
        require(len(names) == cal.shape[1], "MIRepNet channel count mismatch")

        def pad(x):
            return torch.from_numpy(
                adapter._pad(_apply_ea(x, ea), adapter._template, names).astype(np.float32)
            )

        train, test = pad(cal), pad(convert(sp["x_test_raw"]))
        trace.update(channels=names, ea_sha256=fixed.array_sha(ea))
    trace.update(initial_model_sha256=fixed.state_hash(net))
    return net, forward, stream, train, test, trace


def cosine(optimizer, epoch, total):
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * 0.5 * (1 + np.cos(np.pi * epoch / total))


class Native:
    def __init__(self, t, name):
        import config

        self.t, self.name = t, name
        c = self.cfg = t.plan["native"][name]
        self.batch = c["batch_size"]
        self.epochs = c["epochs"]
        if t.d in MI:
            anchor = "_".join(c["randomness"].get("initialization_order", [])).lower()
            ref = dict(identity=dict(pair=anchor), parameters=c)
            a, net, stream, trace = replay.build(
                name, t.d, t.split, t.classes, t.seed, t.device, ref, t.protocol
            )
            train, test, trace["preprocessing"] = prep.prepare_input(name, t.d, t.split, a)

            def forward(model, x):
                features, z = a.forward(model, x)
                if t.method == "fusion_concat":
                    self.last_features = features.detach()
                return z
        else:
            net, forward, stream, train, test, trace = erp_native(t, name)
        if name in TEACHERS:
            path = config.weight_path(name)
            trace.update(pretrained_path=str(path), pretrained_sha256=file_sha(path))
        self.net, self.forward, self.stream = net, forward, stream
        require(torch.isfinite(train).all() and torch.isfinite(test).all(), "nonfinite input")
        self.train, self.test = train.to(t.device), test.to(t.device)
        self.order_hash = hashlib.sha256()
        self.generator = torch.Generator().manual_seed(
            t.seed + c["randomness"]["shuffle_seed_offset"]
        )
        trace.update(
            cal_sha256=fixed.array_sha(train.cpu().numpy()),
            eval_sha256=fixed.array_sha(test.cpu().numpy()),
        )
        self.trace = t.trace["models"][name] = trace
        cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[c["optimizer_type"]]
        self.opt = cls(
            net.parameters(),
            lr=c["lr"],
            weight_decay=c["weight_decay"],
            eps=c["optimizer_eps"],
            betas=tuple(c["optimizer_betas"]),
        )
        self.opt.param_groups[0]["base_lr"] = c["lr"]

    def native_features(self, batch):
        value = self.last_features
        require(value.shape[0] == batch, "invalid feature shape")
        return value.flatten(1)

    def attach(self, parameters, lr):
        self.opt.add_param_group(dict(params=list(parameters), lr=lr, base_lr=lr))
        self.trace["head_lr"] = lr

    def epoch(self, epoch, objective=None):
        self.net.train()
        order = torch.randperm(len(self.train), generator=self.generator)
        self.order_hash.update(order.numpy().tobytes())
        for idx in order.split(self.batch):
            self.opt.zero_grad(set_to_none=True)
            with self.stream.use(len(idx)):
                z = self.forward(self.net, self.train[idx])
            ce = F.cross_entropy(
                z, self.t.y[idx], weight=self.t.weight, label_smoothing=self.cfg["label_smoothing"]
            )
            loss = ce if objective is None else objective(idx, z, ce)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in self.opt.param_groups for p in g["params"]],
                self.cfg["clip_grad_norm"],
                error_if_nonfinite=True,
            )
            self.opt.step()
        cosine(self.opt, epoch, self.epochs)
        if epoch == self.epochs:
            self.trace.update(
                order_sha256=self.order_hash.hexdigest(), final_sha256=fixed.state_hash(self.net)
            )

    @torch.no_grad()
    def scores(self, x, extra=None):
        # Native constrained layers can renormalize weights even in eval mode.
        saved = [
            (m, m.weight.detach().clone())
            for m in self.net.modules()
            if type(m).__name__ in ("LinearWithConstraint", "Conv2dWithConstraint")
        ]
        training = self.net.training
        parts = []
        try:
            self.net.eval()
            with torch.random.fork_rng(
                devices=[self.t.device.index] if self.t.device.type == "cuda" else []
            ):
                for chunk in x.split(self.batch):
                    logits = self.forward(self.net, chunk)
                    parts.append((logits,) if extra is None else (logits, extra(len(chunk))))
        finally:
            for m, w in saved:
                m.weight.copy_(w)
            self.net.train(training)
        return tuple(torch.cat(v).detach() for v in zip(*parts))


class Features:
    def __init__(self, n):
        from collab.managed_readout import classifier

        self.value = None
        self.handle = classifier(n.net, n.name).register_forward_pre_hook(self.capture)

    def capture(self, layer, args):
        self.value = args[0].flatten(1)

    def take(self, size):
        value, self.value = self.value, None
        require(value is not None and len(value) == size, "classifier input shape changed")
        return value

    def close(self):
        self.handle.remove()
