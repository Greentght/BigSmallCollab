"""One native trainer. Methods own their heads and objectives, never the split."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import mi as fixed
from . import preprocessing as prep
from . import rng as replay
from .optimization import make_optimizer, end_epoch
from .registry import MI, TEACHERS, file_sha, require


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
        weighted = self.plan["native"][self.names[0]]["weighted_ce"]
        require(weighted is False, "The retained MI protocols use unweighted cross-entropy")
        self.weight = None
        self.trace = {"class_weights": None, "models": {}}

    def inner(self, train, hold):
        # No outer test data or labels enter the fold.
        split = {
            "y_cal": self.split["y_cal"][train],
            "x_cal_raw": self.split["x_cal_raw"][train],
            "x_test_raw": self.split["x_cal_raw"][hold],
        }
        return Task(self.plan, split, self.device)


def load_task(plan, device):
    dataset, subject, seed, protocol = (
        plan[key] for key in ("dataset", "subject", "seed", "protocol")
    )
    require(dataset in MI, "Only the five retained MI datasets are supported")
    source, split, train, test = fixed.data_for(dataset, subject - 1, seed, protocol)
    require(len(set(train + test)) == len(train) + len(test), "duplicate or overlapping trials")
    require(
        len(train) == len(split["y_cal"]) and len(test) == len(split["y_test"]),
        "inconsistent trial counts",
    )
    split_policy = protocol["split"]
    if split_policy == fixed.split_utils.ORDERED_FEWSHOT_SPLIT_POLICY:
        source_y = np.asarray(source.y)[np.asarray(source.subjects) == subject - 1]
        per_class_counts = []
        for label in np.unique(source_y):
            source_count = int(np.count_nonzero(source_y == label))
            expected_cal = max(1, int(source_count * protocol["calibration_fraction"]))
            expected_test = source_count - expected_cal
            actual_cal = int(np.count_nonzero(split["y_cal"] == label))
            actual_test = int(np.count_nonzero(split["y_test"] == label))
            require(
                (actual_cal, actual_test) == (expected_cal, expected_test),
                f"{dataset} ordered per-class split drift for class {label}",
            )
            per_class_counts.append((expected_cal, expected_test))
        expected_counts = tuple(sum(pair[i] for pair in per_class_counts) for i in (0, 1))
        require(
            (len(train), len(test)) == expected_counts,
            f"{dataset} ordered split total drift: expected {expected_counts}",
        )
        frozen_counts = {
            "BNCI2014001": (42, 102),
            "BNCI2014001-4": (84, 204),
        }
        if dataset in frozen_counts:
            require(
                (len(train), len(test)) == frozen_counts[dataset],
                f"{dataset} ordered split identity drift",
            )
    elif split_policy == fixed.split_utils.LEGACY_FEWSHOT_PROTOCOL:
        if dataset == "BNCI2014001":
            require((len(train), len(test)) == (43, 101), "MI-001 legacy split drift")
    task = Task(plan, split, device)
    task.trace.update(
        source=source.source_manifest_sha256,
        calibration_uids=train,
        test_uids=test,
        arrays={key: fixed.array_sha(split[key])
                for key in ("x_cal_raw", "x_test_raw", "y_cal", "y_test")},
    )
    return task

class Native:
    def __init__(self, t, name):
        import config

        self.t, self.name = t, name
        c = self.cfg = t.plan["native"][name]
        self.batch = c["batch_size"]
        self.epochs = c["epochs"]
        require(t.d in MI, "Only the five retained MI datasets are supported")
        anchor = "_".join(c["randomness"].get("initialization_order", [])).lower()
        reference = dict(identity=dict(pair=anchor), parameters=c)
        adapter, net, stream, trace = replay.build(
            name, t.d, t.split, t.classes, t.seed, t.device, reference
        )
        train, test, trace["preprocessing"] = prep.prepare_input(
            name, t.d, t.split, adapter, input_preprocessing=c.get("input_preprocessing")
        )

        def forward(model, x):
            return adapter.forward(model, x)[1]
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
        self.opt = make_optimizer(
            net.parameters(),
            c,
            lr=c["lr"],
            weight_decay=c["weight_decay"],
            named_parameters=net.named_parameters(),
        )
        self.trace["optimizer_groups"] = [
            dict(
                weight_decay=float(group["weight_decay"]),
                parameter_count=sum(int(p.requires_grad) for p in group["params"]),
                parameter_numel=sum(p.numel() for p in group["params"] if p.requires_grad),
            )
            for group in self.opt.param_groups
        ]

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
            if self.cfg["clip_grad_norm"] > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in self.opt.param_groups for p in g["params"]],
                    self.cfg["clip_grad_norm"],
                    error_if_nonfinite=True,
                )
            self.opt.step()
        steps_per_epoch = (len(self.train) + self.batch - 1) // self.batch
        end_epoch(
            self.opt,
            self.cfg["lr_schedule"],
            epoch,
            self.epochs,
            steps_per_epoch=steps_per_epoch,
        )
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
