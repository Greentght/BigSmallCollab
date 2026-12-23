"""Standalone baseline runner for SEED and EEGMAT (CBraMod, NeuroGPT, IFNet, EEGNet, ADFCNN + CSP_LDA)."""
from __future__ import annotations

from experiments.finetune import seed_eegmat_baselines_protocol as p  # thread limits first

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import time

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch
from torch.nn import functional as F

mne.set_log_level("ERROR")


@contextmanager
def seeded(seed: int, device: torch.device):
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


class ModelRNG:
    def __init__(self, seed: int, device: torch.device):
        self.device = device
        self.cpu = torch.Generator().manual_seed(seed).get_state()
        self.cuda = (
            torch.Generator(device=device).manual_seed(seed).get_state()
            if device.type == "cuda"
            else None
        )

    @contextmanager
    def use(self):
        with torch.random.fork_rng(devices=[self.device.index] if self.cuda is not None else []):
            torch.set_rng_state(self.cpu)
            if self.cuda is not None:
                torch.cuda.set_rng_state(self.cuda, self.device)
            try:
                yield
            finally:
                self.cpu = torch.get_rng_state()
                if self.cuda is not None:
                    self.cuda = torch.cuda.get_rng_state(self.device)


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build(name: str, dataset: str, seed: int, device: torch.device, recipe: dict):
    ds_spec = recipe["datasets"][dataset]
    channels = int(ds_spec["channels"])
    classes = int(ds_spec["classes"])
    samples_250 = int(ds_spec["samples_250"])
    arch = recipe["architecture"][name]
    with seeded(seed + int(recipe["model_seed_offsets"][name]), device):
        if name == "cbramod":
            from models.cbramod.adapter import _CBraModModel
            model = _CBraModModel(
                classes,
                channels,
                n_patch=int(ds_spec["cbramod_n_patch"]),
                dropout=float(arch["dropout"]),
                feature_head=str(arch["feature_head"]),
                pretrain=p.config.weight_path("cbramod"),
            ).to(device)
            forward = lambda m, x: m(x)[1]
        elif name == "neurogpt":
            from models.neurogpt.adapter import NeuroGPTAdapter
            adapter = NeuroGPTAdapter(
                device=device,
                input_channels=channels,
                samples=samples_250,
                head_dropout=float(arch["head_dropout"]),
            )
            model = adapter.build(classes)
            forward = lambda m, x: m(x)[1]
        elif name == "ifnet":
            from models.ifnet.ifnet import IFNet
            model = IFNet(
                channels,
                samples_250,
                classes,
                use_filter_bank=True,
                patch_size=int(ds_spec["ifnet_patch_size"]),
            ).to(device)
            forward = lambda m, x: m(x)
        elif name == "eegnet":
            from models.eegnet.residual_eegnet import ResidualEEGNet
            model = ResidualEEGNet(channels, samples_250, classes).to(device)
            forward = lambda m, x: m(x)
        elif name == "adfcnn":
            from models.adfcnn.adfcnn import ADFCNN_Net
            model = ADFCNN_Net(channels, samples_250, classes).to(device)
            forward = lambda m, x: m(x)
        else:
            raise ValueError(f"Unsupported model: {name}")
    return model, forward


def make_optimizer(model: torch.nn.Module, model_cfg: dict, recipe: dict):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[model_cfg["optimizer"]]
    opt = cls(
        model.parameters(),
        lr=float(model_cfg["lr"]),
        weight_decay=float(model_cfg["weight_decay"]),
        eps=float(recipe["optimizer_eps"]),
        betas=tuple(recipe["optimizer_betas"]),
    )
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    return opt


def cosine_step(opt: torch.optim.Optimizer, epoch: int, epochs: int) -> None:
    scale = 0.5 * (1.0 + np.cos(np.pi * epoch / epochs))
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * scale


@torch.no_grad()
def evaluate(model: torch.nn.Module, forward, x: torch.Tensor, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    parts = []
    for chunk in x.split(batch_size):
        parts.append(forward(model, chunk.to(device)).cpu())
    return torch.cat(parts, dim=0).numpy()


def train_one(spec: dict, name: str, frozen: dict, split: dict, device: torch.device) -> dict:
    out = p.run_folder(spec, name)
    existing = p.validate_run(out, frozen, spec, name)
    if existing is not None:
        return existing

    recipe = frozen["recipe"]
    model_cfg = recipe["models"][name]
    epochs = int(recipe["epochs"])
    batch_size = int(model_cfg["batch_size"])

    started = time.monotonic()
    model, forward = build(name, spec["dataset"], spec["seed"], device, recipe)
    initial_sha256 = state_hash(model)
    rng = ModelRNG(spec["seed"] + int(recipe["model_seed_offsets"][name]) + int(recipe["model_dropout_seed_offset"]), device)
    opt = make_optimizer(model, model_cfg, recipe)

    x_cal = p.preprocess(split["x_cal"], name, spec["dataset"])
    x_test = p.preprocess(split["x_test"], name, spec["dataset"])
    y_cal = torch.from_numpy(split["y_cal"]).long().to(device)

    gen = torch.Generator().manual_seed(int(spec["seed"]) + int(recipe["shuffle_seed_offset"]))
    history = []

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_cal), generator=gen)
        total_loss = 0.0
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                logits = forward(model, x_cal[rows].to(device))
            loss = F.cross_entropy(logits, y_cal[rows], label_smoothing=float(recipe["label_smoothing"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {spec} {name} epoch {epoch + 1}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["clip_grad_norm"]))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient on {spec} {name} epoch {epoch + 1}")
            opt.step()
            total_loss += float(loss.detach()) * len(rows)
        cosine_step(opt, epoch + 1, epochs)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(y_cal)})

    test_logits = evaluate(model, forward, x_test, max(batch_size, 64), device)
    metrics = p.compute_metrics(split["y_test"], test_logits)
    split_rec = frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]
    result = {
        "spec": spec,
        "model": name,
        "role": "teacher" if name in p.TEACHERS else "student",
        "frozen_sha256": p.digest(frozen),
        "initial_model_sha256": initial_sha256,
        "resolved_parameters": model_cfg,
        "epochs": epochs,
        "split_identity": split_rec,
        "metrics": metrics,
        "wall_seconds": float(time.monotonic() - started),
        "evaluation_scope": "outer_test_final_only",
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "num_workers": 0,
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
    }

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "predictions.npz",
        y=split["y_test"],
        uids=np.asarray(split["uids_test"], dtype=str),
        logits=test_logits,
        prediction=test_logits.argmax(axis=1),
    )
    p.write_json(out / "training.json", {"history": history})
    p.write_json(out / "evaluation.json", result)
    p.write_json(
        out / "completion.json",
        {fn: p.sha256(out / fn) for fn in ("evaluation.json", "predictions.npz")},
    )
    p.validate_run(out, frozen, spec, name)
    print(
        f"[DONE] {spec['dataset']} s{spec['subject']:02d} seed{spec['seed']} {name:<8s} "
        f"BCA={metrics['balanced_accuracy']:.2f}% Acc={metrics['accuracy']:.2f}% ({result['wall_seconds']:.1f}s)",
        flush=True,
    )
    return result


def smoke_group(spec: dict, frozen: dict, split: dict, device: torch.device) -> None:
    recipe = frozen["recipe"]
    checks = []
    for name in p.MODELS:
        model, forward = build(name, spec["dataset"], spec["seed"], device, recipe)
        x = p.preprocess(split["x_cal"][:4], name, spec["dataset"]).to(device)
        y = torch.as_tensor(split["y_cal"][:4], dtype=torch.long, device=device)
        opt = make_optimizer(model, recipe["models"][name], recipe)
        z = forward(model, x)
        loss = F.cross_entropy(z, y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["clip_grad_norm"]))
        if not torch.isfinite(loss) or not torch.isfinite(grad_norm) or not torch.isfinite(z).all():
            raise ValueError(f"Non-finite smoke step on {spec['dataset']}/{name}")
        opt.step()
        checks.append({"model": name, "input_shape": list(x.shape), "logit_shape": list(z.shape)})
        del model, opt
    p.write_json(
        p.group_folder(spec) / "smoke.json",
        {"frozen_sha256": p.digest(frozen), "checks": checks, "optimizer_step_verified": True},
    )


def run_csp_lda_parity(frozen: dict) -> dict:
    """Deterministic EEG-FM-Compass CSP+LDA reference check (8-32 Hz @ 250 Hz, n_components=10)."""
    from data.seed_eegmat_source import load_source, split_fewshot

    torch.set_num_threads(1)
    summary = {}
    for ds in ("SEED", "EEGMAT"):
        src = load_source(ds)
        splits = split_fewshot(src)
        native_fs = int(src.sampling_rate)
        target_fs = 250
        g = int(np.gcd(target_fs, native_fs))
        sos = butter(4, [8.0, 32.0], fs=target_fs, btype="bandpass", output="sos")

        records = []
        for sp in splits:
            tr, te = sp["train_mask"], sp["test_mask"]
            x_tr = np.asarray(src.eeg_data[tr], dtype=np.float64)
            x_te = np.asarray(src.eeg_data[te], dtype=np.float64)
            y_tr, y_te = src.labels[tr], src.labels[te]
            if target_fs != native_fs:
                x_tr = resample_poly(x_tr, target_fs // g, native_fs // g, axis=-1)
                x_te = resample_poly(x_te, target_fs // g, native_fs // g, axis=-1)
            x_tr = sosfiltfilt(sos, x_tr, axis=-1)
            x_te = sosfiltfilt(sos, x_te, axis=-1)

            n_comp = min(10, x_tr.shape[1])
            csp = mne.decoding.CSP(n_components=n_comp, reg="ledoit_wolf", log=True, norm_trace=False)
            f_tr = csp.fit_transform(x_tr, y_tr)
            f_te = csp.transform(x_te)
            clf = LinearDiscriminantAnalysis()
            clf.fit(f_tr, y_tr)
            pred = clf.predict(f_te)
            bca = float(100.0 * balanced_accuracy_score(y_te, pred))
            acc = float(100.0 * accuracy_score(y_te, pred))
            records.append({"subject": int(sp["subject_id"]), "bca": bca, "acc": acc})

        mean_bca = float(np.mean([r["bca"] for r in records]))
        mean_acc = float(np.mean([r["acc"] for r in records]))
        paper = p.COMPASS_REFERENCE_BCA[ds]["CSP_LDA"]
        summary[ds] = {
            "mean_bca_percent": mean_bca,
            "mean_acc_percent": mean_acc,
            "compass_paper_bca_percent": paper,
            "diff_vs_paper_pp": mean_bca - paper,
            "subjects": records,
        }
        print(
            f"[CSP_LDA] {ds}: BCA={mean_bca:.2f}% (Compass paper: {paper:.2f}%, diff={mean_bca - paper:+.2f} pp)",
            flush=True,
        )
    p.write_json(p.ROOT / "csp_lda_parity.json", {"frozen_sha256": p.digest(frozen), "results": summary})
    return summary


def run_worker(args) -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))

    frozen = p.read_json(p.ROOT / "frozen.json")
    p.verify_frozen(frozen)

    if args.csp_lda:
        run_csp_lda_parity(frozen)
        return

    spec = {"dataset": args.dataset, "subject": int(args.subject), "seed": int(args.seed)}
    out = p.group_folder(spec)
    if args.folder and Path(args.folder).resolve() != out:
        raise ValueError("Folder mismatch")
    out.mkdir(parents=True, exist_ok=True)

    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        source, split = p.load_split(spec)
        expected = frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]
        if (
            source.manifest_sha256 != frozen["sources"][spec["dataset"]]["manifest_sha256"]
            or p.digest(split["uids_cal"]) != expected["cal_uid_sha256"]
            or p.digest(split["uids_test"]) != expected["test_uid_sha256"]
        ):
            raise ValueError("Source or split identity mismatch")

        if args.smoke:
            smoke_group(spec, frozen, split, device)
            return

        if p.group_complete(spec, frozen):
            return

        for model_name in p.MODELS:
            train_one(spec, model_name, frozen, split, device)

        if not p.group_complete(spec, frozen):
            raise ValueError(f"Group did not validate completely: {spec}")
        p.write_json(
            out / "group_completion.json",
            {"spec": spec, "frozen_sha256": p.digest(frozen), "models": list(p.MODELS)},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("SEED", "EEGMAT"))
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=p.SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--folder")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--csp-lda", action="store_true")
    run_worker(parser.parse_args())


if __name__ == "__main__":
    main()
