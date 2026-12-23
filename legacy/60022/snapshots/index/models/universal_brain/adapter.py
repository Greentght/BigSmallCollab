"""AP-FT training with the official TwoPhaseCosine update sequence."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from neuraltrain.optimizers.base import TwoPhaseCosine

from config import weight_path
from experiments.storage import require_external_output
from models.base import ModelAdapter
from .model import UniversalBrainClassifier
from .montage import channel_positions
from .preprocessing import EegPreprocessor


def enforce_threads():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise RuntimeError('Universal Brain must start with one inter-op thread')


def make_schedule(optimizer, epochs, steps_per_epoch, probe_epochs=3, probe_lr=5e-4):
    if min(epochs, steps_per_epoch) < 1 or probe_epochs < 0:
        raise ValueError('epochs and batches must be positive; probe epochs must be nonnegative')
    schedule = TwoPhaseCosine(probe_lr=probe_lr, pct_start=.1)
    total = epochs * steps_per_epoch
    if probe_epochs == 0:
        # Same official warmup/cosine shape over one full-encoder phase. The
        # optimizer base LR is the peak; probe_lr has no numerical effect.
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: schedule._shape(step, 0, total))
    boundary = probe_epochs * steps_per_epoch
    if boundary < total:
        return schedule.build(optimizer, total_steps=total, unfreeze_step=boundary)
    # Explicit probe-only smoke/short run: upstream build rejects this boundary.
    # Keep the same warmup/cosine shape without inventing a fine-tuning phase.
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: probe_lr / optimizer.defaults['lr']
        * schedule._shape(step, 0, total))


def class_weights(y, num_classes):
    observed = np.unique(y)
    weights = np.ones(num_classes, dtype=np.float32)
    weights[observed] = compute_class_weight('balanced', classes=observed, y=np.asarray(y))
    return torch.as_tensor(weights)


def atomic_torch_save(payload, path):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


class UniversalBrainAdapter(ModelAdapter):
    name = 'universal_brain'

    def __init__(self, device='cpu', **cfg):
        enforce_threads()
        super().__init__(device, **cfg)
        self.preprocessor = EegPreprocessor(
            sample_rate=cfg.get('sample_rate', 250),
            source_band=cfg.get('source_band', (.1, 75.)),
            duration=cfg.get('duration', 4.), reference=cfg.get('reference'),
            bandpass_hz=cfg.get('bandpass_hz', (.1, 75.)))
        self.history = []

    def preprocess(self, X_raw):
        return torch.from_numpy(self.preprocessor.transform(X_raw))

    def fit_preprocess(self, X_raw):
        return torch.from_numpy(self.preprocessor.fit_transform(X_raw))

    def build(self, num_classes):
        encoder = self.cfg.get('encoder')
        checkpoint = self.cfg.get('checkpoint_dir')
        if encoder is None and checkpoint is None:
            checkpoint = weight_path(self.name)
        return UniversalBrainClassifier(
            num_classes, channel_positions(self.cfg['dataset_name']), checkpoint,
            encoder=encoder, emb_dim=self.cfg.get('emb_dim')).to(self.device)

    def forward(self, model, x):
        return model(x)

    def _autocast(self):
        return (torch.autocast('cuda', dtype=torch.bfloat16)
                if self.device.type == 'cuda' else nullcontext())

    @torch.no_grad()
    def predict_preprocessed(self, model, x):
        model.eval()
        feats, logits = [], []
        for batch in x.split(int(self.cfg.get('batch_size', 64))):
            with self._autocast():
                feat, logit = self.forward(model, batch.to(self.device))
            feats.append(feat.float().cpu().numpy())
            logits.append(logit.float().cpu().numpy())
        return np.concatenate(feats), np.concatenate(logits)

    def finetune(self, model, X_tr, y_tr, num_classes, *, validation=None,
                 preprocessed=False, checkpoint_path=None, resume=False,
                 identity_sha256=None, progress=True):
        """No test data accepted. Fewshot evaluates only the fixed final epoch.

        ``validation`` is (X_val, y_val); early stopping uses val loss, while
        the selected state maximizes val balanced accuracy as requested.
        Resume restores optimizer/scheduler/shuffle and all RNG states.
        """
        enforce_threads()
        epochs = int(self.cfg.get('epochs', 40))
        probe_epochs = int(self.cfg.get('probe_epochs', 3))
        bs = int(self.cfg.get('batch_size', 64))
        if epochs < 1 or bs < 1 or len(X_tr) == 0:
            raise ValueError('positive training epochs, batch size and calibration size required')
        protocol = self.cfg.get('protocol', 'fewshot')
        if protocol == 'fewshot' and validation is not None:
            raise ValueError('fewshot forbids validation-based selection')
        if protocol == 'neuralbench_ext' and validation is None:
            raise ValueError('neuralbench_ext requires separate validation subjects')
        if checkpoint_path is not None:
            checkpoint_path = require_external_output(checkpoint_path)
        if validation is not None and checkpoint_path is None:
            raise ValueError('validation selection requires an external checkpoint path')
        x = torch.as_tensor(X_tr, dtype=torch.float32) if preprocessed else self.fit_preprocess(X_tr)
        y = torch.as_tensor(y_tr, dtype=torch.long)
        generator = torch.Generator().manual_seed(int(self.cfg.get('seed', 0)) + 100003)
        loader = DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=True,
                            generator=generator, num_workers=0, drop_last=False)
        weights = (class_weights(y.numpy(), num_classes).to(self.device)
                   if self.cfg.get('class_weights', True) else None)
        criterion = nn.CrossEntropyLoss(weight=weights,
                                       label_smoothing=float(self.cfg.get('label_smoothing', .1)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(self.cfg.get('lr', 1e-4)),
                                      weight_decay=float(self.cfg.get('probe_weight_decay', 0.)))
        scheduler = make_schedule(optimizer, epochs, len(loader), probe_epochs,
                                 float(self.cfg.get('probe_lr', 5e-4)))
        if probe_epochs == 0:
            model.unfreeze_encoder()
        else:
            model.freeze_encoder()
        start, best_acc, best_loss, wait, selected = 0, -float('inf'), float('inf'), 0, None
        best_path = checkpoint_path.with_name('best.pt') if checkpoint_path is not None else None
        if resume:
            if checkpoint_path is None or not checkpoint_path.is_file():
                raise FileNotFoundError('no matching interrupted training checkpoint to resume')
            state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if state['identity_sha256'] != identity_sha256:
                raise ValueError('resume identity mismatch')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            generator.set_state(state['shuffle_rng'])
            torch.set_rng_state(state['torch_rng'])
            np.random.set_state(state['numpy_rng'])
            random.setstate(state['python_rng'])
            if self.device.type == 'cuda':
                torch.cuda.set_rng_state(state['cuda_rng'], self.device)
            start, best_acc, best_loss, wait, selected = (
                state[k] for k in ('next_epoch', 'best_acc', 'best_loss', 'wait', 'selected_epoch'))
            self.history = state['history']
            if selected is not None and not best_path.is_file():
                raise FileNotFoundError('resume best validation checkpoint is missing')
        val_x = val_y = None
        if validation is not None:
            val_x = (torch.as_tensor(validation[0], dtype=torch.float32) if preprocessed
                     else self.preprocess(validation[0]))
            val_y = torch.as_tensor(validation[1], dtype=torch.long, device=self.device)

        def targets(labels):
            # NeuralBench LabelEncoder returns one-hot targets. With class weights,
            # soft-target CE has a different denominator from hard-target CE.
            return (nn.functional.one_hot(labels, num_classes).float()
                    if protocol == 'neuralbench_ext' else labels)

        for epoch in range(start, epochs):
            if validation is not None and wait >= int(self.cfg.get('patience', 10)):
                break
            if epoch >= probe_epochs:
                model.unfreeze_encoder()
            wd = float(self.cfg.get('weight_decay', .05) if epoch >= probe_epochs
                       else self.cfg.get('probe_weight_decay', 0.))
            for group in optimizer.param_groups:
                group['weight_decay'] = wd
            model.train()  # upstream freeze changes requires_grad, not dropout mode
            losses, lrs = [], []
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    _, logits = self.forward(model, xb.to(self.device))
                    loss = criterion(logits, targets(yb.to(self.device)))
                if not torch.isfinite(loss):
                    raise FloatingPointError('non-finite AP-FT loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(self.cfg.get('grad_clip', 1.)))
                lrs.append(optimizer.param_groups[0]['lr'])
                optimizer.step()
                scheduler.step()  # Lightning interval=step, after the update
                losses.append(float(loss.detach()))
            record = {'epoch': epoch + 1, 'phase': 'ft' if epoch >= probe_epochs else 'probe',
                      'train_loss': float(np.mean(losses)), 'lr_first': lrs[0],
                      'lr_last': lrs[-1], 'weight_decay': wd, 'updates': len(loader)}
            if validation is not None:
                _, logits = self.predict_preprocessed(model, val_x)
                with torch.no_grad():
                    val_loss = float(criterion(torch.as_tensor(logits, device=self.device), targets(val_y)))
                acc = float(balanced_accuracy_score(val_y.cpu(), logits.argmax(1)))
                if acc > best_acc:
                    best_acc, selected = acc, epoch + 1
                    atomic_torch_save({'model': model.state_dict(), 'identity_sha256': identity_sha256}, best_path)
                if val_loss < best_loss - float(self.cfg.get('early_stopping_min_delta', 1e-4)):
                    best_loss, wait = val_loss, 0
                else:
                    wait += 1
                record.update(val_loss=val_loss, val_bal_acc=acc)
            self.history.append(record)
            if progress:
                print(record, flush=True)
            if checkpoint_path is not None:
                atomic_torch_save({
                    'identity_sha256': identity_sha256, 'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'shuffle_rng': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                    'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
                    'cuda_rng': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None,
                    'next_epoch': epoch + 1, 'best_acc': best_acc, 'best_loss': best_loss,
                    'wait': wait, 'selected_epoch': selected, 'history': self.history,
                }, checkpoint_path)
            if validation is not None and wait >= int(self.cfg.get('patience', 10)):
                break
        if validation is not None:
            state = torch.load(best_path, map_location='cpu', weights_only=False)
            if state['identity_sha256'] != identity_sha256:
                raise ValueError('best checkpoint identity mismatch')
            model.load_state_dict(state['model'])
        self.selected_epoch = selected if validation is not None else epochs
        return model


ADAPTER = UniversalBrainAdapter
