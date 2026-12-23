"""Multi-layer, multi-classifier heads for ordinary CE and logit KD.

The shared student backbone is unchanged. Two lightweight auxiliary heads read
fixed, architecture-specific feature taps; the original classifier is always
the deep head and is the only head used for final prediction.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from collab.seed import set_seed


METHOD_CE = 'MultiHead_CE'
METHOD_KD = 'MultiHead_KD'


def _parameter_hash(state_dict):
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        digest.update(name.encode('utf-8'))
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _array_hash(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode('ascii'))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


class MultiHeadStudent(nn.Module):
    """One existing student plus two heads attached to real feature depths."""

    def __init__(self, backbone: nn.Module, student: str, num_classes: int,
                 n_electrodes: int, auxiliary_seed: int):
        super().__init__()
        self.backbone = backbone
        self.student = str(student).lower()
        self.num_classes = int(num_classes)
        self._captured: dict[str, torch.Tensor] = {}

        if self.student == 'ifnet':
            shallow_channels = int(backbone.stem.sconv.conv.out_channels)
            middle_channels = int(backbone.stem.tconv[0].conv.out_channels)
            self.shallow_readout = 'time_mean'
            self.middle_readout = 'time_mean'
            self.tap_modules = {
                'shallow': backbone.stem.sconv,
                'middle': backbone.stem.interFre,
            }
            shallow_dim, middle_dim = shallow_channels, middle_channels
            self.head_metadata = {
                'shallow_tap': 'stem.sconv',
                'middle_tap': 'stem.interFre',
                'shallow_readout': 'time_mean',
                'middle_readout': 'time_mean',
            }
        elif self.student == 'eegnet':
            shallow_channels = int(backbone.conv1.out_channels)
            middle_channels = int(backbone.conv3_pointwise.out_channels)
            self.shallow_readout = 'electrode_log_power'
            self.middle_readout = 'time_bins_4'
            self.tap_modules = {
                'shallow': backbone.batchnorm1,
                'middle': backbone.pooling2,
            }
            shallow_dim = shallow_channels * int(n_electrodes)
            middle_dim = middle_channels * 4
            self.head_metadata = {
                'shallow_tap': 'batchnorm1',
                'middle_tap': 'pooling2_before_dropout',
                'shallow_readout': 'log(mean(square(x),time)+1e-6), preserve_electrodes',
                'middle_readout': 'adaptive_avg_pool2d((1,4))',
            }
        elif self.student == 'adfcnn':
            branch_channels = int(backbone.backbone.spectral_1[0].out_channels)
            self.shallow_readout = 'electrode_log_power'
            self.middle_readout = 'time_bins_4'
            self.tap_modules = {
                'spectral_1': backbone.backbone.spectral_1,
                'spectral_2': backbone.backbone.spectral_2,
                'spatial_1': backbone.backbone.spatial_1,
                'spatial_2': backbone.backbone.spatial_2,
            }
            shallow_dim = branch_channels * 2 * int(n_electrodes)
            middle_dim = branch_channels * 4
            self.head_metadata = {
                'shallow_tap': 'backbone.spectral_1+spectral_2',
                'middle_tap': 'concat(backbone.spatial_1,spatial_2)_before_attention',
                'shallow_readout': 'log(mean(square(x),time)+1e-6), preserve_electrodes',
                'middle_readout': 'adaptive_avg_pool2d((1,4))',
            }
        else:
            raise ValueError(f'unsupported multihead student {student!r}')

        # Keep the backbone's initialization and subsequent dropout RNG stream
        # identical between the multihead CE and multihead KD conditions.
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.manual_seed(int(auxiliary_seed))
            self.shallow_head = nn.Linear(shallow_dim, self.num_classes)
            self.middle_head = nn.Linear(middle_dim, self.num_classes)
        device = next(backbone.parameters()).device
        self.shallow_head.to(device)
        self.middle_head.to(device)
        self._handles = [module.register_forward_hook(self._hook(name))
                         for name, module in self.tap_modules.items()]

    def _hook(self, name):
        def capture(_module, _inputs, output):
            self._captured[name] = output
        return capture

    def _feature(self, name):
        if name not in self._captured:
            raise RuntimeError(f'multihead feature tap {name!r} did not execute')
        return self._captured[name]

    @staticmethod
    def _log_power(x):
        # x: [batch, feature, electrode, time]
        if x.ndim != 4:
            raise RuntimeError(f'electrode power tap must be four-dimensional, got {x.shape}')
        power = x.square().mean(dim=-1).clamp_min(1e-6).log()
        return power.flatten(1)

    def forward(self, x):
        self._captured.clear()
        _features, deep_logits = self.backbone(x, return_features=True)
        if self.student == 'ifnet':
            shallow = self._feature('shallow').mean(dim=-1)
            middle = self._feature('middle').mean(dim=-1)
        elif self.student == 'eegnet':
            shallow = self._log_power(self._feature('shallow'))
            middle = F.adaptive_avg_pool2d(self._feature('middle'), (1, 4)).flatten(1)
        else:
            shallow_1 = self._log_power(self._feature('spectral_1'))
            shallow_2 = self._log_power(self._feature('spectral_2'))
            shallow = torch.cat((shallow_1, shallow_2), dim=1)
            spatial = torch.cat((self._feature('spatial_1'),
                                 self._feature('spatial_2')), dim=-1)
            middle = F.adaptive_avg_pool2d(spatial, (1, 4)).flatten(1)
        return [self.shallow_head(shallow), self.middle_head(middle), deep_logits]


def train_and_evaluate(*, args, method, dataset, teacher, student, key, seed,
                       X_tr, y_tr, X_te, y_te, subj_tr, tch, num_classes,
                       adapter, uid_tr, uid_te, device):
    """Train one multihead fold and score only the original deep classifier."""
    from collab.distill import ClassSubjectBalancedSampler
    from eval import metrics
    from sklearn.metrics import balanced_accuracy_score
    from experiments.distill import run_distill as runner

    # The shared distillation runner passes its device as a string.  Normalize
    # it here because the CUDA cleanup path below uses ``device.type``.
    device = torch.device(device)

    method = str(method)
    use_kd = method == METHOD_KD
    if method not in {METHOD_CE, METHOD_KD}:
        raise ValueError(f'unsupported multihead objective {method!r}')

    teacher_logits = None
    if use_kd:
        teacher_logits = np.asarray(tch.get('logits'), dtype=np.float32)
        if teacher_logits.shape != (len(y_tr), int(num_classes)) \
                or not np.isfinite(teacher_logits).all():
            raise ValueError('multihead KD needs aligned finite training teacher logits')

    set_seed(int(seed))
    backbone = adapter.build(int(num_classes))
    initial_state = {name: value.detach().cpu().clone()
                     for name, value in backbone.state_dict().items()}
    n_electrodes = int(X_tr.shape[1])
    bank = MultiHeadStudent(
        backbone, student, int(num_classes), n_electrodes,
        auxiliary_seed=(int(seed) + 104729) % (2**31 - 1),
    )
    initial_backbone_hash = _parameter_hash(initial_state)
    initial_model_hash = _parameter_hash(bank.state_dict())

    training_cfg = runner._student_runtime_cfg(student, dataset, 'loso', args, X_tr)
    epochs = int(training_cfg.get('epochs', 100))
    learning_rate = float(training_cfg.get('lr', 1e-3))
    weight_decay = float(training_cfg.get('weight_decay', 0.01))
    batch_size = int(training_cfg.get('batch_size', 16))
    temperature = float(args.temperature) if use_kd else 1.0
    lam_kd = float(args.lam_kd) if use_kd else 0.0

    x_train = adapter.preprocess(X_tr).detach().cpu()
    y_train = torch.as_tensor(np.asarray(y_tr), dtype=torch.long)
    if use_kd:
        target = torch.from_numpy(teacher_logits)
    else:
        target = torch.zeros((len(y_train), int(num_classes)), dtype=torch.float32)
    sample_index = torch.arange(len(y_train), dtype=torch.long)
    train_set = TensorDataset(x_train, y_train, target, sample_index)
    sampler = ClassSubjectBalancedSampler(
        np.asarray(y_tr), np.asarray(subj_tr), batch_size, int(num_classes),
        seed=int(seed),
    )
    loader = DataLoader(train_set, batch_sampler=sampler)

    optimizer = optim.AdamW(bank.parameters(), lr=learning_rate,
                            weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, batch_hashes = [], []
    bank.train()
    for epoch in range(epochs):
        ce_sum = kd_sum = total_sum = 0.0
        seen = correct = 0
        order_digest = hashlib.sha256()
        for xb, yb, tb, row_ids in loader:
            order_digest.update(row_ids.numpy().astype(np.int64, copy=False).tobytes())
            xb, yb = xb.to(device), yb.to(device)
            logits = bank(xb)
            ce_terms = [F.cross_entropy(z, yb) for z in logits]
            ce_loss = torch.stack(ce_terms).mean()
            if use_kd:
                teacher_probabilities = F.softmax(
                    tb.to(device).detach() / temperature, dim=1)
                kd_terms = [
                    F.kl_div(F.log_softmax(z / temperature, dim=1),
                             teacher_probabilities, reduction='none').sum(dim=1).mean()
                    for z in logits
                ]
                kd_loss = float(temperature) ** 2 * torch.stack(kd_terms).mean()
            else:
                kd_loss = ce_loss.new_zeros(())
            loss = ce_loss + float(lam_kd) * kd_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite {method} loss at epoch {epoch + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            n = int(len(yb))
            seen += n
            correct += int((logits[-1].detach().argmax(dim=1) == yb).sum().item())
            ce_sum += float(ce_loss.detach()) * n
            kd_sum += float(kd_loss.detach()) * n
            total_sum += float(loss.detach()) * n
        scheduler.step()
        batch_hashes.append(order_digest.hexdigest())
        denom = max(1, seen)
        history.append({
            'epoch': epoch + 1,
            'total_loss': total_sum / denom,
            'ce_loss': ce_sum / denom,
            'kd_loss': kd_sum / denom,
            'deep_train_accuracy': 100.0 * correct / denom,
            'n_train_batches': len(loader),
        })

    # The target subject is used only here, for the predeclared final deep head.
    bank.eval()
    x_test = adapter.preprocess(X_te)
    logits_by_batch = []
    with torch.inference_mode():
        for start in range(0, len(x_test), batch_size):
            output = bank(x_test[start:start + batch_size].to(device))[-1]
            logits_by_batch.append(output.detach().cpu())
    deep_logits = torch.cat(logits_by_batch, dim=0).numpy()
    predictions = deep_logits.argmax(axis=1).astype(np.int64)
    y_test = np.asarray(y_te, dtype=np.int64)
    evaluated = metrics.evaluate(y_test, predictions)
    balanced_accuracy = float(balanced_accuracy_score(y_test, predictions) * 100.0)
    prediction_counts = np.bincount(predictions, minlength=int(num_classes)).tolist()
    last = history[-1]
    input_policy = tch.get('_student_input_policy_sha256', '')

    row = {
        'dataset': dataset, 'subject': int(key) + 1, 'key': int(key),
        'session': runner._session_default(dataset), 'protocol': 'loso',
        'teacher': teacher, 'teacher_used': bool(use_kd), 'student': student,
        'teacher_artifact': runner._teacher_artifact_name(teacher, 'loso'),
        'seed': int(seed), 'method': method,
        'condition_label': 'multihead KD' if use_kd else 'multihead CE',
        'acc': float(evaluated['acc']), 'test_accuracy': float(evaluated['acc']),
        'test_balanced_accuracy': round(balanced_accuracy, 4),
        'kappa': float(evaluated['kappa']), 'test_kappa': float(evaluated['kappa']),
        'n_train': int(len(y_tr)), 'n_test': int(len(y_test)),
        'train_count': int(len(y_tr)), 'test_count': int(len(y_test)),
        'num_classes': int(num_classes),
        'teacher_train_acc_pct': '', 'teacher_train_uid_alignment': '',
        'teacher_artifact_path': tch.get('_artifact_info', {}).get('path', '') if use_kd else '',
        'teacher_artifact_sha256': tch.get('_artifact_info', {}).get('sha256', '') if use_kd else '',
        'teacher_target_manifest_path': tch.get('_manifest_path', '') if use_kd else '',
        'teacher_target_manifest_sha256': tch.get('_manifest_sha256', '') if use_kd else '',
        'teacher_checkpoint_sha256': tch.get('_manifest', {}).get('teacher_checkpoint_sha256', '') if use_kd else '',
        'source_manifest_sha256': tch.get('_source_manifest_sha256', ''),
        'student_input_manifest_sha256': tch.get('_student_input_manifest_sha256', ''),
        'student_input_policy_sha256': input_policy,
        'teacher_input_manifest_sha256': tch.get('_input_manifest_sha256', '') if use_kd else '',
        'teacher_input_policy_sha256': tch.get('_input_policy_sha256', '') if use_kd else '',
        'train_uid_hash': _array_hash(uid_tr), 'test_uid_hash': _array_hash(uid_te),
        'split_uid_hash': _array_hash(np.concatenate((uid_tr, uid_te), axis=0)),
        'initial_hash': initial_model_hash,
        'initial_state_hash': initial_model_hash,
        'initial_backbone_hash': initial_backbone_hash,
        'batch_order_hash': hashlib.sha256(''.join(batch_hashes).encode()).hexdigest(),
        'batch_order_hashes': json.dumps(batch_hashes),
        'lam_kd': lam_kd if use_kd else None,
        'lam_mi': 0.0, 'lam_mmd': 0.0,
        'temperature': temperature if use_kd else None,
        'weight_mode': 'all' if use_kd else 'none',
        'sampler': 'ClassSubjectBalancedSampler',
        'student_epochs': epochs, 'student_lr': learning_rate,
        'student_weight_decay': weight_decay, 'student_batch_size': batch_size,
        'mmd_sigmas': '', 'mmd_normalize': True, 'mmd_class_conditional': False,
        'optimizer': 'adamw', 'scheduler': 'CosineAnnealingLR',
        'preprocessing': json.dumps({
            'use_filter_bank': bool(training_cfg.get('use_filter_bank', False)),
            'in_channels': int(X_tr.shape[1]), 'samples': int(X_tr.shape[2]),
        }, sort_keys=True),
        'head_metadata': json.dumps(bank.head_metadata, sort_keys=True),
        'prediction_head': 'deep_original_classifier',
        'head_parameter_count': int(sum(p.numel() for p in bank.parameters())),
        'auxiliary_parameter_count': int(sum(p.numel() for p in bank.shallow_head.parameters())
                                         + sum(p.numel() for p in bank.middle_head.parameters())),
        'final_train_loss': float(last['total_loss']),
        'final_train_accuracy': float(last['deep_train_accuracy']),
        'final_ce_loss': float(last['ce_loss']), 'final_mi_loss': '',
        'teacher_student_prediction_agreement': '', 'mean_abs_probability_diff': '',
        'predicted_class_counts': json.dumps(prediction_counts),
        'collapse_flag': bool(len(np.unique(predictions)) < 2),
        'failure_status': 'complete', 'failure_reason': '',
    }
    del bank, backbone, optimizer, scheduler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return row


def smoke_one_fold(*, adapter, student: str, num_classes: int, X: np.ndarray,
                   seed: int, epochs: int = 2, device: torch.device,
                   y: np.ndarray | None = None):
    """Source-only architecture/loss smoke. It never evaluates target trials."""
    device = torch.device(device)
    set_seed(int(seed))
    backbone = adapter.build(int(num_classes))
    bank = MultiHeadStudent(backbone, student, int(num_classes), int(X.shape[1]),
                            (int(seed) + 104729) % (2**31 - 1)).to(device)
    initial_hash = _parameter_hash(bank.state_dict())
    bank.train()
    batch = adapter.preprocess(X[:min(16, len(X))]).to(device)
    if y is None:
        labels = torch.arange(len(batch), device=device) % int(num_classes)
    else:
        labels = torch.as_tensor(np.asarray(y[:len(batch)]), dtype=torch.long,
                                 device=device)
    teacher_logits = torch.zeros((len(batch), int(num_classes)), device=device)
    ce_terms = [F.cross_entropy(z, labels) for z in bank(batch)]
    ce = torch.stack(ce_terms).mean()
    kd_terms = [F.kl_div(F.log_softmax(z / 2.0, dim=1),
                          F.softmax(teacher_logits / 2.0, dim=1),
                          reduction='none').sum(dim=1).mean() for z in bank(batch)]
    loss = ce + 0.5 * 4.0 * torch.stack(kd_terms).mean()
    optimizer = optim.AdamW(bank.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(int(epochs)):
        logits = bank(batch)
        ce_terms = [F.cross_entropy(z, labels) for z in logits]
        ce = torch.stack(ce_terms).mean()
        kd_terms = [F.kl_div(F.log_softmax(z / 2.0, dim=1),
                             F.softmax(teacher_logits / 2.0, dim=1),
                             reduction='none').sum(dim=1).mean() for z in logits]
        loss = ce + 0.5 * 4.0 * torch.stack(kd_terms).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(f'{student} source-only smoke produced nonfinite loss')
    result = {
        'student': student, 'num_classes': int(num_classes),
        'heads': 3, 'deep_prediction_shape': list(bank(batch)[-1].shape),
        'head_metadata': bank.head_metadata,
        'initial_state_hash': initial_hash,
        'auxiliary_parameter_count': int(sum(p.numel() for p in bank.shallow_head.parameters())
                                         + sum(p.numel() for p in bank.middle_head.parameters())),
    }
    del bank, backbone, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result
