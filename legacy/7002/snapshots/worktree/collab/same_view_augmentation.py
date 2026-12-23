"""Deterministic, condition-independent EEG augmentation helpers."""
from __future__ import annotations

import hashlib
import json

import numpy as np


AUGMENTATION_VERSION = 'relative_channel_std_gaussian_v1'


def augmentation_seed(*, dataset: str, session: str, outer_fold: int,
                      seed: int, epoch: int, sample_uid,
                      occurrence: int, version: str = AUGMENTATION_VERSION) -> int:
    """Derive a stable 63-bit seed without Python's process-randomized hash()."""
    uid = np.asarray(sample_uid, dtype=np.int64)
    if uid.ndim != 1 or uid.size < 1:
        raise ValueError('sample_uid must be a nonempty one-dimensional integer UID')
    if epoch < 1 or occurrence < 0:
        raise ValueError('epoch must be positive and occurrence must be nonnegative')
    key = {
        'dataset': str(dataset), 'session': str(session),
        'outer_fold': int(outer_fold), 'seed': int(seed),
        'epoch': int(epoch), 'sample_uid': uid.tolist(),
        'occurrence': int(occurrence), 'version': str(version),
    }
    payload = json.dumps(key, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') & ((1 << 63) - 1)


def relative_std_gaussian_noise(x, *, alpha: float = 0.05, seed: int = 0,
                                valid_channel_mask=None):
    """Add alpha times each trial/channel's population temporal std as Gaussian noise.

    Accepts one trial ``(C,T)`` or a batch ``(B,C,T)``. Padding channels can be
    excluded with a boolean mask; exactly zero-variance channels receive no noise.
    The returned arrays are new and the source array is never mutated.
    """
    source = np.asarray(x)
    if source.ndim not in (2, 3) or source.shape[-1] < 1:
        raise ValueError('EEG input must have shape (C,T) or (B,C,T)')
    if not np.isfinite(source).all():
        raise ValueError('EEG input contains NaN or Inf')
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')

    work = np.asarray(source, dtype=np.float32)
    single = work.ndim == 2
    batch = work[None, ...] if single else work
    scale = np.std(batch, axis=-1, ddof=0, keepdims=True) * float(alpha)
    channel_mask = np.ones(batch.shape[1], dtype=bool)
    if valid_channel_mask is not None:
        channel_mask = np.asarray(valid_channel_mask, dtype=bool)
        if channel_mask.shape != (batch.shape[1],):
            raise ValueError('valid_channel_mask must have one value per channel')
        scale = scale * channel_mask[None, :, None]
    rng = np.random.default_rng(int(seed))
    noise = rng.standard_normal(batch.shape, dtype=np.float32) * scale.astype(np.float32)
    augmented = batch + noise
    if single:
        return augmented[0], noise[0]
    return augmented, noise


def augment_batch_by_uid(x, uids, occurrences, *, dataset='BNCI2014004',
                         session='session_3', outer_fold: int, seed: int = 666,
                         epoch: int, alpha: float = 0.05,
                         version: str = AUGMENTATION_VERSION,
                         valid_channel_mask=None):
    """Augment each trial from its stable protocol/epoch/UID/occurrence key."""
    source = np.asarray(x)
    uid_rows = np.asarray(uids, dtype=np.int64)
    occurrence_rows = np.asarray(occurrences, dtype=np.int64)
    if source.ndim != 3 or len(source) != len(uid_rows) or len(source) != len(occurrence_rows):
        raise ValueError('batch, UIDs, and occurrence counters must have matching lengths')
    augmented = np.empty(source.shape, dtype=np.float32)
    noises = np.empty(source.shape, dtype=np.float32)
    for index, (uid, occurrence) in enumerate(zip(uid_rows, occurrence_rows)):
        trial_seed = augmentation_seed(
            dataset=dataset, session=session, outer_fold=outer_fold,
            seed=seed, epoch=epoch, sample_uid=uid,
            occurrence=int(occurrence), version=version)
        augmented[index], noises[index] = relative_std_gaussian_noise(
            source[index], alpha=alpha, seed=trial_seed,
            valid_channel_mask=valid_channel_mask)
    return augmented, noises


def array_uid_sha256(uids, arrays) -> str:
    """Hash an ordered UID batch and its exact numeric view for cross-run audits."""
    digest = hashlib.sha256()
    uid_array = np.ascontiguousarray(np.asarray(uids, dtype=np.int64))
    digest.update(str(uid_array.shape).encode())
    digest.update(uid_array.tobytes())
    for value in arrays:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()
