"""Native EEG sites -> MNE head -> fsaverage MNI305, in metres.

Do not apply the head transform directly to a standard montage's MRI-frame
coordinates. ``Info.set_montage`` performs the fiducial-based head conversion.
"""
from __future__ import annotations

import numpy as np
import mne
from neuralset.extractors.channels import fsaverage_head_to_mni

from data import channels

DATASET_CHANNELS = {
    'BNCI2014001': channels.BNCI2014001_chn_names,
    'BNCI2014001-4': channels.BNCI2014001_chn_names,
    'BNCI2014004': channels.BNCI2014004_chn_names,
    'BNCI2015001': channels.BNCI2015001_chn_names,
    'AlexMI': channels.AlexMI_chn_names,
}


def canonical_names(names, montage='standard_1005'):
    template = mne.channels.make_standard_montage(montage)
    mapping = {name.upper(): name for name in template.ch_names}
    unknown = [name for name in names if str(name).upper() not in mapping]
    if unknown:
        raise ValueError(f'unknown EEG channels in {montage}: {unknown}')
    result = [mapping[str(name).upper()] for name in names]
    if len(set(result)) != len(result):
        raise ValueError('duplicate EEG channel sites')
    return result


def channel_positions(dataset=None, *, names=None, montage='standard_1005'):
    """Exact neuralset head-to-MNI transform; no estimated/unknown positions."""
    if names is None:
        names = DATASET_CHANNELS[dataset]
    ordered = canonical_names(names, montage)
    info = mne.create_info(ordered, 200., ch_types='eeg')
    info.set_montage(mne.channels.make_standard_montage(montage), on_missing='raise')
    head = np.array([ch['loc'][:3] for ch in info['chs']])
    positions = mne.transforms.apply_trans(fsaverage_head_to_mni(), head)
    if (positions.shape != (len(ordered), 3) or not np.isfinite(positions).all()
            or np.any(np.linalg.norm(positions, axis=1) == 0)):
        raise ValueError('missing/invalid native channel coordinates')
    return positions.astype(np.float32)


def verify_montages():
    return {dataset: {'native': list(names), 'canonical': canonical_names(names),
                      'positions_mni305_m': channel_positions(dataset).tolist(),
                      'missing': []}
            for dataset, names in DATASET_CHANNELS.items()}
