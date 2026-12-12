"""WCC-Final-only exact retained CBraMod filter numerics.

The native 0.3--75 Hz transfer-function filter is ill conditioned at DC.
Its filtfilt initial-state linear solve differs between the retained NumPy
1.24.4/SciPy 1.11.4 environment and labram's NumPy 1.24.3/SciPy 1.15.3.
Freeze the label-independent coefficients AND initial state from the retained
implementation; execute the identical odd-padding/two lfilter passes in labram.
No historical adapter, global SciPy function, dataset or model is modified.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import lfilter
from experiments.bidir import fixed_fewshot as f

VERSION = 'retained_cbramod_filtfilt_initial_state_v1'
REFERENCE_PACKAGES = dict(numpy='1.24.4', scipy='1.11.4', mne='1.6.1')
COEFFICIENTS = {'bandpass': [[0.34215228173578044, 0.0, -1.3686091269431218, 0.0, 2.0529136904146825, 0.0, -1.3686091269431218, 0.0, 0.34215228173578044], [1.0, -2.0092935719624543, -0.15610863144266657, 1.5573506330401719, 0.7739946563484987, -1.081077973311382, -0.4357328000788071, 0.2336867427365695, 0.1171809882043158]], 'notch': [[0.9695312529087462, 0.5992032674528754, 0.9695312529087462], [1.0, 0.5992032674528754, 0.9390625058174924]]}
INITIAL_STATE = {'bandpass': [-0.34215227842368223, -0.3421522850786597, 1.0264568413474149, 1.026456846505513, -1.0264568413456232, -1.0264568449262597, 0.34215228057367186, 0.34215228134766545], 'notch': [0.030468747091253794, 0.0304687470912538]}


def retained_filtfilt(x, key):
    """Native default padlen=3*max(len(a),len(b)), odd extension, last axis."""
    b, a = COEFFICIENTS[key]
    zi = np.asarray(INITIAL_STATE[key], dtype=np.float64)
    edge = 3 * max(len(b), len(a))
    if x.shape[-1] <= edge:
        raise ValueError('Native filtfilt padding requires a longer input')
    extended = np.concatenate((2 * x[..., :1] - x[..., edge:0:-1], x,
                               2 * x[..., -1:] - x[..., -2:-edge-2:-1]), axis=-1)
    y, _ = lfilter(b, a, extended, axis=-1, zi=zi * extended[..., :1])
    reverse = y[..., ::-1]
    y, _ = lfilter(b, a, reverse, axis=-1, zi=zi * reverse[..., :1])
    return y[..., ::-1][..., edge:-edge]


def prepare_input(name, dataset, split, adapter):
    if name != 'cbramod':
        return f.prepare_input(name, dataset, split, adapter)
    cfg = adapter.cfg
    filtered = cfg.get('l_freq') is not None or cfg.get('h_freq') is not None
    if filtered and (float(cfg['l_freq']), float(cfg['h_freq']), float(cfg['notch_freq']), int(cfg['target_fs'])) != (.3, 75., 60., 200):
        raise ValueError('Outside retained CBraMod filter recipe')
    def transform(raw):
        if not filtered:
            return adapter.preprocess(raw)
        x = np.asarray(raw, dtype=np.float32)[..., :1000]
        x = adapter._resample_to_target(x, 200)
        x = retained_filtfilt(retained_filtfilt(x, 'bandpass'), 'notch').astype(np.float32)
        if adapter._as_bool(cfg.get('apply_EA', False)):
            raise ValueError('Frozen CBraMod CE does not use EA')
        x = adapter._normalize(x)
        x = (x / float(cfg['scale'])).astype(np.float32)
        return torch.as_tensor(x.reshape(len(x), x.shape[1], 4, 200))
    cal, test = transform(split['x_cal_raw']), transform(split['x_test_raw'])
    details = dict(policy='configured_native_adapter', config=cfg, numeric_implementation=VERSION,
                   filter_reference_packages=REFERENCE_PACKAGES,
                   cal_input_sha256=f.array_sha(cal.numpy()), test_input_sha256=f.array_sha(test.numpy()))
    return cal, test, details


def numeric_backend():
    import scipy
    import mne
    return dict(cbramod_preprocessing=VERSION, reference_packages=REFERENCE_PACKAGES,
                retained_filter_state_sha256=f.digest(dict(coefficients=COEFFICIENTS, initial_state=INITIAL_STATE)),
                runtime_packages=dict(numpy=np.__version__, scipy=scipy.__version__, mne=mne.__version__))
