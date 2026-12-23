"""Exact broadband MIRepNet 8–30 Hz few-shot input preparation."""
from __future__ import annotations

import numpy as np

from data.preproc import bandpass
from experiments.distill.run_fewshot_structure_kd import _prepare_mirepnet_input


def prepare_teacher(dataset, split, adapter):
    """Preserve the historical filter, dtype, and adapter preparation order."""
    cal = bandpass(np.asarray(split['x_cal_raw'], dtype=np.float64), 250, 8, 30).astype(np.float32)
    test = bandpass(np.asarray(split['x_test_raw'], dtype=np.float64), 250, 8, 30).astype(np.float32)
    return _prepare_mirepnet_input(dataset, cal, test, adapter)
