"""Leak-free epoched adaptation of neuralset's continuous EEG preprocessing.

FIR filters use MNE's defaults on reflected *individual* epochs. Calibration
time samples alone fit sklearn's per-channel RobustScaler (median / IQR).
Validation/test always reuse it; no fitting to a held-out recording or batch.
"""
from __future__ import annotations

import mne
import numpy as np
from sklearn.preprocessing import RobustScaler


class EegPreprocessor:
    def __init__(self, *, sample_rate=250, source_band=(.1, 75.), duration=4.,
                 reference: str | None = None, bandpass_hz: tuple[float, float] = (.1, 75.)):
        self.sample_rate = float(sample_rate)
        self.source_band = tuple(source_band)
        self.duration = float(duration)
        if reference not in (None, 'car'):
            raise ValueError("reference must be None or 'car'")
        self.reference = reference
        self.bandpass_hz = tuple(float(v) for v in bandpass_hz)
        if (len(self.bandpass_hz) != 2 or not np.isfinite(self.bandpass_hz).all()
                or not 0 < self.bandpass_hz[0] < self.bandpass_hz[1] < self.sample_rate / 2):
            raise ValueError('bandpass must satisfy 0 < LOW < HIGH < input Nyquist')
        self.scaler = None

    def filter_resample(self, epochs):
        # Bound reflected-FIR scratch memory even for all-session paper splits.
        if len(epochs) > 16:
            return np.concatenate([self.filter_resample(epochs[i:i + 16])
                                   for i in range(0, len(epochs), 16)])
        x = np.asarray(epochs, dtype=np.float64)
        if x.ndim != 3 or not len(x) or not np.isfinite(x).all():
            raise ValueError('expected nonempty finite [N,C,T] EEG epochs')
        n = round(self.sample_rate * self.duration)
        if x.shape[-1] < n or x.shape[-1] > n + 1:
            raise ValueError(f'expected {n} samples (optional inclusive endpoint), got {x.shape[-1]}')
        x = x[..., :n] * 1e-6  # exported microvolts -> official volts
        # Pure per-trial spatial reference, before any new temporal filtering,
        # resampling or scaling. Existing continuous source filtering remains.
        if self.reference == 'car':
            x = x - x.mean(axis=-2, keepdims=True)
        # neuralset expands both mains frequencies to all harmonics below Nyquist.
        frequencies = sorted({float(f) for base in (50., 60.)
                              for f in np.arange(base, min(self.sample_rate / 2, 301), base)
                              if f * 1.0025 + .5 < self.sample_rate / 2})
        # Explicit reflection avoids warnings/errors from FIRs longer than a trial.
        # No neighbouring trial is ever used as padding.
        pad = max(round(40 * self.sample_rate), n)
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='reflect')
        x = mne.filter.notch_filter(x, self.sample_rate, frequencies, n_jobs=1,
                                    phase='zero', filter_length='auto', verbose=False)
        if self.source_band != self.bandpass_hz:
            x = mne.filter.filter_data(x, self.sample_rate, *self.bandpass_hz, n_jobs=1,
                                       method='fir', phase='zero', verbose=False)
        x = x[..., pad:pad + n]
        # MNE Raw.resample's default FFT resampling, independently per trial.
        x = mne.filter.resample(x, up=200, down=self.sample_rate,
                                npad='auto', n_jobs=1, verbose=False)
        expected = round(200 * self.duration)
        if x.shape[-1] != expected or expected % 100:
            raise ValueError(f'invalid 0.5 s patch grid: {x.shape}')
        return x

    @staticmethod
    def _time_channels(x):
        return x.transpose(0, 2, 1).reshape(-1, x.shape[1])

    def fit_transform(self, epochs):
        x = self.filter_resample(epochs)
        self.scaler = RobustScaler().fit(self._time_channels(x))
        return self._scale(x)

    def _scale(self, x):
        if self.scaler is None:
            raise RuntimeError('fit RobustScaler on calibration EEG before inference')
        scaled = self.scaler.transform(self._time_channels(x))
        scaled = scaled.reshape(len(x), x.shape[-1], x.shape[1]).transpose(0, 2, 1)
        # neuralset caches scaled float32 recordings as float16, then reads as
        # float32. Emulate that rounding without writing a physical input cache.
        # Clipping first avoids overflow; +/-20 are exactly representable, so
        # this is equivalent to cache rounding followed by the official clamp.
        return np.clip(scaled, -20., 20.).astype(np.float32).astype(np.float16).astype(np.float32)

    def transform(self, epochs):
        return self._scale(self.filter_resample(epochs))

    def provenance(self):
        return {'sample_rate_input': self.sample_rate, 'sample_rate_output': 200,
                'duration_seconds': self.duration, 'source_band_hz': list(self.source_band),
                'bandpass_hz': list(self.bandpass_hz), 'notch_hz': [50., 60.],
                'notch_harmonics': True, 'filter': 'MNE zero-phase FIR; per-epoch 40s reflection',
                'bandpass_reapplied': self.source_band != self.bandpass_hz,
                'reference': self.reference,
                'operation_order': ['microvolt_to_volt', 'per_trial_spatial_reference',
                                    'reflected_notch', 'reflected_bandpass_if_needed',
                                    'resample_200hz', 'calibration_fitted_robust_scaler',
                                    'float16_rounding_and_clamp'],
                'scaler': 'sklearn RobustScaler median/IQR pooled calibration time per channel',
                'scaler_center': None if self.scaler is None else self.scaler.center_.tolist(),
                'scaler_scale': None if self.scaler is None else self.scaler.scale_.tolist(),
                'clamp': [-20., 20.], 'input_unit': 'microvolt',
                'store_dtype_emulation': 'float32 -> float16 -> float32; no input cache written',
                'continuous_preprocessing_equivalent': False}
