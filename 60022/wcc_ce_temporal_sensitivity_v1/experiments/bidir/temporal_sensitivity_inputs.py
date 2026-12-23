"""Physical one-second smooth amplitude attenuation for BNCI2014001."""
import numpy as np
import torch

VARIANT_NAMES = ("clean", "atten20_1", "atten20_2", "atten20_3", "atten20_4",
                 "atten10_1", "atten10_2", "atten10_3", "atten10_4")
FS = 250
SAMPLES = 1000
RAMP = 13


def envelope(window):
    """Window index 0..3. Raised cosine endpoints are zero, no wrap."""
    if window not in range(4):
        raise ValueError("Expected physical window index 0..3")
    ramp = (1.0 - np.cos(np.linspace(0., np.pi, RAMP))) * 0.5
    m = np.zeros(SAMPLES, dtype=np.float64)
    local = np.ones(FS, dtype=np.float64)
    local[:RAMP] = ramp
    local[-RAMP:] = ramp[::-1]
    m[window * FS:(window + 1) * FS] = local
    return m


def variants(x):
    """Return raw clean and eight attenuated tensors in VARIANT_NAMES order.

    Input last axis is physical time at 250 Hz. Every other axis is preserved.
    No fitted preprocessing is performed here. The clean value is never modified.
    """
    if not isinstance(x, (np.ndarray, torch.Tensor)) or x.shape[-1] != SAMPLES:
        raise ValueError("Expected numpy or torch raw EEG with 1000 samples")
    if isinstance(x, torch.Tensor):
        if not x.is_floating_point():
            raise TypeError("Expected floating point EEG")
    elif not np.issubdtype(x.dtype, np.floating):
        raise TypeError("Expected floating point EEG")
    result = [x]
    for amplitude in (0.2, 0.1):
        for window in range(4):
            scale = 1.0 - amplitude * envelope(window)
            if isinstance(x, torch.Tensor):
                scale = torch.as_tensor(scale, dtype=x.dtype, device=x.device)
            else:
                scale = scale.astype(x.dtype, copy=False)
            result.append(x * scale)
    return result


def self_check():
    """Synthetic shape, window, amplitude, type and non-mutation checks."""
    x = np.arange(1, 2001, dtype=np.float32).reshape(2, 1, 1000)
    original = x.copy()
    for source in (x, torch.from_numpy(x.copy())):
        outputs = variants(source)
        if len(outputs) != len(VARIANT_NAMES):
            raise AssertionError("Variant count")
        for i, amplitude in enumerate((0.2, 0.1)):
            for w in range(4):
                v = outputs[1 + 4*i + w]
                expected = 1 - amplitude * envelope(w)
                actual = v / source
                if isinstance(actual, torch.Tensor):
                    actual = actual.cpu().numpy()
                np.testing.assert_allclose(actual, np.broadcast_to(expected, x.shape),
                                           atol=2e-7, rtol=2e-7)
                assert np.all(expected[:w*FS] == 1)
                assert np.all(expected[(w+1)*FS:] == 1)
                assert np.isclose(expected.min(), 1-amplitude)
        if isinstance(source, torch.Tensor):
            source = source.numpy()
        np.testing.assert_array_equal(source, original)
    print("Temporal input intervention synthetic checks passed")


if __name__ == "__main__":
    self_check()
