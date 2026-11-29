"""Multi-node continuous wavelet imaging used by CWT-TSI.

The two functions ``make_signal`` and ``scalogram_to_image`` are the ones used to
build the image inputs in the paper; ``window_to_image`` chains them with the
Morlet transform (PyWavelets ``morl``, scales 1-128).
"""
import numpy as np
import pywt
import torch
import torch.nn.functional as F

SCALES = np.arange(1, 129, dtype=np.float32)


def make_signal(sample: np.ndarray, signal_mode: str = "flatten") -> np.ndarray:
    """Convert one (num_nodes, history_step) window into a standardized 1D signal.

    ``flatten`` concatenates the node histories in the fixed node order (Eq. 2) and
    standardizes the whole vector with one mean and standard deviation (Eq. 3).
    """
    if signal_mode == "mean":
        signal = sample.mean(axis=0)
    else:
        signal = sample.reshape(-1)
    signal = signal.astype(np.float32)
    return (signal - signal.mean()) / (signal.std() + 1e-8)


def scalogram_to_image(coeffs: np.ndarray, img_size: int) -> torch.Tensor:
    """Log magnitude, bilinear resizing and min-max normalization (Eqs. 5-6)."""
    tf = np.log1p(np.abs(coeffs).astype(np.float32))
    tf_tensor = torch.from_numpy(tf).unsqueeze(0).unsqueeze(0)
    tf_tensor = F.interpolate(tf_tensor, size=(img_size, img_size), mode="bilinear", align_corners=False)
    tf_tensor = tf_tensor.squeeze(0)
    min_val = tf_tensor.amin()
    max_val = tf_tensor.amax()
    return (tf_tensor - min_val) / (max_val - min_val + 1e-8)


def window_to_image(window: np.ndarray, img_size: int = 128, wavelet: str = "morl") -> torch.Tensor:
    """Map one (num_nodes, history_step) window to a (1, img_size, img_size) image."""
    signal = make_signal(window, "flatten")
    coeffs, _ = pywt.cwt(signal, SCALES, wavelet)  # (128, num_nodes * history_step)
    return scalogram_to_image(coeffs, img_size)
