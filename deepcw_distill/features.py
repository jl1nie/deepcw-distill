"""GPU spectrogram that reproduces deepcw-engine/examples/python/decode_morse.py.

sample_rate 3200, fft/win 256 (periodic Hann), hop 48, reflect padding,
bins 400-1200 Hz (65 bins), per-clip "noise_q90_log1p" normalisation.
"""
from __future__ import annotations

import math

import torch

SAMPLE_RATE = 3200
FFT = 256
HOP = 48
BIN_START = math.ceil(400.0 / (SAMPLE_RATE / FFT))      # 32
BIN_STOP = math.floor(1200.0 / (SAMPLE_RATE / FFT)) + 1  # 97
QUANTILE = 0.9
RAYLEIGH = math.sqrt(-2.0 * math.log(1.0 - QUANTILE))
# Lower bound of the noise estimate relative to the clip peak (reference: 1e-3).
REF_PEAK_FLOOR = 1e-3
PEAK_FLOOR = REF_PEAK_FLOOR


def spectrogram(audio: torch.Tensor, peak_floor: float = PEAK_FLOOR) -> torch.Tensor:
    """audio [B, N] float32 -> [B, 1, T, 65] normalised spectrogram."""
    window = torch.hann_window(FFT, periodic=True, device=audio.device, dtype=torch.float32)
    spec = torch.stft(
        audio.float(), n_fft=FFT, hop_length=HOP, win_length=FFT, window=window,
        center=True, pad_mode="reflect", return_complex=True,
    )  # [B, F, T]
    mag = spec[:, BIN_START:BIN_STOP, :].abs().transpose(1, 2)  # [B, T, 65]
    flat = mag.reshape(mag.shape[0], -1)
    k = math.floor(QUANTILE * (flat.shape[1] - 1)) + 1
    q = flat.kthvalue(k, dim=1).values / RAYLEIGH
    peak = flat.max(dim=1).values
    noise = torch.maximum(torch.maximum(q, peak * peak_floor), torch.full_like(q, 1e-5))
    return torch.log1p(mag / noise[:, None, None]).unsqueeze(1)


def output_frames(num_samples: int) -> int:
    t = 1 + num_samples // HOP
    return (t - 1) // 2 + 1
