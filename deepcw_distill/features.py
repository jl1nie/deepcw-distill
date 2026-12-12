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



def spectrogram_train(audio: torch.Tensor, peak_floor: float = PEAK_FLOOR, p_causal: float = 0.3,
                      p_jitter: float = 0.5, jitter: float = 1.0, window_s: float = 6.0,
                      block: int = 32) -> torch.Tensor:
    """Student-side features with the noise reference perturbed, so that the model does not
    depend on one exact normalisation (at high SNR the clip-wide q90 lands in the keying
    skirts and moves with duty cycle and clip length; streaming uses a rolling estimate).

    Per clip: with p_causal the reference is the streaming decoder's (q90 over the past
    `window_s` seconds, refreshed every `block` frames = one 2*chunk step of
    scripts/stream_decode.py), else the reference clip-wide one; then with p_jitter it is
    scaled by exp(U(-jitter, jitter))."""
    window = torch.hann_window(FFT, periodic=True, device=audio.device, dtype=torch.float32)
    spec = torch.stft(audio.float(), n_fft=FFT, hop_length=HOP, win_length=FFT, window=window,
                      center=True, pad_mode="reflect", return_complex=True)
    mag = spec[:, BIN_START:BIN_STOP, :].abs().transpose(1, 2)  # [B, T, 65]
    B, T, F = mag.shape

    def ref(m: torch.Tensor) -> torch.Tensor:          # m [B, t, F] -> [B]
        flat = m.reshape(B, -1)
        k = math.floor(QUANTILE * (flat.shape[1] - 1)) + 1
        q = flat.kthvalue(k, dim=1).values / RAYLEIGH
        return torch.maximum(torch.maximum(q, flat.max(dim=1).values * peak_floor), torch.full_like(q, 1e-5))

    noise = ref(mag)[:, None].expand(B, T).clone()
    causal = torch.rand(B, device=audio.device) < p_causal
    if causal.any():
        hist = int(window_s * SAMPLE_RATE / HOP)
        nc = torch.empty(B, T, device=audio.device)
        for e in range(block, T + block, block):
            e2 = min(e, T)
            nc[:, e - block:e2] = ref(mag[:, max(0, e2 - hist):e2])[:, None]
        noise = torch.where(causal[:, None], nc, noise)
    jit = torch.rand(B, device=audio.device) < p_jitter
    scale = torch.exp((torch.rand(B, device=audio.device) * 2 - 1) * jitter)
    noise = noise * torch.where(jit, scale, torch.ones_like(scale))[:, None]
    return torch.log1p(mag / noise[:, :, None]).unsqueeze(1)


def output_frames(num_samples: int) -> int:
    t = 1 + num_samples // HOP
    return (t - 1) // 2 + 1
