"""HF channel and receiver models for synthetic CW: Watterson fading and a fast AGC.

Watterson (ITU-R F.1487 / the "CCIR" classes): two equal-power paths, the second
delayed by `delay_ms`, each multiplied by its own complex Gaussian gain whose
Doppler spectrum is Gaussian with spread `fdop_hz`. Written from the model's
definition; the class values follow mfsk-core's corpora (scripts/gen_usecase_wavs.py):
good 0.1 Hz / 0.5 ms, moderate 0.5 / 1.0, poor 1.0 / 2.0, each drawn x U(0.7, 1.4).

For CW the delay (<= 3 ms) is short against a dit (>= 30 ms), so the visible
effect is Rayleigh-like flat fading at the Doppler rate plus a slight spectral
broadening.
"""
from __future__ import annotations

import numpy as np

from .synth import FS

CCIR = {"awgn": (0.0, 0.0), "good": (0.1, 0.5), "moderate": (0.5, 1.0), "poor": (1.0, 2.0),
        "flutter": (10.0, 0.5)}     # auroral flutter (CCIR), as rigsim.FADING


def draw_channel(r: np.random.Generator, cls: str) -> tuple[float, float]:
    f, d = CCIR[cls]
    if cls == "awgn":
        return 0.0, 0.0
    return f * float(r.uniform(0.7, 1.4)), d * float(r.uniform(0.7, 1.4))


def analytic(x: np.ndarray) -> np.ndarray:
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)


def _gain_process(r: np.random.Generator, n: int, fdop: float) -> np.ndarray:
    """Complex Gaussian gain with a Gaussian Doppler spectrum (std ~ fdop), unit mean power.

    Generated at FS/DEC (50 Hz: the spectrum is negligible beyond ~5 Hz for fdop <= 1.4 Hz;
    200 Hz above 2 Hz, for flutter) and linearly interpolated, which is ~60x cheaper than
    filtering at the audio rate."""
    dec = 16 if fdop > 2 else 64
    m = n // dec + 4
    w = r.standard_normal(m) + 1j * r.standard_normal(m)
    f = np.fft.fftfreq(m, dec / FS)
    g = np.fft.ifft(np.fft.fft(w) * np.exp(-((f / fdop) ** 2)))
    pos = np.arange(n) / dec
    g = np.interp(pos, np.arange(m), g.real) + 1j * np.interp(pos, np.arange(m), g.imag)
    return g / np.sqrt(np.mean(np.abs(g) ** 2) + 1e-30)


def watterson(x: np.ndarray, r: np.random.Generator, fdop: float, delay_ms: float) -> np.ndarray:
    """Pass a real narrowband signal through the two-path Watterson channel.

    Mean power is preserved (each path's gain has unit mean power over the clip), so
    an SNR set on the unfaded signal is the clip's average SNR, as WSJT-X's sims do.
    """
    if fdop <= 0 and delay_ms <= 0:
        return x
    z = analytic(x.astype(np.float64))
    k = int(round(delay_ms * 1e-3 * FS))
    z2 = np.concatenate([np.zeros(k, complex), z[: len(z) - k]]) if k > 0 else z
    if fdop > 0:
        g1, g2 = _gain_process(r, len(z), fdop), _gain_process(r, len(z), fdop)
        y = (g1 * z + g2 * z2) / np.sqrt(2.0)
    else:
        y = (z + z2) / np.sqrt(2.0)
    return np.real(y).astype(np.float32)


def fast_agc(x: np.ndarray, r: np.random.Generator, knee: float,
             attack_ms: float | None = None, decay_ms: float | None = None) -> np.ndarray:
    """Receiver AGC (CW 'FAST'): instant-ish attack, exponential decay, applied to the
    whole passband (so a strong station pumps the noise and the weak stations with it).

    `knee` is the envelope level above which gain is reduced (set relative to the noise
    rms by the caller); below it the receiver runs at full gain.
    """
    attack_ms = float(r.uniform(1.0, 4.0)) if attack_ms is None else attack_ms
    decay_ms = float(r.uniform(50.0, 300.0)) if decay_ms is None else decay_ms
    blk = 4  # 1.25 ms blocks
    m = len(x) // blk
    if m == 0:
        return x
    peak = np.abs(x[: m * blk]).reshape(m, blk).max(1)
    # Peak-hold with exponential decay, e[i] = max(p[i], e[i-1]*a), vectorised in the log
    # domain: log e[i] = i*log a + cummax_j<=i (log p[j] - j*log a).
    la = -blk / (decay_ms * 1e-3 * FS)
    idx = np.arange(m, dtype=np.float64)
    env = np.exp(idx * la + np.maximum.accumulate(np.log(np.maximum(peak, 1e-12)) - idx * la))
    g = np.minimum(1.0, knee / env)
    # finite attack: causal one-sided exponential smoothing of the gain (decay >> attack,
    # so this barely touches the release)
    ka = max(1, int(round(3 * attack_ms * 1e-3 * FS / blk)))
    w = np.exp(-np.arange(ka) * blk / (attack_ms * 1e-3 * FS))
    g = np.convolve(g, w / w.sum())[:m]
    g[:ka] = g[ka] if m > ka else g[:ka]
    # per-sample gain, linearly interpolated between block centres
    gs = np.interp(np.arange(len(x)), np.arange(m) * blk + blk / 2, g)
    return (x * gs).astype(np.float32)


def _fast_len(n: int) -> int:
    """The smallest 2^a 3^b 5^c >= n (a quick FFT length)."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


def _convolve_same(z: np.ndarray, h: np.ndarray) -> np.ndarray:
    """np.convolve(z, h, mode="same") through the FFT (the same up to rounding; a 320-tap
    filter in the time domain took ~45 % of the training data's CPU time)."""
    n, k = len(z), len(h)
    m = _fast_len(n + k - 1)
    y = np.fft.ifft(np.fft.fft(z, m) * np.fft.fft(h, m))
    s = (k - 1) // 2
    return y[s:s + n]


def bandpass(x: np.ndarray, f0: float, bw: float) -> np.ndarray:
    """Linear-phase FIR band-pass of full width `bw` Hz around f0: the per-channel filter a
    multi-channel front end pulls onto each station (~4/bw s impulse response, so it rings
    like a rig's narrow CW filter)."""
    taps = int(4 * FS / bw) | 1
    k = np.arange(taps) - taps // 2
    h = np.sinc(bw / FS * k) * np.hamming(taps)
    h /= h.sum()
    ph = np.exp(-2j * np.pi * f0 * np.arange(len(x)) / FS)
    z = _convolve_same(analytic(x.astype(np.float64)) * ph, h)
    return np.real(z * np.conj(ph)).astype(np.float32)


CHANNEL_PITCH = 800.0    # DeepCW's channel centre (model_narrow.onnx looks at 787.5-812.5 Hz)


def shift(x: np.ndarray, df: float) -> np.ndarray:
    """Move the whole spectrum by df Hz (single-sideband frequency shift)."""
    ph = np.exp(2j * np.pi * df * np.arange(len(x)) / FS)
    return np.real(analytic(x.astype(np.float64)) * ph).astype(np.float32)


def channel_view(x: np.ndarray, f_station: float, bw: float, err: float = 0.0,
                 centre: float = CHANNEL_PITCH) -> np.ndarray:
    """What one skimmer channel feeds its decoder: the front end believes the station is at
    f_station + err, pulls that to `centre` and band-passes `bw` Hz around it."""
    return bandpass(shift(x, centre - (f_station + err)), centre, bw)
