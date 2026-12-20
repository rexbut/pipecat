"""ReDimNet input features in numpy (speaker check): same as its torchaudio MelBanks front end.

Normalise the signal, pre-emphasis 0.97, 512-point STFT (400-sample periodic
Hamming window, hop 160, centred with reflect padding), power spectrum,
72 HTK mel bands (model M) 20-7600 Hz, log(x + 1e-6), mean removed over time.
"""
import numpy as np

SR, NFFT, WIN, HOP, NMEL, FMIN, FMAX = 16000, 512, 400, 160, 72, 20.0, 7600.0


def _hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel2hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def _fb():
    freqs = np.linspace(0, SR // 2, NFFT // 2 + 1)
    pts = _mel2hz(np.linspace(_hz2mel(FMIN), _hz2mel(FMAX), NMEL + 2))
    diff = np.diff(pts)
    slopes = pts[None, :] - freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    return np.maximum(0, np.minimum(down, up)).astype(np.float64)  # (257, 80)


_FB = _fb()
_w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(WIN) / WIN)  # periodic Hamming
_WINDOW = np.zeros(NFFT)
_WINDOW[(NFFT - WIN) // 2:(NFFT - WIN) // 2 + WIN] = _w


def features(samples: np.ndarray) -> np.ndarray:
    """samples: float in [-1, 1] at 16 kHz -> (72, frames) float32."""
    x = samples.astype(np.float64)
    x = (x - x.mean()) / (x.std() + 1e-6)
    x = np.concatenate([[x[1]], x])            # reflect pad by one on the left
    x = x[1:] - 0.97 * x[:-1]
    x = np.pad(x, (NFFT // 2, NFFT // 2), mode="reflect")
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * _WINDOW, n=NFFT)) ** 2
    mel = np.log(spec @ _FB + 1e-6).T          # (72, frames)
    return (mel - mel.mean(axis=1, keepdims=True)).astype(np.float32)
