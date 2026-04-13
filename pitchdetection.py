import math
import statistics
from collections import deque
from typing import Optional, Tuple

import numpy as np


def parabolic_interpolation(y: np.ndarray, x: int) -> float:
    if x <= 0 or x >= len(y) - 1:
        return float(x)
    y0, y1, y2 = float(y[x - 1]), float(y[x]), float(y[x + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(x)
    return float(x) + 0.5 * (y0 - y2) / denom


def autocorr_pitch(
    x: np.ndarray,
    sample_rate: int,
    fmin: float = 80.0,
    fmax: float = 2000.0,
) -> Tuple[Optional[float], float]:
    """Return (freq_hz, clarity) using FFT autocorrelation + YIN CMNDF.

    Applies the Cumulative Mean Normalized Difference Function from the YIN
    algorithm (de Cheveigné & Kawahara 2002) to avoid octave/harmonic errors.
    clarity = 1 - CMNDF_min, range [0..1] (higher = more confident).
    """
    x = np.asarray(x, dtype=np.float32)
    x = x - float(np.mean(x))

    # Window to reduce spectral leakage
    w = np.hanning(len(x)).astype(np.float32)
    xw = x * w

    n = int(2 ** math.ceil(math.log2(len(xw) * 2)))
    X = np.fft.rfft(xw, n=n)
    S = X * np.conj(X)
    ac = np.fft.irfft(S).real
    ac = ac[: len(xw)]

    if ac[0] <= 1e-9:
        return None, 0.0

    ac /= ac[0]

    lag_min = int(sample_rate / fmax)
    lag_max = int(sample_rate / fmin)
    lag_max = min(lag_max, len(ac) - 1)

    if lag_max <= lag_min + 2:
        return None, 0.0

    # YIN: difference function d(tau) = 2*(1 - r(tau))  [r already normalised]
    d = 2.0 * (1.0 - ac[: lag_max + 1])
    d[0] = 0.0
    cumsum = np.cumsum(d)
    tau_arr = np.arange(lag_max + 1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        cmnd = np.where(cumsum > 0, d * tau_arr / cumsum, 1.0)
    cmnd[0] = 1.0

    # Absolute threshold: first local minimum below _THRESHOLD → fundamental
    _THRESHOLD = 0.20
    tau_est = -1
    for tau in range(lag_min, lag_max):
        if cmnd[tau] < _THRESHOLD:
            while tau + 1 < lag_max and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            tau_est = tau
            break

    if tau_est == -1:
        # No clear valley: fall back to global minimum in range
        seg = cmnd[lag_min: lag_max + 1]
        idx = int(np.argmin(seg))
        if seg[idx] > 0.70:
            return None, 0.0
        tau_est = lag_min + idx

    # Sub-sample precision via parabolic interpolation on the CMNDF valley
    tau_f = parabolic_interpolation(cmnd, tau_est)
    if tau_f <= 0:
        return None, 0.0

    freq = float(sample_rate / tau_f)
    clarity = float(1.0 - cmnd[tau_est])
    return freq, max(0.0, min(1.0, clarity))


class PitchStabilizer:
    """Stabilizes raw pitch using Median Filter and EMA to prevent note wobbling."""

    def __init__(self, median_window: int = 5, ema_alpha: float = 0.7) -> None:
        """
        :param median_window: ขนาดของ History (เฟรม) สำหรับตัด Outlier (แนะนำ 3-7)
        :param ema_alpha: ความหนืดของการเกลี่ยโน๊ต 0.0 ถึง 1.0 (ยิ่งเข้าใกล้ 1.0 ยิ่งหนืด/สมูท แต่จะตอบสนองช้าลง)
        """
        self._history = deque(maxlen=median_window)
        self._ema_freq: Optional[float] = None
        self._ema_alpha = ema_alpha

    def reset(self) -> None:
        """เคลียร์ค่าเมื่อตรวจพบ Onset ใหม่ หรือเมื่อเสียงเงียบไป"""
        self._history.clear()
        self._ema_freq = None

    def process(self, freq: Optional[float], clarity: float, clarity_threshold: float = 0.6) -> Optional[float]:
        # ถ้าจับความถี่ไม่ได้ หรือความชัดเจน (Clarity) ต่ำเกินไป (เสียงขาด/สั่นมาก)
        if freq is None or clarity < clarity_threshold:
            self.reset()
            return None

        # 1. Median Filter: ช่วยกรองจังหวะที่ YIN คำนวณพลาดแบบกระโดดข้าม Octave หรือแกว่งแรงๆ
        self._history.append(freq)
        median_freq = statistics.median(self._history)

        # 2. EMA Smoothing: ทำให้เส้นค่าความถี่สมูท ไม่สั่นรัวๆ
        if self._ema_freq is None:
            self._ema_freq = median_freq
        else:
            self._ema_freq = (self._ema_alpha * self._ema_freq) + ((1.0 - self._ema_alpha) * median_freq)

        return self._ema_freq


SCALES: dict = {
    "Chromatic":  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Major":      [0, 2, 4, 5, 7, 9, 11],
    "Minor":      [0, 2, 3, 5, 7, 8, 10],
    "Pentatonic Minor": [0, 3, 5, 7, 10],
    "Pentatonic Major": [0, 2, 4, 7, 9],
    "Dorian":     [0, 2, 3, 5, 7, 9, 10],
    "Mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "Penta Maj":  [0, 2, 4, 7, 9],
    "Penta Min":  [0, 3, 5, 7, 10],
    "Blues":      [0, 3, 5, 6, 7, 10],
}

KEY_NAMES: list = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def quantize_to_scale(note: int, key: int, scale: list) -> int:
    """Snap MIDI note to the nearest note in the given scale."""
    if len(scale) >= 12:
        return note
    octave = note // 12
    chroma = note % 12
    relative = (chroma - key) % 12
    best_dist, best_sc = 13, relative
    for sc in scale:
        d = min(abs(sc - relative), 12 - abs(sc - relative))
        if d < best_dist or (d == best_dist and sc > best_sc):
            best_dist, best_sc = d, sc
    result = octave * 12 + (best_sc + key) % 12
    if result < note - 6:
        result += 12
    elif result > note + 6:
        result -= 12
    return int(max(0, min(127, result)))


class VowelDetector:
    """LPC-based vowel classifier for AAA / EEE / OOO with EMA smoothing.

    Uses the first two formants (F1, F2) extracted from LPC residue roots
    and maps them to the nearest vowel center in the F1-F2 plane.
    """

    _CENTERS = {
        "AAA": (700.0, 1200.0),
        "EEE": (300.0, 2300.0),
        "OOO": (500.0,  800.0),
    }
    _F1_SPAN = 650.0
    _F2_SPAN = 1600.0

    def __init__(self, smooth: float = 0.2) -> None:
        self._smooth = smooth
        self._f1_ema: Optional[float] = None
        self._f2_ema: Optional[float] = None
        self._scores: dict = {"AAA": 0.0, "EEE": 0.0, "OOO": 0.0}

    def reset(self) -> None:
        self._f1_ema = None
        self._f2_ema = None
        self._scores = {"AAA": 0.0, "EEE": 0.0, "OOO": 0.0}

    @staticmethod
    def _lpc_formants(frame: np.ndarray, sample_rate: int, order: int = 12) -> list:
        n = min(1024, len(frame))
        x = frame[-n:].astype(np.float64)
        x[1:] -= 0.97 * x[:-1]                     # pre-emphasis
        x *= np.hamming(n)

        # Autocorrelation
        corr = np.correlate(x, x, "full")
        r = corr[n - 1 : n + order + 1].copy()
        if r[0] < 1e-12:
            return []

        # Levinson-Durbin recursion
        a = np.zeros(order)
        e = r[0]
        for i in range(order):
            k = -(r[i + 1] + np.dot(a[:i], r[i:0:-1])) / e
            if i > 0:
                old = a[:i].copy()
                a[:i] = old + k * old[::-1]
            a[i] = k
            e *= 1.0 - k * k
            if e <= 1e-9:
                break

        # Roots of LPC polynomial
        poly = np.concatenate([[1.0], a])
        roots = np.roots(poly)

        # Upper half-plane only
        roots = roots[np.imag(roots) >= 0]
        angles = np.angle(roots)
        freqs = angles * sample_rate / (2.0 * math.pi)
        bws = -np.log(np.maximum(np.abs(roots), 1e-9)) * sample_rate / math.pi

        valid = (freqs > 80.0) & (freqs < 4500.0) & (bws > 0.0) & (bws < 800.0)
        result = sorted(freqs[valid].tolist())
        return result

    def process(self, ring: np.ndarray, sample_rate: int) -> dict:
        formants = self._lpc_formants(ring, sample_rate)

        if len(formants) >= 2:
            f1, f2 = float(formants[0]), float(formants[1])
            a = self._smooth
            if self._f1_ema is None:
                self._f1_ema, self._f2_ema = f1, f2
            else:
                self._f1_ema = a * f1 + (1.0 - a) * self._f1_ema
                self._f2_ema = a * f2 + (1.0 - a) * self._f2_ema

            raw: dict = {}
            for name, (cf1, cf2) in VowelDetector._CENTERS.items():
                d = math.sqrt(
                    ((self._f1_ema - cf1) / VowelDetector._F1_SPAN) ** 2
                    + ((self._f2_ema - cf2) / VowelDetector._F2_SPAN) ** 2
                )
                raw[name] = 1.0 / (1.0 + d)

            total = sum(raw.values()) or 1.0
            normed = {k: v / total for k, v in raw.items()}
        else:
            normed = {"AAA": 0.0, "EEE": 0.0, "OOO": 0.0}

        a = self._smooth
        for k in self._scores:
            self._scores[k] = a * normed.get(k, 0.0) + (1.0 - a) * self._scores[k]

        return dict(self._scores)


class OnsetDetector:
    """Half-wave rectified spectral flux onset detector.

    Compares the normalised magnitude spectrum of successive frames and
    fires when the positive change (flux) or the energy rise exceeds the
    configured thresholds.
    """

    def __init__(self) -> None:
        self._prev_mag: Optional[np.ndarray] = None
        self._prev_db: float = -120.0

    def reset(self) -> None:
        self._prev_mag = None
        self._prev_db = -120.0

    def process(
        self,
        ring: np.ndarray,
        current_db: float,
        flux_threshold: float = 0.15,
        energy_rise_db: float = 8.0,
    ) -> bool:
        """Return True if a note onset is detected in the latest audio."""
        n = min(2048, len(ring))
        frame = ring[-n:].astype(np.float32) * np.hanning(n).astype(np.float32)
        mag = np.abs(np.fft.rfft(frame, n=n))

        onset = False
        if self._prev_mag is not None and len(self._prev_mag) == len(mag):
            peak_c = float(np.max(mag)) + 1e-9
            peak_p = float(np.max(self._prev_mag)) + 1e-9
            flux = float(
                np.sum(np.maximum(mag / peak_c - self._prev_mag / peak_p, 0.0))
            ) / len(mag)
            energy_rise = current_db - self._prev_db
            onset = flux > flux_threshold or energy_rise > energy_rise_db

        self._prev_mag = mag
        self._prev_db = current_db
        return onset


def cents_deviation(freq_hz: float) -> float:
    """Cents deviation of freq_hz from the nearest MIDI note (-50..+50)."""
    if freq_hz <= 0:
        return 0.0
    exact = 69 + 12 * math.log2(freq_hz / 440.0)
    nearest_note = int(math.floor(exact + 0.5))
    nearest_freq = 440.0 * 2.0 ** ((nearest_note - 69) / 12.0)
    return 1200.0 * math.log2(freq_hz / nearest_freq)