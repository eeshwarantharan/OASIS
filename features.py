"""
features.py — Orientation-invariant feature extraction (OASIS Final).

INPUT UNITS (matching Adafruit MPU6050 library / midterm firmware):
  accel : m/s²  (NOT g — Adafruit returns SI units directly)
  gyro  : rad/s (NOT °/s)

WINDOW FORMAT:
  list of tuples (ts_us, ax, ay, az, gx, gy, gz)
  ts_us is NTP microseconds (not used in feature extraction).

FEATURE VECTOR: 88-D, fully rotation-invariant.
  All features are computed on scalar magnitudes or matrix eigenvalues —
  both are provably invariant under SO(3) rotations. This means a tap
  detected with the palm facing down produces the same feature vector
  as the same tap with the palm facing sideways.

  Block layout:
    [0:60]  Per-segment magnitude statistics     (10 segs × 2 signals × 3 stats)
    [60:70] Covariance eigenvalues + ratios       (2 sensors × 5 values)
    [70:78] Global spectral descriptors           (2 signals × 4 descriptors)
    [78:80] Accel×Gyro cross-correlation          (peak value, lag)
    [80:88] Statistical moments on magnitudes     (2 signals × 4 moments)
"""

import numpy as np
from scipy.stats import skew, kurtosis as scipy_kurt

N_SEG    = 10
FEAT_DIM = 88

# ── Feature names (for EDA and interpretation) ────────────────────────────────
FEATURE_NAMES = (
    [f"seg{s}_amag_{m}" for s in range(N_SEG) for m in ["rms", "p2p", "sc"]]
  + [f"seg{s}_gmag_{m}" for s in range(N_SEG) for m in ["rms", "p2p", "sc"]]
  + [f"cov_accel_lam{i}" for i in range(3)]
  + ["cov_accel_r01", "cov_accel_r12"]
  + [f"cov_gyro_lam{i}"  for i in range(3)]
  + ["cov_gyro_r01",  "cov_gyro_r12"]
  + ["a_sc", "a_pf", "a_se", "a_ro85"]
  + ["g_sc", "g_pf", "g_se", "g_ro85"]
  + ["xcorr_peak", "xcorr_lag"]
  + ["a_mean", "a_std", "a_skew", "a_kurt"]
  + ["g_mean", "g_std", "g_skew", "g_kurt"]
)
assert len(FEATURE_NAMES) == FEAT_DIM


def extract_features(window: list) -> np.ndarray:
    """
    Parameters
    ----------
    window : list of (ts_us, ax, ay, az, gx, gy, gz)
        ax,ay,az in m/s²  |  gx,gy,gz in rad/s
        Minimum 5 samples required.

    Returns
    -------
    np.ndarray shape (88,) dtype float32
    """
    if len(window) < 5:
        return np.zeros(FEAT_DIM, dtype=np.float32)

    arr   = np.array([[r[1], r[2], r[3], r[4], r[5], r[6]] for r in window],
                     dtype=np.float64)
    a     = arr[:, :3]                           # (N, 3)  m/s²
    g     = arr[:, 3:]                           # (N, 3)  rad/s
    mag_a = np.linalg.norm(a, axis=1)            # (N,)
    mag_g = np.linalg.norm(g, axis=1)            # (N,)

    SR  = 100.0       # nominal sample rate Hz (midterm firmware)
    out = []

    # ── Block 1: per-segment magnitude stats (60) ────────────────────────────
    for mag in (mag_a, mag_g):
        for seg in np.array_split(mag, N_SEG):
            if len(seg) == 0:
                out.extend([0.0, 0.0, 0.0]); continue
            rms = float(np.sqrt(np.mean(seg**2)))
            p2p = float(seg.max() - seg.min())
            if len(seg) > 2:
                fft  = np.abs(np.fft.rfft(seg - seg.mean()))
                freq = np.fft.rfftfreq(len(seg), d=1.0 / SR)
                sc   = float(np.sum(freq * fft) / (fft.sum() + 1e-9))
            else:
                sc = 0.0
            out.extend([rms, p2p, sc])

    # ── Block 2: covariance eigenvalues + ratios (10) ────────────────────────
    for m in (a, g):
        cov  = np.cov(m.T)
        eigs = np.sort(np.linalg.eigvalsh(cov))[::-1]   # λ1 ≥ λ2 ≥ λ3
        out.extend(eigs.tolist())
        out.append(float(eigs[0] / (eigs[1] + 1e-9)))
        out.append(float(eigs[1] / (eigs[2] + 1e-9)))

    # ── Block 3: global spectral descriptors (8) ─────────────────────────────
    for mag in (mag_a, mag_g):
        fft  = np.abs(np.fft.rfft(mag - mag.mean()))
        freq = np.fft.rfftfreq(len(mag), d=1.0 / SR)
        d    = fft.sum() + 1e-9
        sc   = float(np.sum(freq * fft) / d)
        pf   = float(freq[np.argmax(fft)])
        pn   = (fft**2) / ((fft**2).sum() + 1e-9)
        se   = float(-np.sum(pn * np.log(pn + 1e-30)))
        ri   = int(np.searchsorted(np.cumsum(fft), 0.85 * fft.sum()))
        ro   = float(freq[min(ri, len(freq) - 1)])
        out.extend([sc, pf, se, ro])

    # ── Block 4: cross-correlation peak + lag (2) ────────────────────────────
    ac = mag_a - mag_a.mean()
    gc = mag_g - mag_g.mean()
    xc = np.correlate(ac, gc, mode="full") / (
        np.std(mag_a) * np.std(mag_g) * len(mag_a) + 1e-9)
    out.append(float(xc.max()))
    out.append(float(np.argmax(xc) - len(mag_a) + 1))

    # ── Block 5: statistical moments (8) ─────────────────────────────────────
    n = len(mag_a)
    for mag in (mag_a, mag_g):
        out.extend([
            float(np.mean(mag)),
            float(np.std(mag)),
            float(skew(mag))        if n > 2 else 0.0,
            float(scipy_kurt(mag))  if n > 2 else 0.0,
        ])

    assert len(out) == FEAT_DIM, f"dim mismatch: {len(out)}"
    return np.array(out, dtype=np.float32)
