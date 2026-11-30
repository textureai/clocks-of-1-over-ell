#!/usr/bin/env python3
"""
tools/core_spectra.py
=====================
Shared mathematical primitives for the Clocks of 1/l toolkit:
  - Fast Gaussian-tapered FFT of u-binned prime-power clock densities
  - Exact Faddeeva / Voigt half-line kernel K(z; U) = (sqrt(pi)*U/2) * w(-i*z*U/2)
  - Exact Weil explicit-formula conductor-digamma baseline W_U(t)
  - Smooth Riemann-von Mangoldt zero counts N_RvM(T; deg, N, r_C)
  - Exact Dedekind Artin conductors N_b = |disc(Q(b^{1/3}))| for pure cubic fields
  - Sub-grid parabolic peak finder
"""

import math
import numpy as np
from scipy.special import wofz, digamma, loggamma

DU = 0.0002
U_BINS = 92500
N_LIST = [2, 3, 4, 5, 6, 7, 8, 9, 11]
SIG_LIST = [0.3, 0.4, 0.5, 0.6, 0.7]
SIG_SAFE = [0.5, 0.6, 0.7]
SIG_N_LIST = [2, 3, 5, 7]

MB_DU = 0.0005
MB_UBINS = 32000


def faddeeva_K(z: np.ndarray, U: float) -> np.ndarray:
    """Exact half-line Gaussian-tapered Laplace kernel K(z; U)."""
    return 0.5 * math.sqrt(math.pi) * U * wofz(-0.5j * z * U)


def compute_spectrum_fft(grid_u: np.ndarray, U: float, du: float = DU,
                         nfft: int = 1 << 21, u_cut: float = None):
    """Compute complex transform F(t) = -sum grid_u * exp(-(u/U)^2) * exp(-i t u)."""
    u = np.arange(len(grid_u), dtype=np.float64) * du
    w = grid_u * np.exp(-((u / U) ** 2))
    if u_cut is not None:
        w = np.where(u < u_cut, w, 0.0)
    buf = np.zeros(nfft, dtype=np.float64)
    buf[:len(w)] = w
    F = -np.fft.fft(buf)
    dt = 2.0 * math.pi / (nfft * du)
    t = np.arange(nfft // 2, dtype=np.float64) * dt
    return t, F[:nfft // 2]


def weil_baseline(t: np.ndarray, N_cond: float, r_C: int) -> np.ndarray:
    """
    Pointwise Weil conductor-digamma baseline for a degree 2*r_C L-function with
    completed Gamma factor Gamma_C(s)^{r_C}:
        B(t) = 0.5*log(N) - r_C*log(2*pi) + r_C*Re(psi(0.5 + i*t)).
    """
    return 0.5 * math.log(N_cond) - r_C * math.log(2.0 * math.pi) + r_C * digamma(0.5 + 1j * t).real


_GH_X, _GH_W = np.polynomial.hermite.hermgauss(32)
_GH_W_NORM = _GH_W / math.sqrt(math.pi)


def weil_baseline_convolved(t: np.ndarray, N_cond: float, r_C: int, U: float) -> np.ndarray:
    """
    Exact Gaussian-convolved Weil conductor-digamma baseline matching the
    Gaussian prime-sum taper exp(-(u/U)^2):
        B_U(t) = 0.5*log(N) - r_C*log(2*pi)
                 + r_C * int_{-inf}^{inf} Re(psi(0.5 + i*(t - tau))) * (U / (2*sqrt(pi))) * exp(-tau^2 U^2 / 4) dtau.
    Evaluated to machine precision via 32-point Gauss-Hermite quadrature.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    # tau_k = 2 * x_k / U -> evaluate Re psi(0.5 + i*(t - tau_k))
    tau = (2.0 / U) * _GH_X  # (32,)
    # Chunk if t_arr is large to keep peak memory small
    psi_avg = np.empty_like(t_arr)
    chunk = 16384
    for start in range(0, len(t_arr), chunk):
        tc = t_arr[start:start + chunk]
        arg = 0.5 + 1j * (tc[:, None] - tau[None, :])
        psi_avg[start:start + chunk] = digamma(arg).real @ _GH_W_NORM
    return 0.5 * math.log(N_cond) - r_C * math.log(2.0 * math.pi) + r_C * psi_avg


def weil_baseline_real_dirichlet(t: np.ndarray, N_cond: float, parity: int = 0) -> np.ndarray:
    """
    Exact Weil conductor-digamma baseline for a degree-1 Dirichlet L-function
    L(s, chi) of conductor N_cond and parity a in {0, 1} (Gamma_R(s + a)):
        B(t) = 0.5*log(N/pi) + 0.5*Re(psi((0.5 + a + i*t)/2)).
    """
    return 0.5 * math.log(N_cond / math.pi) + 0.5 * digamma(0.5 * (0.5 + parity + 1j * t)).real


def rvm_count_artin(T: float, deg: int, N_cond: float, r_gamma_C: int = None) -> float:
    """Smooth Riemann-von Mangoldt zero count N(T) on [0, T] for purely complex Gamma_C^{r_C}."""
    if r_gamma_C is None:
        r_gamma_C = deg // 2
    lg = loggamma(0.5 + 1j * T)
    return (T / (2.0 * math.pi)) * math.log(N_cond) + (r_gamma_C / math.pi) * (lg.imag - T * math.log(2.0 * math.pi))


def pure_cubic_conductor(b: int) -> tuple:
    """
    Exact Dedekind Artin conductor N_b = |disc(Q(b^{1/3}))| for cube-free b = r*s^2:
      Type I  (b == +-1 mod 9): N_b = 3 * (r*s)^2
      Type II (otherwise):      N_b = 27 * (r*s)^2
    Returns (N_b, rad(b), field_type).
    """
    n = b
    rad = 1
    d = 2
    while d * d <= n:
        if n % d == 0:
            rad *= d
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        rad *= n
    if b % 9 in (1, 8):
        return 3 * rad * rad, rad, 1
    return 27 * rad * rad, rad, 2


def find_peaks_1d(t: np.ndarray, y: np.ndarray, t_min: float, t_max: float,
                  rel_thresh: float = 0.06, abs_thresh: float = None):
    """Find parabolic-refined local maxima of y(t) in [t_min, t_max]."""
    mask = (t >= t_min) & (t <= t_max)
    ts = t[mask]
    ys = y[mask]
    if len(ys) < 3:
        return np.array([]), np.array([])
    thresh = abs_thresh if abs_thresh is not None else rel_thresh * np.max(ys)
    idx = np.where((ys[1:-1] > ys[:-2]) & (ys[1:-1] >= ys[2:]) & (ys[1:-1] > thresh))[0] + 1
    pks, hts = [], []
    dt = ts[1] - ts[0]
    for k in idx:
        y0, y1, y2 = ys[k - 1], ys[k], ys[k + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-15 else 0.0
        pks.append(ts[k] + delta * dt)
        hts.append(y1)
    return np.array(pks), np.array(hts)
