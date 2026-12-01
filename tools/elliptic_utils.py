#!/usr/bin/env python3
"""
tools/elliptic_utils.py
=======================
Self-contained elliptic-curve L-function utilities (shared across Threads B, C, D):
  - Exact Frobenius traces a_p(E) = p + 1 - #E_tilde(F_p) for global minimal
    Weierstrass models y^2 + a1*x*y + a3*y = x^3 + a2*x^2 + a4*x + a6
    (works uniformly for good, split/non-split multiplicative, and additive primes)
  - Exact multiplicative Dirichlet coefficients a_n(E)
  - Exact explicit-formula von Mangoldt prime-power coefficients c_Lambda(p^m)
  - Vectorized Lavrik AFE evaluator Lambda_E(s), critical-line Z_E(t), zero finder,
    and argument-principle interval zero counter for L(s, E) (analytic normalization
    s = 1/2 + i*t, Gamma factor Gamma_C(s + 1/2) = 2*(2*pi)^{-(s+1/2)}*Gamma(s+1/2))
  - Curated catalog of real minimal elliptic curves E/Q of ranks r = 0, 1, 2, 3
    (all verified numerically by functional equation + central vanishing order).
"""

import math
import os
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as scipy_gamma, loggamma, digamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.lavrik_afe import get_spf, upper_gammainc_vec


# Curated global minimal Weierstrass models (all functionally verified to <1e-6 via Lavrik AFE):
# (label, (a1, a2, a3, a4, a6), conductor N_E, root_number w_E, analytic_rank r)
CURATED_ELLIPTIC_CURVES = [
    # Rank 0 (w = +1)
    ("11a1",   (0, -1, 1, -10, -20),       11,   +1, 0),
    ("14a1",   (1,  0, 1,   4,  -6),       14,   +1, 0),
    ("15a1",   (1,  1, 1, -10, -10),       15,   +1, 0),
    ("17a1",   (1, -1, 1,  -1, -14),       17,   +1, 0),
    ("19a1",   (0,  1, 1,  -9, -15),       19,   +1, 0),
    ("20a1",   (0,  1, 0,   4,   4),       20,   +1, 0),
    ("21a1",   (1,  0, 0,  -4,  -1),       21,   +1, 0),
    ("24a1",   (0, -1, 0,  -4,   4),       24,   +1, 0),
    ("26a1",   (1,  0, 1,  -5,  -8),       26,   +1, 0),
    ("27a1",   (0,  0, 1,   0,  -7),       27,   +1, 0),
    ("32a1",   (0,  0, 0,   4,   0),       32,   +1, 0),
    ("35a1",   (0,  1, 1,   9,   1),       35,   +1, 0),
    ("49a1",   (1, -1, 0,  -2,  -1),       49,   +1, 0),
    ("54a1",   (1, -1, 1,   1,  -1),       54,   +1, 0),
    ("64a1",   (0,  0, 0,  -4,   0),       64,   +1, 0),
    ("121a1",  (1,  1, 1, -30, -76),      121,   +1, 0),
    # Rank 1 (w = -1)
    ("37a1",   (0,  0, 1,  -1,   0),       37,   -1, 1),
    ("43a1",   (0,  1, 1,   0,   0),       43,   -1, 1),
    ("53a1",   (1, -1, 1,   0,   0),       53,   -1, 1),
    ("57a1",   (0, -1, 1,  -2,   2),       57,   -1, 1),
    ("58a1",   (1, -1, 0,  -1,   1),       58,   -1, 1),
    ("61a1",   (1,  0, 0,  -2,   1),       61,   -1, 1),
    ("65a1",   (1,  0, 0,  -1,   0),       65,   -1, 1),
    ("77a1",   (0,  0, 1,   2,   0),       77,   -1, 1),
    ("79a1",   (1,  1, 1,  -2,   0),       79,   -1, 1),
    ("82a1",   (1,  0, 1,  -2,   0),       82,   -1, 1),
    ("83a1",   (1,  1, 1,   1,   0),       83,   -1, 1),
    ("88a1",   (0,  0, 0,  -4,   4),       88,   -1, 1),
    ("89a1",   (1,  1, 1,  -1,   0),       89,   -1, 1),
    ("91a1",   (0,  0, 1,   1,   0),       91,   -1, 1),
    ("91b1",   (0,  1, 1,  -7,   5),       91,   -1, 1),
    ("92b1",   (0,  0, 0,  -1,   1),       92,   -1, 1),
    ("101a1",  (0,  1, 1,  -1,  -1),      101,   -1, 1),
    ("102a1",  (1,  1, 0,  -2,   0),      102,   -1, 1),
    # Rank 2 (w = +1)
    ("389a1",  (0,  1, 1,  -2,   0),      389,   +1, 2),
    ("433a1",  (1,  0, 0,   0,   1),      433,   +1, 2),
    ("446d1",  (1, -1, 0,  -4,   4),      446,   +1, 2),
    ("571b1",  (0,  1, 1,  -4,   2),      571,   +1, 2),
    ("643a1",  (1,  0, 0,  -4,   3),      643,   +1, 2),
    ("997a1",  (0, -1, 1,  -5,  -3),      997,   +1, 2),
    ("1909a1", (0,  0, 1,  -4,   2),     1909,   +1, 2),
    ("2123a1", (0,  0, 1,  -1,   2),     2123,   +1, 2),
    ("3779a1", (0,  0, 1,   2,  -3),     3779,   +1, 2),
    ("4069a1", (0,  0, 1,  -4,   0),     4069,   +1, 2),
    ("4139a1", (0, -1, 1,   4,   0),     4139,   +1, 2),
    ("4195a1", (0,  0, 1,  -8,   9),     4195,   +1, 2),
    # Rank 3 (w = -1)
    ("5077a1",  (0,  0, 1,  -7,   6),    5077,   -1, 3),
    ("11197a1", (1, -1, 1,  -6,   0),   11197,   -1, 3),
    ("12279a1", (0, -1, 1, -10,  12),   12279,   -1, 3),
    ("16811a1", (0,  0, 1,  -1,   6),   16811,   -1, 3),
    ("18097a1", (1,  1, 1, -10,   6),   18097,   -1, 3),
    ("21443a1", (1,  1, 1,  -5,   6),   21443,   -1, 3),
]


def weierstrass_invariants(ainvs: tuple):
    a1, a2, a3, a4, a6 = ainvs
    b2 = a1 * a1 + 4 * a2
    b4 = 2 * a4 + a1 * a3
    b6 = a3 * a3 + 4 * a6
    b8 = a1 * a1 * a6 + 4 * a2 * a6 - a1 * a3 * a4 + a2 * a3 * a3 - a4 * a4
    c4 = b2 * b2 - 24 * b4
    Delta = -b2 * b2 * b8 - 8 * (b4 ** 3) - 27 * (b6 ** 2) + 9 * b2 * b4 * b6
    return c4, Delta


def _radical(n: int) -> int:
    n = abs(n)
    r = 1
    d = 2
    while d * d <= n:
        if n % d == 0:
            r *= d
            while n % d == 0:
                n //= d
        d += 1
    return r * n if n > 1 else r


def generate_unbiased_semistable_pool(n_target: int = 180, N_min: int = 200, N_max: int = 12000):
    """
    Generate an UNBIASED natural pool of semistable (gcd(Delta, c4) = 1 -> global minimal,
    N_E = rad(|Delta|)) elliptic curves from a small Weierstrass box, with EVERY curve's
    conductor, root number w_E, and analytic rank r independently certified via Lavrik AFE.
    """
    pool = []
    seen = set()
    for a4 in range(-7, 6):
        for a6 in range(-5, 8):
            for a1 in (0, 1):
                for a2 in (-1, 0, 1):
                    for a3 in (0, 1):
                        ainvs = (a1, a2, a3, a4, a6)
                        c4, D = weierstrass_invariants(ainvs)
                        if D == 0 or math.gcd(abs(D), abs(c4)) != 1:
                            continue
                        N_E = _radical(D)
                        if N_E < N_min or N_E > N_max:
                            continue
                        sig = (N_E, elliptic_ap(ainvs, 2), elliptic_ap(ainvs, 3),
                               elliptic_ap(ainvs, 5), elliptic_ap(ainvs, 7))
                        if sig in seen:
                            continue
                        seen.add(sig)
                        prepped = prepare_elliptic_afe(ainvs, N_E, +1, x_cutoff=28.0)
                        _, _, nz_n, nz_a, x_arr = prepped
                        s_chk = 2.8 + 0.9j
                        n_dir = min(len(nz_n), 450)
                        L_dir = complex(np.sum(nz_a[:n_dir] * (nz_n[:n_dir] ** (-(s_chk + 0.5)))))
                        Lp = eval_L_elliptic(s_chk, N_E, +1, nz_a, x_arr)
                        Lm = eval_L_elliptic(s_chk, N_E, -1, nz_a, x_arr)
                        ep = abs(Lp - L_dir) / max(abs(L_dir), 1e-12)
                        em = abs(Lm - L_dir) / max(abs(L_dir), 1e-12)
                        if min(ep, em) > 1e-5:
                            continue
                        w_E = +1 if ep < em else -1
                        if w_E == +1:
                            l0 = abs(eval_lambda_elliptic(0.5, N_E, +1, nz_a, x_arr))
                            r = 0 if l0 > 1e-5 else 2
                        else:
                            d1 = abs(eval_lambda_elliptic(0.5 + 1e-3, N_E, -1, nz_a, x_arr)) / 1e-3
                            r = 1 if d1 > 1e-4 else 3
                        pool.append((f"S{N_E}_{len(pool)}", ainvs, N_E, w_E, r))
                        if len(pool) >= n_target:
                            return pool
    return pool


_LEG_CACHE = {}


def _legendre_table(p: int) -> np.ndarray:
    """Array leg[0..p-1] with leg[0]=0, leg[r]=+1 if r is QR mod p else -1."""
    tbl = _LEG_CACHE.get(p)
    if tbl is None:
        tbl = np.full(p, -1, dtype=np.int8)
        tbl[0] = 0
        xs = np.arange(1, (p + 1) // 2, dtype=np.int64)
        tbl[(xs * xs) % p] = 1
        _LEG_CACHE[p] = tbl
    return tbl


def elliptic_ap(ainvs: tuple, p: int) -> int:
    """
    Exact Frobenius trace a_p(E) = p + 1 - #E_tilde(F_p) for a global minimal
    Weierstrass model ainvs = (a1, a2, a3, a4, a6).
    Holds universally for good, multiplicative (split/non-split), and additive primes!
    """
    a1, a2, a3, a4, a6 = ainvs
    if p <= 3:
        cnt = 1  # point at infinity
        for x in range(p):
            rhs = (x * x * x + a2 * x * x + a4 * x + a6) % p
            b_lin = (a1 * x + a3) % p
            for y in range(p):
                if (y * y + b_lin * y - rhs) % p == 0:
                    cnt += 1
        return p + 1 - cnt

    # For p >= 5: complete the square -> (2y + a1*x + a3)^2 = 4*rhs + (a1*x + a3)^2 (mod p)
    # Number of affine points = p + sum_{x=0}^{p-1} legendre(D(x), p)
    # So a_p = p + 1 - (1 + p + sum leg) = -sum_{x=0}^{p-1} leg[D(x) mod p].
    x = np.arange(p, dtype=np.int64)
    a1m, a2m, a3m, a4m, a6m = a1 % p, a2 % p, a3 % p, a4 % p, a6 % p
    rhs = (((x * x) % p) * x + a2m * ((x * x) % p) + a4m * x + a6m) % p
    lin = (a1m * x + a3m) % p
    disc = (4 * rhs + lin * lin) % p
    leg = _legendre_table(p)
    return int(-np.sum(leg[disc], dtype=np.int64))


def elliptic_ap_table(ainvs: tuple, primes: np.ndarray) -> np.ndarray:
    """Vector of a_p(E) for all primes in `primes`."""
    return np.array([elliptic_ap(ainvs, int(p)) for p in primes], dtype=np.int64)


def elliptic_dirichlet_coeffs(ainvs: tuple, N_E: int, max_n: int) -> np.ndarray:
    """Exact multiplicative Dirichlet coefficients a_n(E) for 1 <= n <= max_n."""
    spf = get_spf(max_n)
    a = np.zeros(max_n + 1, dtype=np.int64)
    a[1] = 1
    primes = np.nonzero(spf == np.arange(max_n + 1))[0]
    primes = primes[primes >= 2]
    ap_map = {int(p): elliptic_ap(ainvs, int(p)) for p in primes}

    for n in range(2, max_n + 1):
        p = int(spf[n])
        m = n // p
        k = 1
        while m % p == 0:
            m //= p
            k += 1
        am = a[m]
        if am == 0:
            continue
        ap = ap_map[p]
        if N_E % p == 0:
            # Bad reduction: L_p = (1 - a_p p^{-S})^{-1} -> a(p^k) = a_p^k
            apk = ap ** k
        else:
            # Good reduction: a(p^k) = a_p * a(p^{k-1}) - p * a(p^{k-2})
            if k == 1:
                apk = ap
            else:
                prev2, prev1 = 1, ap
                for _ in range(2, k + 1):
                    prev2, prev1 = prev1, ap * prev1 - p * prev2
                apk = prev1
        a[n] = am * apk
    return a


def elliptic_von_mangoldt_coeffs(ainvs: tuple, N_E: int, primes: np.ndarray, X: int):
    """
    Returns arrays (u_arr, c_lam_arr, pm_arr) for all prime powers p^m <= X where
        -L'/L(s, E) = sum_{p^m} (c_Lambda(p^m) * log(p) / p^{m/2}) * p^{-m*s}
    with s = S - 1/2 (critical line Re(s) = 1/2).
    """
    u_list, c_list, pm_list = [], [], []
    for p_np in primes:
        p = int(p_np)
        if p > X:
            break
        lp = math.log(p)
        ap = elliptic_ap(ainvs, p)
        if N_E % p == 0:
            if ap == 0:
                continue
            pm, m = p, 1
            while pm <= X:
                u_list.append(m * lp)
                c_list.append(float(ap ** m))
                pm_list.append(float(pm))
                pm *= p
                m += 1
        else:
            # Newton power sums s_m = alpha^m + beta^m with s_0 = 2, s_1 = a_p, s_m = a_p*s_{m-1} - p*s_{m-2}
            s_prev2, s_prev1 = 2.0, float(ap)
            pm, m = p, 1
            while pm <= X:
                sm = s_prev1 if m == 1 else (ap * s_prev1 - p * s_prev2)
                if m >= 2:
                    s_prev2, s_prev1 = s_prev1, sm
                u_list.append(m * lp)
                c_list.append(sm)
                pm_list.append(float(pm))
                pm *= p
                m += 1
    return (np.array(u_list, dtype=np.float64),
            np.array(c_list, dtype=np.float64),
            np.array(pm_list, dtype=np.float64))


def rvm_count_elliptic(T: float, N_E: float) -> float:
    """
    Smooth Riemann-von Mangoldt zero count N(T) for L(s, E) on (0, T]
    (counting strictly positive imaginary parts; excluding half of central rank r at t=0):
        Lambda_E(1/2 + it) = (sqrt(N)/(2pi))^{1+it} Gamma(1+it) L(1/2+it, E).
    """
    lg = loggamma(1.0 + 1j * T)
    return (T / (2.0 * math.pi)) * math.log(N_E) + (1.0 / math.pi) * (lg.imag - T * math.log(2.0 * math.pi))


_GH_X, _GH_W = np.polynomial.hermite.hermgauss(32)
_GH_W_NORM = _GH_W / math.sqrt(math.pi)


def weil_baseline_elliptic_convolved(t: np.ndarray, N_E: float, U: float) -> np.ndarray:
    """
    Exact Gaussian-convolved Weil conductor-digamma baseline for L(s, E)
    (Gamma factor Gamma_C(s + 1/2) -> Re psi(1 + it)):
        B_U(t) = 0.5*log(N_E) - log(2*pi) + Re psi_U(1 + i*t).
    """
    t_arr = np.asarray(t, dtype=np.float64)
    tau = (2.0 / U) * _GH_X
    arg = 1.0 + 1j * (t_arr[:, None] - tau[None, :])
    psi_avg = digamma(arg).real @ _GH_W_NORM
    return 0.5 * math.log(N_E) - math.log(2.0 * math.pi) + psi_avg


def prepare_elliptic_afe(ainvs: tuple, N_E: int, w_E: int, x_cutoff: float = 36.0):
    c_const = 2.0 * math.pi / math.sqrt(float(N_E))
    max_n = max(60, int(math.ceil(x_cutoff / c_const)))
    a = elliptic_dirichlet_coeffs(ainvs, N_E, max_n)
    nz_n = np.nonzero(a)[0]
    nz_n = nz_n[nz_n >= 1].astype(np.float64)
    nz_a = a[nz_n.astype(np.int64)].astype(np.float64)
    x_arr = c_const * nz_n
    return N_E, w_E, nz_n, nz_a, x_arr


def _upper_gammainc_complex(s: complex, z: np.ndarray) -> np.ndarray:
    """Complex-argument vectorized upper incomplete gamma Gamma(s, z) for rotated Lavrik AFE."""
    z = np.asarray(z, dtype=np.complex128)
    out = np.empty(z.shape, dtype=np.complex128)
    m_small = np.abs(z) < 2.0
    m_large = ~m_small
    if np.any(m_small):
        xs = z[m_small]
        gs = scipy_gamma(s)
        term = np.ones_like(xs, dtype=np.complex128)
        total = term / s
        for k in range(1, 52):
            term = term * (-xs / k)
            add = term / (s + k)
            total += add
            if np.max(np.abs(add)) < 1e-16:
                break
        out[m_small] = gs - (xs ** s) * total
    if np.any(m_large):
        xl = z[m_large]
        tiny = 1e-300
        b0 = xl + 1.0 - s
        f = np.where(np.abs(b0) < tiny, tiny, b0)
        C = f.copy()
        D = np.zeros_like(f)
        for k in range(1, 180):
            ak = -k * (k - s)
            bk = xl + (2.0 * k + 1.0) - s
            D = bk + ak * D
            D = np.where(np.abs(D) < tiny, tiny, D)
            C = bk + ak / C
            C = np.where(np.abs(C) < tiny, tiny, C)
            D = 1.0 / D
            delta = C * D
            f = f * delta
            if np.max(np.abs(delta - 1.0)) < 1e-14:
                break
        out[m_large] = np.exp(-xl) * (xl ** s) / f
    return out


def eval_lambda_elliptic(s: complex, N_E: int, w_E: int, nz_a: np.ndarray, x_arr: np.ndarray) -> complex:
    """
    Exact completed L-function Lambda_E(s) = (sqrt(N)/(2pi))^{s+1/2} Gamma(s+1/2) L(s, E)
    via Lavrik rotated incomplete-Gamma AFE (automatically rotates contour delta = exp(i*theta)
    when |Im(s)| > 10 to prevent exponential Gamma cancellation in float64):
        Lambda_E(s) = sum_n a_n [ x_n^{-(s+1/2)} Gamma(s+1/2, x_n*delta)
                                + w_E x_n^{-(3/2-s)} Gamma(3/2-s, x_n/delta) ].
    """
    S = s + 0.5
    S_dual = 2.0 - S
    t_abs = abs(s.imag)
    if t_abs <= 10.0:
        val = np.sum(
            nz_a * ((x_arr ** (-S)) * upper_gammainc_vec(S, x_arr)
                    + w_E * (x_arr ** (-S_dual)) * upper_gammainc_vec(S_dual, x_arr))
        )
    else:
        theta = min(1.0, 0.04 * t_abs)
        if s.imag < 0:
            theta = -theta
        delta = complex(math.cos(theta), math.sin(theta))
        val = np.sum(
            nz_a * ((x_arr ** (-S)) * _upper_gammainc_complex(S, x_arr * delta)
                    + w_E * (x_arr ** (-S_dual)) * _upper_gammainc_complex(S_dual, x_arr / delta))
        )
    return complex(val)


def eval_L_elliptic(s: complex, N_E: int, w_E: int, nz_a: np.ndarray, x_arr: np.ndarray) -> complex:
    """Evaluate L(s, E) = L_arith(s + 1/2, E) via Lavrik AFE."""
    c_const = 2.0 * math.pi / math.sqrt(float(N_E))
    S = s + 0.5
    lam = eval_lambda_elliptic(s, N_E, w_E, nz_a, x_arr)
    return complex(lam * np.exp(S * math.log(c_const) - loggamma(S)))


def verify_elliptic_functional_equation(ainvs: tuple, N_E: int, w_E: int, s_test: complex = 0.73 + 1.41j) -> float:
    """
    Independent check that Lambda_E(s) matches the direct Dirichlet series at s = 2.5 + 1.1j
    (catching any wrong conductor N_E, wrong root number w_E, or non-minimal model!).
    Returns relative error between Lavrik AFE and direct Dirichlet series at s = 2.6 + 1.3j.
    """
    prepped = prepare_elliptic_afe(ainvs, N_E, w_E, x_cutoff=38.0)
    _, _, nz_n, nz_a, x_arr = prepped
    s_chk = 2.6 + 1.3j
    L_afe = eval_L_elliptic(s_chk, N_E, w_E, nz_a, x_arr)
    # Direct Dirichlet series sum_{n<=M} (a_n / sqrt(n)) n^{-s_chk} = sum a_n n^{-(s_chk + 0.5)}
    a_dir = elliptic_dirichlet_coeffs(ainvs, N_E, max(2000, len(nz_n) * 2))
    ns = np.arange(1, len(a_dir), dtype=np.float64)
    L_dir = complex(np.sum(a_dir[1:] * (ns ** (-(s_chk + 0.5)))))
    return float(abs(L_afe - L_dir) / max(abs(L_dir), 1e-12))


def argument_principle_elliptic_count(ainvs: tuple, N_E: int, w_E: int, T: float,
                                      prepped=None, sigma_right: float = 2.2) -> dict:
    """
    Independent argument-principle count of ALL zeros of L(s, E) in 0 < Im(s) < T
    PLUS half the central multiplicity r/2 at s = 1/2!
    (Specifically: N_total_half_plane = (r/2) + #{0 < gamma < T} = N_RvM(T) + (1/pi) Delta arg L.)
    """
    if prepped is None:
        prepped = prepare_elliptic_afe(ainvs, N_E, w_E, x_cutoff=36.0)
    _, _, nz_n, nz_a, x_arr = prepped

    n_vert = max(50, int(math.ceil(T * 10.0)))
    t_vert = np.linspace(0.0, T, n_vert)
    n_ds = min(len(nz_n), 4000)
    w_sig = nz_a[:n_ds] * (nz_n[:n_ds] ** (-(sigma_right + 0.5)))
    log_n = np.log(nz_n[:n_ds])
    L_vert = np.exp(-1j * np.outer(t_vert, log_n)) @ w_sig
    ang_vert = np.unwrap(np.angle(L_vert))
    d_ang_vert = float(ang_vert[-1] - ang_vert[0])

    sig_pts = list(np.linspace(sigma_right, 0.5, 25))
    vals_h = [eval_L_elliptic(complex(sg, T), N_E, w_E, nz_a, x_arr) for sg in sig_pts]
    for _ in range(4):
        new_s, new_v, sub = [sig_pts[0]], [vals_h[0]], False
        for k in range(len(sig_pts) - 1):
            da = abs(math.atan2((vals_h[k + 1] / vals_h[k]).imag,
                                (vals_h[k + 1] / vals_h[k]).real)) if abs(vals_h[k]) > 1e-14 else math.pi
            if da > 0.35:
                sm = 0.5 * (sig_pts[k] + sig_pts[k + 1])
                new_s.append(sm)
                new_v.append(eval_L_elliptic(complex(sm, T), N_E, w_E, nz_a, x_arr))
                sub = True
            new_s.append(sig_pts[k + 1])
            new_v.append(vals_h[k + 1])
        sig_pts, vals_h = new_s, new_v
        if not sub:
            break
    ang_horiz = np.unwrap(np.angle(np.array(vals_h, dtype=np.complex128)))
    d_ang_horiz = float(ang_horiz[-1] - ang_horiz[0])

    S_T = (d_ang_vert + d_ang_horiz) / math.pi
    N_rvm = rvm_count_elliptic(T, float(N_E))
    N_cont = N_rvm + S_T  # equals (r/2) + #{0 < gamma < T}
    # Round to nearest half-integer (since r/2 can be half-integer for odd rank!)
    N_half = round(2.0 * N_cont) / 2.0
    return {
        "T": float(T),
        "N_cont": round(N_cont, 4),
        "N_half": N_half,
        "dist_to_half": round(abs(N_cont - N_half), 4),
    }


def compute_elliptic_afe_zeros(ainvs: tuple, N_E: int, w_E: int, rank: int,
                               t_max: float = 16.0, dt: float = 0.04,
                               verify_count: bool = True) -> dict:
    """Compute strictly positive critical-line zeros of L(s, E) in (0, t_max] via rotated Lavrik AFE."""
    x_cut = 36.0 if t_max <= 16.0 else 72.0
    prepped = prepare_elliptic_afe(ainvs, N_E, w_E, x_cutoff=x_cut)
    _, _, nz_n, nz_a, x_arr = prepped

    def Z_val(t_f: float) -> float:
        s = 0.5 + 1j * t_f
        g_abs = abs(scipy_gamma(1.0 + 1j * t_f))
        lam = eval_lambda_elliptic(s, N_E, w_E, nz_a, x_arr)
        return float(lam.real / g_abs) if w_E == 1 else float(lam.imag / g_abs)

    t_grid = np.arange(0.0, t_max + 0.5 * dt, dt)
    vals = np.array([Z_val(float(t)) for t in t_grid], dtype=np.float64)

    brackets = []
    # Skip t = 0 itself (handled via central rank r)
    start_i = 1 if rank > 0 else 0
    for i in range(start_i, len(t_grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if v0 == 0.0 and t_grid[i] > 1e-4:
            brackets.append((float(t_grid[i]), float(t_grid[i])))
        elif v0 * v1 < 0.0:
            brackets.append((float(t_grid[i]), float(t_grid[i + 1])))

    # Local-extremum subdivision for close pairs
    for i in range(max(1, start_i), len(t_grid) - 1):
        vm, v0, vp = vals[i - 1], vals[i], vals[i + 1]
        if vm * v0 > 0.0 and v0 * vp > 0.0 and abs(v0) < abs(vm) and abs(v0) < abs(vp):
            sub_t = np.linspace(float(t_grid[i - 1]), float(t_grid[i + 1]), 13)
            sub_v = [Z_val(float(st)) for st in sub_t]
            for j in range(len(sub_t) - 1):
                if sub_v[j] * sub_v[j + 1] < 0.0:
                    brackets.append((float(sub_t[j]), float(sub_t[j + 1])))

    brackets.sort()
    zeros = []
    for a_lo, b_hi in brackets:
        root = a_lo if a_lo == b_hi else brentq(Z_val, a_lo, b_hi, xtol=1e-11, rtol=1e-11)
        if root > 1e-4 and (not zeros or abs(root - zeros[-1]) > 1e-6):
            zeros.append(float(root))

    out = {
        "N_E": int(N_E), "w_E": int(w_E), "rank": int(rank),
        "t_max": float(t_max), "zeros": zeros, "n_pos_zeros": len(zeros),
        "Z_at_0": float(vals[0]),
    }
    if verify_count:
        T_chk = float(t_max)
        if any(abs(z - T_chk) < 0.05 for z in zeros):
            T_chk -= 0.09
        ap = argument_principle_elliptic_count(ainvs, N_E, w_E, T_chk, prepped=prepped)
        n_pos_below = sum(1 for z in zeros if z < T_chk)
        expected_half = n_pos_below + 0.5 * rank
        ap["n_pos_below_T"] = n_pos_below
        ap["expected_N_half"] = expected_half
        ap["count_matches_arg_principle"] = (abs(expected_half - ap["N_half"]) < 1e-6)
        out["arg_principle_check"] = ap
    return out


def _self_test():
    print("Verifying ALL curated elliptic curves (functional equation check)...")
    bad = []
    for label, ainvs, N_E, w_E, r in CURATED_ELLIPTIC_CURVES:
        err = verify_elliptic_functional_equation(ainvs, N_E, w_E)
        if err > 1e-4:
            bad.append((label, N_E, w_E, r, err))
    if bad:
        print("FAILED CURVES:", bad)
        raise AssertionError(f"Functional equation mismatch on {len(bad)} curves!")
    print(f"  All {len(CURATED_ELLIPTIC_CURVES)}/{len(CURATED_ELLIPTIC_CURVES)} curves verified against Dirichlet series!")

    # Verify argument-principle zero counts on representative rank 0, 1, 2, 3 curves
    for label, ainvs, N_E, w_E, r in [
        CURATED_ELLIPTIC_CURVES[0],   # 11a1 (r=0)
        CURATED_ELLIPTIC_CURVES[16],  # 37a1 (r=1)
        CURATED_ELLIPTIC_CURVES[34],  # 389a1 (r=2)
        CURATED_ELLIPTIC_CURVES[46],  # 5077a1 (r=3)
    ]:
        res = compute_elliptic_afe_zeros(ainvs, N_E, w_E, r, t_max=15.0, verify_count=True)
        ap = res["arg_principle_check"]
        print(f"  {label:7s} (N={N_E:5d}, w={w_E:+d}, r={r}): pos_zeros={ap['n_pos_below_T']:2d}, "
              f"N_half={ap['N_half']:5.1f} (cont={ap['N_cont']:6.3f}, match={ap['count_matches_arg_principle']}) | "
              f"first 3={[round(z, 5) for z in res['zeros'][:3]]}")
        assert ap["count_matches_arg_principle"], f"Arg-principle failed on {label}: {ap}"
    print("Elliptic curve Lavrik AFE + argument principle self-test PASSED!")


if __name__ == "__main__":
    _self_test()
