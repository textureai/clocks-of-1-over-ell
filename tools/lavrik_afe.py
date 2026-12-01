#!/usr/bin/env python3
"""
tools/lavrik_afe.py
===================
Independent Approximate Functional Equation (Lavrik incomplete-Gamma) numerical
zero solver and argument-principle interval zero counter for pure cubic Artin
L-functions L_{3,b}(s) = zeta_{Q(b^{1/3})}(s) / zeta(s).

Completely independent of the binary-clock FFT engine:
  - Builds exact multiplicative Dirichlet coefficients c_b(n) from Dedekind's
    prime-splitting theorem in Q(b^{1/3}), including exact ramified primes (p | b)
    and the exact Type I / Type II p = 3 Euler factor.
  - Evaluates the completed self-dual L-function (root number epsilon = +1):
        Lambda_b(s) = sum_{n>=1} c_b(n) * [ x_n^{-s} Gamma(s, x_n) + x_n^{-(1-s)} Gamma(1-s, x_n) ]
    where x_n = 2*pi*n / sqrt(N_b), via vectorized complex128 power series
    (x < 2.0) + modified Lentz Legendre continued fraction (x >= 2.0).
  - Scans for sign changes on s = 1/2 + i*t with adaptive local-extremum subdivision
    to catch close pairs that a coarse grid step could step over, then refines each
    bracket to 1e-12 via Brent's method.
  - Provides `argument_principle_zero_count(b, T)` to independently count all zeros
    in 0 < Im(s) < T via the continuous phase change of Lambda_b(s) around the
    half-strip boundary [2 -> 2 + iT -> 1/2 + iT], catching any missed close pair
    or off-line zero inside the benchmark interval.
"""

import math
import os
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as scipy_gamma, loggamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor, rvm_count_artin


def _build_spf(limit: int) -> np.ndarray:
    spf = np.arange(limit + 1, dtype=np.int32)
    for i in range(2, int(limit ** 0.5) + 1):
        if spf[i] == i:
            spf[i * i::i] = np.minimum(spf[i * i::i], i)
    return spf


_SPF_CACHE = {}


def get_spf(limit: int) -> np.ndarray:
    if limit not in _SPF_CACHE:
        _SPF_CACHE[limit] = _build_spf(limit)
    return _SPF_CACHE[limit]


def cubic_dirichlet_coeffs(b: int, max_n: int) -> np.ndarray:
    """
    Exact multiplicative Dirichlet coefficients c_b(n) for 1 <= n <= max_n of
    L_{3,b}(s) = zeta_{Q(b^{1/3})}(s) / zeta(s) = prod_p L_{3,b,p}(s).

    Local Euler factors:
      - p | b:               L_p = 1  (total ramification -> c(p^k) = 0)
      - p = 3, Type II:      L_3 = 1  (total ramification -> c(3^k) = 0)
      - p = 3, Type I:       L_3 = (1 - 3^{-s})^{-1}  (3 O_K = p_1^2 p_2 -> c(3^k) = 1)
      - p == 2 mod 3 (p!|b): L_p = (1 - p^{-2s})^{-1} (c(p^k) = 1 if k even else 0)
      - p == 1 mod 3, cube:  L_p = (1 - p^{-s})^{-2}  (c(p^k) = k + 1)
      - p == 1 mod 3, non:   L_p = (1 + p^{-s} + p^{-2s})^{-1} (c(p^k) = 1,-1,0 period 3)
    """
    _, _, ftype = pure_cubic_conductor(b)
    spf = get_spf(max_n)
    c = np.zeros(max_n + 1, dtype=np.int64)
    c[1] = 1

    primes = np.nonzero(spf == np.arange(max_n + 1))[0]
    primes = primes[primes >= 2]

    p_kind = {}
    for p_np in primes:
        p = int(p_np)
        if b % p == 0:
            p_kind[p] = 0
        elif p == 3:
            p_kind[p] = 1 if ftype == 1 else 0
        elif p % 3 == 2:
            p_kind[p] = 2
        else:
            p_kind[p] = 3 if pow(b % p, (p - 1) // 3, p) == 1 else 4

    for n in range(2, max_n + 1):
        p = int(spf[n])
        m = n // p
        k = 1
        while m % p == 0:
            m //= p
            k += 1
        cm = c[m]
        if cm == 0:
            continue
        kind = p_kind[p]
        if kind == 0:
            cpk = 0
        elif kind == 1:
            cpk = 1
        elif kind == 2:
            cpk = 1 if (k & 1) == 0 else 0
        elif kind == 3:
            cpk = k + 1
        else:
            r = k % 3
            cpk = 1 if r == 0 else (-1 if r == 1 else 0)
        c[n] = cm * cpk
    return c


def upper_gammainc_vec(s: complex, x: np.ndarray) -> np.ndarray:
    """
    Vectorized complex128 upper incomplete gamma Gamma(s, x) for general complex s
    (not a non-positive integer) and real array x > 0.
    """
    out = np.empty(x.shape, dtype=np.complex128)
    x_thresh = 2.0
    m_small = x < x_thresh
    m_large = ~m_small

    if np.any(m_small):
        xs = x[m_small]
        gs = scipy_gamma(s)
        term = np.ones_like(xs, dtype=np.complex128)
        total = term / s
        for k in range(1, 42):
            term = term * (-xs / k)
            add = term / (s + k)
            total += add
            if np.max(np.abs(add)) < 1e-16:
                break
        out[m_small] = gs - (xs ** s) * total

    if np.any(m_large):
        xl = x[m_large]
        tiny = 1e-300
        b0 = xl + 1.0 - s
        f = np.where(np.abs(b0) < tiny, tiny, b0)
        C = f.copy()
        D = np.zeros_like(f)
        for k in range(1, 130):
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


def _prepare_afe_arrays(b: int, x_cutoff: float = 36.0):
    N_b, rad_b, ftype = pure_cubic_conductor(b)
    c_const = 2.0 * math.pi / math.sqrt(float(N_b))
    max_n = max(40, int(math.ceil(x_cutoff / c_const)))
    c = cubic_dirichlet_coeffs(b, max_n)
    nz_n = np.nonzero(c)[0]
    nz_n = nz_n[nz_n >= 1].astype(np.float64)
    nz_c = c[nz_n.astype(np.int64)].astype(np.float64)
    x_arr = c_const * nz_n
    return N_b, rad_b, ftype, nz_n, nz_c, x_arr


def eval_L_via_lavrik(s: complex, N_b: int, nz_c: np.ndarray, x_arr: np.ndarray) -> complex:
    """
    Evaluate L_{3,b}(s) at any complex s (away from s = 0, -1, ...) via the exact
    Lavrik incomplete-Gamma formula:
        L(s) = (2*pi/sqrt(N))^s / Gamma(s) * sum_n c_n [ x_n^{-s} Gamma(s, x_n) + x_n^{-(1-s)} Gamma(1-s, x_n) ].
    """
    c_const = 2.0 * math.pi / math.sqrt(float(N_b))
    lam_s = np.sum(
        nz_c * ((x_arr ** (-s)) * upper_gammainc_vec(s, x_arr)
                + (x_arr ** (-(1.0 - s))) * upper_gammainc_vec(1.0 - s, x_arr))
    )
    # Divide by Gamma(s) * (sqrt(N)/(2*pi))^s  <=>  multiply by (c_const^s) / Gamma(s)
    log_pref = s * math.log(c_const) - loggamma(s)
    return complex(lam_s * np.exp(log_pref))


def argument_principle_zero_count(b: int, T: float, sigma_right: float = 2.0,
                                  x_cutoff: float = 36.0,
                                  prepped=None) -> dict:
    """
    Independent argument-principle zero count of L_{3,b}(s) in the critical strip
    0 < Re(s) < 1, 0 < Im(s) < T (assuming no zero on Im(s) = T).

    By symmetry and the functional equation Lambda(1-s) = Lambda(s), the exact count is:
        N(T) = N_RvM(T) + (1/pi) * Delta arg L_{3,b}(s)
    tracked continuously along [sigma_right -> sigma_right + iT -> 1/2 + iT].
    Returns the continuous S(T) = (1/pi) Delta arg L(s), the rounded integer count
    N_arg(T), and the distance to the nearest integer (diagnostic for contour step safety).
    """
    if prepped is None:
        N_b, _, _, nz_n, nz_c, x_arr = _prepare_afe_arrays(b, x_cutoff=x_cutoff)
    else:
        N_b, _, _, nz_n, nz_c, x_arr = prepped

    # Step 1: Vertical segment s = sigma_right + i*t, t in [0, T]
    # At sigma_right = 2.0, the Dirichlet series sum c_n n^{-s} converges rapidly and
    # L(2 + it) stays well away from 0, so tracking arg L(2 + it) is fast and smooth.
    n_vert = max(40, int(math.ceil(T * 8.0)))
    t_vert = np.linspace(0.0, T, n_vert)
    # Vectorized Dirichlet series on sigma_right = 2.0 (truncated at max_n >= 40; tail < 1e-4 for phase)
    n_ds = min(len(nz_n), 4000)
    w_sig = nz_c[:n_ds] * (nz_n[:n_ds] ** (-sigma_right))
    log_n = np.log(nz_n[:n_ds])
    L_vert = np.exp(-1j * np.outer(t_vert, log_n)) @ w_sig
    ang_vert = np.unwrap(np.angle(L_vert))
    d_ang_vert = float(ang_vert[-1] - ang_vert[0])

    # Step 2: Horizontal segment s = sigma + i*T, sigma from sigma_right down to 0.5
    # Track arg L(sigma + iT) using Lavrik AFE with adaptive subdivision if a phase jump > 0.35 rad.
    sig_pts = list(np.linspace(sigma_right, 0.5, 25))
    vals_h = [eval_L_via_lavrik(complex(sg, T), N_b, nz_c, x_arr) for sg in sig_pts]

    # Adaptive subdivision on any interval with |delta arg| > 0.35 rad (up to 4 refinement passes)
    for _ in range(4):
        new_s = [sig_pts[0]]
        new_v = [vals_h[0]]
        subdivided = False
        for k in range(len(sig_pts) - 1):
            da = abs(math.atan2(
                (vals_h[k + 1] / vals_h[k]).imag,
                (vals_h[k + 1] / vals_h[k]).real,
            )) if abs(vals_h[k]) > 1e-14 else math.pi
            if da > 0.35:
                sm = 0.5 * (sig_pts[k] + sig_pts[k + 1])
                new_s.append(sm)
                new_v.append(eval_L_via_lavrik(complex(sm, T), N_b, nz_c, x_arr))
                subdivided = True
            new_s.append(sig_pts[k + 1])
            new_v.append(vals_h[k + 1])
        sig_pts, vals_h = new_s, new_v
        if not subdivided:
            break

    ang_horiz = np.unwrap(np.angle(np.array(vals_h, dtype=np.complex128)))
    d_ang_horiz = float(ang_horiz[-1] - ang_horiz[0])

    S_T = (d_ang_vert + d_ang_horiz) / math.pi
    N_rvm = rvm_count_artin(T, 2, float(N_b), 1)
    N_cont = N_rvm + S_T
    N_int = int(round(N_cont))
    return {
        "T": float(T),
        "N_rvm": round(N_rvm, 4),
        "S_T": round(S_T, 4),
        "N_continuous": round(N_cont, 4),
        "N_arg_int": N_int,
        "dist_to_int": round(abs(N_cont - N_int), 4),
    }


def compute_cubic_afe_zeros(b: int, t_max: float = 12.0, dt: float = 0.04,
                            x_cutoff: float = 36.0, verify_count: bool = False):
    """
    Independently compute positive critical-line zeros of L_{3,b}(s) in (0, t_max]
    via the Lavrik incomplete-Gamma AFE, with adaptive local-extremum subdivision
    to prevent stepping over close pairs and optional argument-principle interval
    count verification.
    """
    prepped = _prepare_afe_arrays(b, x_cutoff=x_cutoff)
    N_b, rad_b, ftype, nz_n, nz_c, x_arr = prepped

    def Z_val(t_f: float) -> float:
        s = 0.5 + 1j * t_f
        g_abs = abs(scipy_gamma(s))
        terms = nz_c * (x_arr ** (-s)) * upper_gammainc_vec(s, x_arr)
        return float(2.0 * np.sum(terms.real) / g_abs)

    t_grid = np.arange(0.0, t_max + 0.5 * dt, dt)
    vals = np.array([Z_val(float(t)) for t in t_grid], dtype=np.float64)

    # Adaptive local-extremum subdivision: if Z(t) bends toward 0 without changing sign
    # (same sign on i-1, i, i+1, and |Z(i)| < min(|Z(i-1)|, |Z(i+1)|)), subdivide [t[i-1], t[i+1]]
    # to catch any close pair that dt stepped over.
    brackets = []
    for i in range(len(t_grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if v0 == 0.0 and t_grid[i] > 1e-6:
            brackets.append((float(t_grid[i]), float(t_grid[i])))
        elif v0 * v1 < 0.0:
            brackets.append((float(t_grid[i]), float(t_grid[i + 1])))

    # Check interior near-zero dips of same sign
    for i in range(1, len(t_grid) - 1):
        vm, v0, vp = vals[i - 1], vals[i], vals[i + 1]
        if vm * v0 > 0.0 and v0 * vp > 0.0 and abs(v0) < abs(vm) and abs(v0) < abs(vp):
            # Potential close pair inside [t_grid[i-1], t_grid[i+1]] -> probe 12 subpoints
            sub_t = np.linspace(float(t_grid[i - 1]), float(t_grid[i + 1]), 13)
            sub_v = [Z_val(float(st)) for st in sub_t]
            for j in range(len(sub_t) - 1):
                if sub_v[j] * sub_v[j + 1] < 0.0:
                    brackets.append((float(sub_t[j]), float(sub_t[j + 1])))

    brackets.sort()
    zeros = []
    max_res = 0.0
    for a, b_hi in brackets:
        if a == b_hi:
            root = a
        else:
            root = brentq(Z_val, a, b_hi, xtol=1e-12, rtol=1e-12)
        if not zeros or abs(root - zeros[-1]) > 1e-7:
            zeros.append(float(root))
            max_res = max(max_res, abs(Z_val(root)))

    out = {
        "b": int(b),
        "N_b": int(N_b),
        "type": int(ftype),
        "n_terms_used": int(len(nz_n)),
        "t_max": float(t_max),
        "zeros": zeros,
        "n_zeros_found": len(zeros),
        "n_rvm_expected": round(rvm_count_artin(t_max, 2, float(N_b), 1), 3),
        "Z_at_0": float(vals[0]),
        "max_residual": float(max_res),
    }

    if verify_count:
        # Pick T_check slightly offset from any found zero to keep the top contour clean
        T_chk = float(t_max)
        if any(abs(z - T_chk) < 0.04 for z in zeros):
            T_chk -= 0.07
        ap = argument_principle_zero_count(b, T_chk, prepped=prepped)
        n_found_below = sum(1 for z in zeros if z < T_chk)
        ap["n_found_below_T"] = n_found_below
        ap["count_matches_arg_principle"] = (n_found_below == ap["N_arg_int"])
        out["arg_principle_check"] = ap

    return out


def _self_test():
    import time
    import mpmath as mp

    s_test = 0.5 + 14.3j
    xs = np.array([0.05, 0.5, 1.9, 2.1, 5.0, 15.0, 35.0])
    v_fast = upper_gammainc_vec(s_test, xs)
    mp.mp.dps = 30
    v_mp = np.array([complex(mp.gammainc(s_test, float(x))) for x in xs])
    rel_err = np.max(np.abs(v_fast - v_mp) / np.maximum(np.abs(v_mp), 1e-30))
    print(f"[Self-test 1] upper_gammainc_vec vs mpmath max rel error: {rel_err:.2e}")
    assert rel_err < 1e-12

    t0 = time.time()
    for b in (2, 6, 12, 10, 19, 165):
        r = compute_cubic_afe_zeros(b, t_max=15.0, verify_count=True)
        ap = r["arg_principle_check"]
        print(f"  b={b:3d} (Type {r['type']}, N={r['N_b']:7d}): found={ap['n_found_below_T']:2d}, "
              f"N_arg={ap['N_arg_int']:2d} (N_cont={ap['N_continuous']:6.3f}, dist={ap['dist_to_int']:.4f}, "
              f"match={ap['count_matches_arg_principle']}) | first 3={[round(z, 5) for z in r['zeros'][:3]]}")
        assert ap["count_matches_arg_principle"], f"Arg-principle count mismatch on b={b}: {ap}"
    print(f"[Self-test 2] Done in {time.time() - t0:.2f}s (all argument-principle interval counts exact!).")


if __name__ == "__main__":
    _self_test()
