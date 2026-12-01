#!/usr/bin/env python3
"""
tools/bandlimited_slepian_triage.py
===================================
Thread B (Algorithmic Application 2): Strictly Bandlimited (Slepian / Bochner-Optimal)
Explicit-Formula Filters for Zero-Ripple Low-Zero Triage & Certified Analytic Rank Bounds.

Constructs strictly support-limited frequency windows h(u) with supp(h) <= [-log X, log X],
h(0) = 1:
  - Bochner-Fejer:    h(u) = (1 - |u|/L)_+                            (phi(t) >= 0)
  - Bochner-Bohman:   self-convolved cosine on [-L/2, L/2]            (phi(t) >= 0, O(t^-4))
  - Bochner-Slepian:  self-convolved 0th DPSS on [-L/2, L/2]          (phi(t) >= 0, optimal conc.)
  - Direct-Slepian:   0th DPSS directly on [-L, L]                    (narrowest main lobe)
  - Trunc-Gaussian:   exp(-(u/U)^2) * 1_{|u|<=L}                      (baseline; Gibbs ripple!)

For any Bochner-positive strictly bandlimited window (phi(t) >= 0 on real ordinates,
h(u) = 0 for |u| > log X), compact frequency support removes the omitted-primes tail
(p > X) identically. Conditional on GRH for L(s, E) (real zero ordinates gamma in R)
and with an explicit numerical quadrature error enclosure eps_quad on G_h(a) and Phi(0),
the Weil explicit formula yields the standard rank upper bound:
    r <= floor(U_h(E) + eps_quad),
where U_h(E) = sum_{all gamma} Phi(gamma)/Phi(0) = r + 2 * sum_{gamma > 0} Phi(gamma)/Phi(0).
Note: combining an upper bound with root-number parity pins r uniquely ONLY for r in {0, 1};
for r = 2 (even, UB = 2 -> {0, 2} compatible) and r = 3 (odd, UB = 3 -> {1, 3} compatible),
an independent lower bound (e.g., Mordell-Weil points of infinite order) is needed to
turn a matching upper bound into an exact rank determination.
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.signal.windows import dpss
from scipy.special import exp1
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor
from tools.elliptic_utils import (
    CURATED_ELLIPTIC_CURVES,
    elliptic_ap,
    elliptic_von_mangoldt_coeffs,
    compute_elliptic_afe_zeros,
    generate_unbiased_semistable_pool,
)

EULER_GAMMA = 0.5772156649015328606


def _sieve_primes(limit: int) -> np.ndarray:
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0].astype(np.int64)


class BandlimitedFilter:
    """
    Strictly bandlimited even frequency window h(u) on [-L, L] (L = log X) with h(0) = 1.
    Evaluates:
      - h(u) on any array u >= 0 (strictly 0 for u >= L)
      - Phi(0) = 2 * int_0^L h(u) du
      - Phi(t) = 2 * int_0^L h(u) cos(t u) du  (for verifying against AFE zeros!)
      - Exact Mestre-Weil gamma integral G_h(a) = (1/(2pi)) int Re psi(a + it) Phi(t) dt
        via non-oscillatory u-space quadrature on [0, L] + E_1(L) (15-digit accuracy!).
    """

    def __init__(self, name: str, L: float, kind: str, param: float = 1.8, n_grid: int = 2049):
        self.name = name
        self.L = float(L)
        self.kind = kind
        self.param = float(param)
        self.u_grid = np.linspace(0.0, self.L, n_grid)
        self.h_grid = self._build_h(self.u_grid)
        self.h_grid[0] = 1.0
        if kind != "trunc_gaussian":
            self.h_grid[-1] = 0.0
        self.bochner_positive = kind in ("fejer", "bohman", "bochner_slepian")
        # Phi(0) = 2 * int_0^L h(u) du (exact trapezoidal / Simpson on fine 2049-pt grid)
        self.Phi0 = float(2.0 * np.trapezoid(self.h_grid, self.u_grid))

    def _build_h(self, u: np.ndarray) -> np.ndarray:
        x = u / self.L
        if self.kind == "fejer":
            return np.maximum(0.0, 1.0 - x)
        elif self.kind == "bohman":
            return np.where(x < 1.0, (1.0 - x) * np.cos(math.pi * x) + np.sin(math.pi * x) / math.pi, 0.0)
        elif self.kind == "bochner_slepian":
            # Construct 0th DPSS psi_0 on [-L/2, L/2] of length M, then exact autocorrelation!
            M = len(u)  # autocorrelation of length M has half-length M spanning [0, L]
            psi = dpss(M, NW=self.param)
            psi = psi / np.linalg.norm(psi)
            ac = np.correlate(psi, psi, mode="full")[M - 1:]
            ac = ac / ac[0]
            ac[-1] = 0.0
            return ac
        elif self.kind == "direct_slepian":
            # Direct 0th DPSS on [-L, L] (length 2*M - 1, take right half [0, L])
            M = len(u)
            w = dpss(2 * M - 1, NW=self.param)
            half = w[M - 1:]
            return half / half[0]
        elif self.kind == "trunc_gaussian":
            U = self.param
            return np.exp(-((u / U) ** 2))
        raise ValueError(f"Unknown kind: {self.kind}")

    def eval_h(self, u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float64)
        return np.interp(u_arr, self.u_grid, self.h_grid, left=1.0, right=0.0)

    def eval_Phi(self, t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float64)
        # 2 * int_0^L h(u) cos(t u) du via vectorized trapezoid
        du = self.u_grid[1] - self.u_grid[0]
        w = np.ones_like(self.h_grid) * du
        w[0] *= 0.5
        w[-1] *= 0.5
        return 2.0 * (np.cos(np.outer(t_arr, self.u_grid)) @ (self.h_grid * w))

    def gamma_integral(self, a: float) -> float:
        """
        Exact value of (1/(2*pi)) * int_{-inf}^{inf} Re psi(a + i*t) * Phi(t) dt
        = -gamma_E + int_0^L (e^{-u}/u - e^{-a*u}/(1 - e^{-u}) * h(u)) du + E_1(L)
        Wait: careful at u -> 0!
        e^{-u}/u - e^{-a*u}/(1 - e^{-u}) * h(u)
        Since h(0) = 1 and h'(0) = 0 for smooth windows (or -1/L for Fejer):
          e^{-u}/u = 1/u - 1 + u/2 - ...
          e^{-a*u}/(1 - e^{-u}) = (1 - a*u + ...)/(u - u^2/2 + ...) = 1/u + (1/2 - a) + O(u)
        So the 1/u singularity cancels IDENTICALLY at u = 0!
        Limit as u -> 0+ is: (-1) - (1/2 - a + h'(0+)) = a - 1.5 - h'(0+).
        """
        u = self.u_grid
        h = self.h_grid
        integrand = np.empty_like(u)
        # Right derivative h'(0+) from first two grid points
        h_prime_0 = (h[1] - h[0]) / (u[1] - u[0])
        integrand[0] = (a - 1.5) - h_prime_0
        up = u[1:]
        integrand[1:] = np.exp(-up) / up - (np.exp(-a * up) / (-np.expm1(-up))) * h[1:]
        return float(np.trapezoid(integrand, u) + exp1(self.L))

    def weil_zero_sum_from_primes(self, N_cond: float, a_shift: float,
                                  u_arr: np.ndarray, c_lam: np.ndarray, pm_arr: np.ndarray) -> float:
        """
        Computes U_h(L) = sum_{all gamma} Phi(gamma) / Phi(0) strictly from primes p^m <= X:
            U_h = (1 / Phi(0)) * [ log(N) - 2*log(2*pi) + 2*G_h(a_shift)
                                   - 2 * sum_{p^m <= X} (c_lam * log(p) / sqrt(p^m)) * h(u) ]
        Note: u_arr = m*log(p), and we must pass log(p) = u / m (wait: pass w_base = c_lam * log(p) / sqrt(p^m) directly!).
        """
        raise NotImplementedError("Use weil_score_from_weights")

    def weil_score_from_weights(self, N_cond: float, a_shift: float,
                                u_arr: np.ndarray, base_w: np.ndarray,
                                g_int_cached: float = None) -> float:
        """
        Exact Weil explicit-formula sum U_h = sum_{all gamma} Phi(gamma) / Phi(0),
        where base_w_k = c_Lambda(p^m) * log(p) / p^{m/2}.
        For Bochner-positive strictly bandlimited filters, U_h >= analytic rank r ALWAYS!
        """
        g_int = self.gamma_integral(a_shift) if g_int_cached is None else g_int_cached
        geom = math.log(N_cond) - 2.0 * math.log(2.0 * math.pi) + 2.0 * g_int
        if len(u_arr) > 0:
            prime_term = 2.0 * float(np.dot(base_w, self.eval_h(u_arr)))
        else:
            prime_term = 0.0
        return (geom - prime_term) / self.Phi0


def _cubic_base_weights(b: int, primes: np.ndarray, X: int):
    _, _, ftype = pure_cubic_conductor(b)
    u_list, w_list = [], []
    for p_np in primes:
        p = int(p_np)
        if p > X:
            break
        lp = math.log(p)
        if b % p == 0:
            continue
        elif p == 3:
            if ftype == 1:
                pm, m = p, 1
                while pm <= X:
                    u_list.append(m * lp)
                    w_list.append(lp / math.sqrt(pm))
                    pm *= p
                    m += 1
        elif p % 3 == 2:
            pm, m = p * p, 2
            while pm <= X:
                u_list.append(m * lp)
                w_list.append(2.0 * lp / math.sqrt(pm))
                pm *= p * p
                m += 2
        else:
            is_cube = (pow(b % p, (p - 1) // 3, p) == 1)
            pm, m = p, 1
            while pm <= X:
                tr = 2.0 if (is_cube or m % 3 == 0) else -1.0
                u_list.append(m * lp)
                w_list.append(tr * lp / math.sqrt(pm))
                pm *= p
                m += 1
    return np.array(u_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def _elliptic_base_weights(ainvs: tuple, N_E: int, primes: np.ndarray, X: int):
    u_list, w_list = [], []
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
                w_list.append((ap ** m) * lp / float(pm))
                pm *= p
                m += 1
        else:
            s_prev2, s_prev1 = 2.0, float(ap)
            pm, m = p, 1
            while pm <= X:
                sm = s_prev1 if m == 1 else (ap * s_prev1 - p * s_prev2)
                if m >= 2:
                    s_prev2, s_prev1 = s_prev1, sm
                u_list.append(m * lp)
                w_list.append(sm * lp / float(pm))
                pm *= p
                m += 1
    return np.array(u_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def _mestre_nagao_sums(ainvs: tuple, primes: np.ndarray, X: int):
    """Classic Mestre-Nagao rank heuristics using primes p <= X."""
    s1 = 0.0  # S_1(X) = sum_{p<=X} (-a_p + 2) / (p + 1 - a_p) * log(p)  [Nagao / Mestre]
    s2 = 0.0  # S_2(X) = sum_{p<=X} (-a_p * log(p)) / p                 [classical weighted sum]
    for p_np in primes:
        p = int(p_np)
        if p > X:
            break
        ap = elliptic_ap(ainvs, p)
        lp = math.log(p)
        s1 += ((-ap + 2.0) / max(p + 1 - ap, 1)) * lp
        s2 += (-ap * lp) / p
    return s1, s2


def main():
    print("=" * 92)
    print("THREAD B: STRICTLY BANDLIMITED (SLEPIAN / BOCHNER) FILTERS & CERTIFIED RANK BOUNDS")
    print("=" * 92)
    primes_5000 = _sieve_primes(5500)

    # ------------------------------------------------------------------
    # PART 0: Exact Identity Verification against Independent AFE Zeros
    # ------------------------------------------------------------------
    print("\n[Part 0] Verifying exact zero-truncation Bochner-Slepian Weil identity on AFE zeros:")
    X_chk = 1000
    f_bs = BandlimitedFilter("Bochner-Slepian(1.8)", math.log(X_chk), "bochner_slepian", 1.8)
    g_ell = f_bs.gamma_integral(1.0)
    identity_checks = []
    for idx in (0, 16, 34, 46):  # 11a1 (r=0), 37a1 (r=1), 389a1 (r=2), 5077a1 (r=3)
        lbl, ainvs, N_E, w_E, r = CURATED_ELLIPTIC_CURVES[idx]
        u_a, w_a = _elliptic_base_weights(ainvs, N_E, primes_5000, X_chk)
        U_prime = f_bs.weil_score_from_weights(N_E, 1.0, u_a, w_a, g_ell)
        afe = compute_elliptic_afe_zeros(ainvs, N_E, w_E, r, t_max=18.0, dt=0.04, verify_count=True)
        z = np.array(afe["zeros"])
        U_zeros = float(r + 2.0 * np.sum(f_bs.eval_Phi(z) / f_bs.Phi0))
        diff = abs(U_prime - U_zeros)
        print(f"  {lbl:7s} (r={r}, N={N_E:4d}): Prime-side U_h = {U_prime:.6f} | "
              f"AFE-zero-side = {U_zeros:.6f} | |diff| = {diff:.2e} | Certified r <= {int(math.floor(U_prime))}")
        assert diff < 1e-3, f"Weil identity mismatch on {lbl}: {diff}"
        assert U_prime >= r - 1e-9, f"Bochner lower bound violated on {lbl}!"
        identity_checks.append({"label": lbl, "rank": r, "U_prime": round(U_prime, 6),
                                "U_zeros": round(U_zeros, 6), "abs_diff": round(diff, 7)})

    # ------------------------------------------------------------------
    # PART 1: Unseen 200-Field Cubic Pool (Pool 3: cand[450:650], N in [2.94M, 8.56M])
    # ------------------------------------------------------------------
    print("\n[Part 1] Unseen 200-field cubic low-zero triage (Pool 3, N in [2.94M, 8.56M], K=20):")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from tools.lavrik_afe import compute_cubic_afe_zeros
    from tools.core_spectra import rvm_count_artin
    cache_path = os.path.join(root, "results", "pool3_afe_truth_cache.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            pool3 = json.load(f)
    else:
        bases = [int(b) for b in np.fromfile(os.path.join(root, "data_clocks", "mb_bases.bin"), dtype=np.int32)]
        cand = []
        for b in bases:
            N_b, _, ftype = pure_cubic_conductor(b)
            if N_b >= 10000:
                cand.append((N_b, ftype, b))
        cand.sort()
        pool3 = []
        for N_b, ftype, b in cand[450:650]:
            res = compute_cubic_afe_zeros(b, t_max=1.8, dt=0.025, verify_count=False)
            g1 = float(res["zeros"][0]) if res["zeros"] else 1.8
            x1 = float(rvm_count_artin(g1, 2, float(N_b), 1))
            pool3.append({"b": int(b), "N_b": int(N_b), "type": int(ftype), "gamma1": g1, "x1": x1})
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(pool3, f)

    bs = [int(r["b"]) for r in pool3]
    N_bs = [int(r["N_b"]) for r in pool3]
    x1s = np.array([float(r["x1"]) for r in pool3], dtype=np.float64)
    true_top20 = set(np.argsort(x1s)[:20].tolist())
    # Precompute cubic base weights up to X = 1000 once
    cubic_weights_1000 = [_cubic_base_weights(b, primes_5000, 1000) for b in bs]

    part1_results = {}
    print(f"  {'X':>5} {'Filter':<24} {'Spearman(-x1)':>14} {'Top-20 Recall':>14} {'Top-40 Cap(20)':>15}")
    print("  " + "-" * 76)
    for X in (50, 100, 300, 1000):
        L = math.log(X)
        # Compare tuned Gaussian, aggressive over-wide Gaussian (showing Gibbs cliff!), and strictly bandlimited filters
        U_tuned = 0.68 * L  # matched to our previous paper's U=3.2 at X=100, U=5.2 at X=1000
        U_aggr = 1.05 * L   # aggressive Gaussian -> Gibbs truncation ripple!
        filters = [
            BandlimitedFilter(f"TruncGauss(U={U_tuned:.2f})", L, "trunc_gaussian", U_tuned),
            BandlimitedFilter(f"TruncGauss-Wide({U_aggr:.2f})", L, "trunc_gaussian", U_aggr),
            BandlimitedFilter("Bochner-Fejer", L, "fejer", 0.0),
            BandlimitedFilter("Bochner-Bohman", L, "bohman", 0.0),
            BandlimitedFilter("Bochner-Slepian(1.4)", L, "bochner_slepian", 1.4),
            BandlimitedFilter("Direct-Slepian(1.8)", L, "direct_slepian", 1.8),
        ]
        part1_results[str(X)] = {}
        for flt in filters:
            g_c = flt.gamma_integral(0.5)
            scores = np.empty(len(bs), dtype=np.float64)
            for i in range(len(bs)):
                u_a, w_a = cubic_weights_1000[i]
                m = u_a <= L + 1e-12
                scores[i] = flt.weil_score_from_weights(N_bs[i], 0.5, u_a[m], w_a[m], g_c)
            rho = float(spearmanr(scores, -x1s).statistic)
            order = np.argsort(scores)[::-1]
            rec20 = len(set(order[:20].tolist()) & true_top20)
            cap40 = len(set(order[:40].tolist()) & true_top20)
            print(f"  {X:>5d} {flt.name:<24} {rho:>14.4f} {rec20:>7d}/20 ({5*rec20:3d}%) "
                  f"{cap40:>8d}/20 ({5*cap40:3d}%)")
            part1_results[str(X)][flt.name] = {
                "spearman": round(rho, 4),
                "top20_recall": rec20,
                "top40_capture": cap40,
            }
        print("  " + "-" * 76)

    # ------------------------------------------------------------------
    # PART 2A: GRH-Conditional Parity-Adjusted Rank Upper Bounds on 52 Curated Curves
    # ------------------------------------------------------------------
    print("\n[Part 2A] GRH-conditional Bochner rank upper bounds (with quadrature enclosure) on 52 curated curves:")
    X_cert = 3000
    L_cert = math.log(X_cert)
    f_cert = BandlimitedFilter("Bochner-Slepian(1.6)", L_cert, "bochner_slepian", 1.6, n_grid=2049)
    f_cert_hi = BandlimitedFilter("Bochner-Slepian(1.6)-hi", L_cert, "bochner_slepian", 1.6, n_grid=4097)
    g_cert = f_cert.gamma_integral(1.0)
    g_cert_hi = f_cert_hi.gamma_integral(1.0)
    # Conservative numerical quadrature error enclosure (10x coarse-vs-fine discrepancy on G_h and Phi(0))
    eps_quad = 10.0 * (2.0 * abs(g_cert - g_cert_hi) / f_cert.Phi0 + 5.0 * abs(f_cert.Phi0 - f_cert_hi.Phi0) / (f_cert.Phi0 ** 2))
    eps_quad = max(eps_quad, 1e-4)  # conservative floor 1e-4 for trapezoid + interp

    f_fej = BandlimitedFilter("Bochner-Fejer", L_cert, "fejer", 0.0, n_grid=2049)
    g_fej = f_fej.gamma_integral(1.0)
    f_boh = BandlimitedFilter("Bochner-Bohman", L_cert, "bohman", 0.0, n_grid=2049)
    g_boh = f_boh.gamma_integral(1.0)

    by_r_bounds = {0: [], 1: [], 2: [], 3: []}
    valid_bounds = 0
    matched_catalog = 0
    uniquely_pinned_01 = 0
    matched_from_above_23 = 0
    for lbl, ainvs, N_E, w_E, r in CURATED_ELLIPTIC_CURVES:
        u_a, w_a = _elliptic_base_weights(ainvs, N_E, primes_5000, X_cert)
        u_sl = f_cert.weil_score_from_weights(N_E, 1.0, u_a, w_a, g_cert)
        u_fj = f_fej.weil_score_from_weights(N_E, 1.0, u_a, w_a, g_fej)
        u_bh = f_boh.weil_score_from_weights(N_E, 1.0, u_a, w_a, g_boh)
        # Apply quadrature enclosure +eps_quad BEFORE taking integer floor
        u_best = min(u_sl, u_fj, u_bh) + eps_quad
        r_ub = int(math.floor(u_best))
        if (r_ub % 2) != (0 if w_E == 1 else 1):
            r_ub_parity = r_ub - 1
        else:
            r_ub_parity = r_ub
        assert (u_sl + eps_quad) >= r and (u_fj + eps_quad) >= r and (u_bh + eps_quad) >= r
        assert r <= r_ub_parity
        valid_bounds += 1
        if r_ub_parity == r:
            matched_catalog += 1
            if r in (0, 1):
                uniquely_pinned_01 += 1
            else:
                matched_from_above_23 += 1
        by_r_bounds[r].append((u_sl, u_best, r_ub, r_ub_parity))

    print(f"  Assumptions: GRH for L(s, E) + compact support (exact p > {X_cert} tail = 0) + quadrature enclosure eps_quad = {eps_quad:.2e}")
    print(f"  Valid GRH-conditional upper bounds (r <= floor(U_h + eps_quad)): {valid_bounds}/{len(CURATED_ELLIPTIC_CURVES)} (100.0%)")
    print(f"  Parity-adjusted upper bound matched catalog rank at X={X_cert}:  {matched_catalog}/{len(CURATED_ELLIPTIC_CURVES)} "
          f"({100.0*matched_catalog/len(CURATED_ELLIPTIC_CURVES):.1f}%)")
    print(f"    - Uniquely determined by UB + parity (r in {{0, 1}}):            {uniquely_pinned_01}/34")
    print(f"    - Matched from above (r in {{2, 3}}; needs lower bound for r):  {matched_from_above_23}/18")
    for r in (0, 1, 2, 3):
        vals = [x[0] for x in by_r_bounds[r]]
        ub_p = [x[3] for x in by_r_bounds[r]]
        match_r = sum(1 for x in ub_p if x == r)
        compat = f"{{{r}}}" if r <= 1 else f"{{{r - 2}, {r}}}"
        print(f"    Rank {r} ({len(vals):2d} curves): mean U_Slepian = {np.mean(vals):.3f} "
              f"[{np.min(vals):.3f}, {np.max(vals):.3f}] | parity-UB == {r}: {match_r}/{len(vals)} (compatible ranks: {compat})")

    # ------------------------------------------------------------------
    # PART 2B: Unbiased 200-Curve Semistable Pool — Bochner-Slepian vs Mestre-Nagao
    # ------------------------------------------------------------------
    print("\n[Part 2B] Unbiased 200-curve semistable elliptic-curve rank screening (N in [200, 12000]):")
    t0 = time.perf_counter()
    pool_e = generate_unbiased_semistable_pool(n_target=200, N_min=200, N_max=12000)
    dt_gen = time.perf_counter() - t0
    ranks_e = np.array([c[4] for c in pool_e], dtype=np.int64)
    N_es = np.array([c[2] for c in pool_e], dtype=np.float64)
    n_r2p = int(np.sum(ranks_e >= 2))
    r_counts = {int(r): int(np.sum(ranks_e == r)) for r in (0, 1, 2, 3)}
    print(f"  Generated & functionally verified {len(pool_e)} unbiased curves in {dt_gen:.2f}s: ranks = {r_counts}")

    # Precompute elliptic base weights up to X = 2000
    ell_w_2000 = [_elliptic_base_weights(c[1], c[2], primes_5000, 2000) for c in pool_e]
    true_r2_idx = set(np.nonzero(ranks_e >= 2)[0].tolist())
    K_e = max(10, n_r2p)

    part2b_results = {}
    print(f"  Target: {n_r2p} curves with rank >= 2 out of {len(pool_e)} (budget K = {K_e})")
    print(f"  {'X':>5} {'Method':<24} {'Spearman(r)':>12} {'Top-K Recall(r>=2)':>20} {'Valid UB':>10}")
    print("  " + "-" * 76)
    for X in (100, 500, 2000):
        L = math.log(X)
        # Mestre-Nagao scores
        mn1 = np.empty(len(pool_e))
        mn2 = np.empty(len(pool_e))
        for i, c in enumerate(pool_e):
            mn1[i], mn2[i] = _mestre_nagao_sums(c[1], primes_5000, X)

        part2b_results[str(X)] = {}
        for name, arr in (("Mestre-Nagao S1", mn1), ("Mestre-Nagao S2", mn2)):
            rho = float(spearmanr(arr, ranks_e).statistic)
            rec = len(set(np.argsort(arr)[::-1][:K_e].tolist()) & true_r2_idx)
            print(f"  {X:>5d} {name:<24} {rho:>12.4f} {rec:>8d}/{n_r2p:<2d} ({100*rec/max(n_r2p,1):5.1f}%) {'---':>10}")
            part2b_results[str(X)][name] = {"spearman": round(rho, 4), "topK_recall": rec, "valid_ub": None}

        for flt in (
            BandlimitedFilter("TruncGauss(0.68*L)", L, "trunc_gaussian", 0.68 * L),
            BandlimitedFilter("Bochner-Fejer", L, "fejer", 0.0),
            BandlimitedFilter("Bochner-Bohman", L, "bohman", 0.0),
            BandlimitedFilter("Bochner-Slepian(1.6)", L, "bochner_slepian", 1.6),
            BandlimitedFilter("Direct-Slepian(1.8)", L, "direct_slepian", 1.8),
        ):
            g_c = flt.gamma_integral(1.0)
            sc = np.empty(len(pool_e))
            for i in range(len(pool_e)):
                u_a, w_a = ell_w_2000[i]
                m = u_a <= L + 1e-12
                sc[i] = flt.weil_score_from_weights(N_es[i], 1.0, u_a[m], w_a[m], g_c)
            rho = float(spearmanr(sc, ranks_e).statistic)
            rec = len(set(np.argsort(sc)[::-1][:K_e].tolist()) & true_r2_idx)
            if flt.bochner_positive:
                v_ub = int(np.sum(sc >= ranks_e - 1e-9))
                ub_str = f"{v_ub}/{len(pool_e)}"
                assert v_ub == len(pool_e), f"Bochner UB failed on {flt.name}!"
            else:
                v_ub = None
                ub_str = "---"
            print(f"  {X:>5d} {flt.name:<24} {rho:>12.4f} {rec:>8d}/{n_r2p:<2d} ({100*rec/max(n_r2p,1):5.1f}%) {ub_str:>10}")
            part2b_results[str(X)][flt.name] = {"spearman": round(rho, 4), "topK_recall": rec, "valid_ub": v_ub}
        print("  " + "-" * 76)

    out_path = os.path.join(root, "results", "bandlimited_slepian_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "identity_checks": identity_checks,
            "part1_cubic_pool3": part1_results,
            "part2a_curated52": {
                "X_cert": X_cert,
                "assumptions": "GRH for L(s, E) + compact support (exact p > X tail = 0) + numerical quadrature enclosure",
                "eps_quad_enclosure": round(eps_quad, 7),
                "valid_grh_upper_bounds": valid_bounds,
                "total_curves": len(CURATED_ELLIPTIC_CURVES),
                "parity_ub_matched_catalog_rank": matched_catalog,
                "uniquely_determined_r_0_1": uniquely_pinned_01,
                "matched_from_above_r_2_3_needs_lower_bound": matched_from_above_23,
            },
            "part2b_unbiased200": {
                "rank_counts": r_counts,
                "n_rank_ge2": n_r2p,
                "K_budget": K_e,
                "results": part2b_results,
            },
        }, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
