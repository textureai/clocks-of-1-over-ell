#!/usr/bin/env python3
"""
tools/elliptic_lattice_inversion.py
===================================
Thread D (Algorithmic Application 4): Integer-Lattice Compressed Sensing from
Elliptic-Curve Zeros to Integer Frobenius Traces a_p with Nonlinear p^2 Harmonic Coupling.

Given ONLY an elliptic curve's independent Lavrik AFE zeros in (0, T] (plus conductor N_E
and central rank r, with ZERO prime data), computes the exact zero-truncation-free dual
prime-power spectrum Y(u) via a strictly support-limited Hann/Blackman window w_T(t) on [-T, T]:

    Y(u) = sum_{p^m} c_Lambda(p^m) * K(u; p^m)
         = w_hat_T(u)*(log N_E - 2 log 2pi)
           + (1/pi) int_{-T}^T Re psi(1 + it) w_T(t) cos(t u) dt
           - (r * w_T(0) + 2 * sum_{0 < gamma <= T} w_T(gamma) cos(gamma u))

and benchmarks FOUR progressive decoders across 20 argument-principle-certified elliptic
curves (ranks 0, 1, 2) and heights T in {16, 24, 32, 42} for exact recovery of the
integer Frobenius traces a_p in Z cap [-floor(2*sqrt(p)), +floor(2*sqrt(p))] (p <= 37):

  1. Linear Matched Filter + Hasse Rounding (naive single-prime projection)
  2. Joint Linear Deconvolution + Hasse Rounding (multi-prime LS, no lattice, no p^2)
  3. Discrete Integer-Lattice Descent + Pairwise Search (linear m=1 only, no p^2 coupling)
  4. Full Nonlinear Integer-Lattice Decoder WITH Exact p^m Harmonic Coupling
     (jointly enforces c_Lambda(p^2) = a_p^2 - 2p at 2*log(p), c_Lambda(p^3) = a_p(a_p^2 - 3p),
      and Sato-Tate mean background for higher unmodeled squares q^2)

Cleanly ablates the gain from multi-prime deconvolution, discrete lattice search,
and nonlinear p^2 harmonic coupling!
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.special import digamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.elliptic_utils import (
    CURATED_ELLIPTIC_CURVES,
    elliptic_ap,
    compute_elliptic_afe_zeros,
)


def _sieve_primes(limit: int) -> np.ndarray:
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0].astype(np.int64)


class DualWindowT:
    """
    Strictly support-limited smooth window w_T(t) on [-T, T] (Hann: cos^2(pi*t/(2T))
    or Blackman-Harris) with exact analytical/quadrature Fourier transform
        w_hat_T(u) = (1/pi) * int_0^T w_T(t) cos(t u) dt
    and exact Weil dual gamma integral
        G_dual(u) = (1/pi) * int_{-T}^T Re psi(1 + it) w_T(t) cos(t u) dt.
    """

    def __init__(self, T: float, n_quad: int = 2001):
        self.T = float(T)
        self.t_q = np.linspace(0.0, self.T, n_quad)
        dt = self.t_q[1] - self.t_q[0]
        # Hann window w_T(t) = 0.5 * (1 + cos(pi * t / T)) = cos^2(pi*t/(2*T))
        # Fast O(u^-3) sidelobe decay + sharp main lobe width ~ 2*pi/T
        self.w_q = 0.5 * (1.0 + np.cos(math.pi * self.t_q / self.T))
        # Trapezoidal weights on [0, T]
        self.tw = np.full(n_quad, dt, dtype=np.float64)
        self.tw[0] *= 0.5
        self.tw[-1] *= 0.5
        self.psi_q = digamma(1.0 + 1j * self.t_q).real

    def w_hat(self, u: np.ndarray) -> np.ndarray:
        """Exact (1/pi) * int_0^T w_T(t) cos(t u) dt for array u."""
        u_arr = np.asarray(u, dtype=np.float64)
        # Closed form for Hann window:
        # int_0^T 0.5*(1 + cos(pi*t/T)) cos(u*t) dt = (T/2) * sinc(u*T/pi) / (1 - (u*T/pi)^2)
        # (Use stable series near u*T/pi = 1)
        x = u_arr * self.T / math.pi
        out = np.empty_like(x)
        near = np.abs(np.abs(x) - 1.0) < 1e-4
        ok = ~near
        if np.any(ok):
            xo = x[ok]
            # sinc in numpy is sin(pi*x)/(pi*x)
            out[ok] = (self.T / (2.0 * math.pi)) * np.sinc(xo) / (1.0 - xo * xo)
        if np.any(near):
            xn = np.abs(x[near])
            # Limit of sin(pi*x)/(pi*x*(1-x^2)) as x -> 1 is 1/2 -> (T/(2*pi)) * 0.5 = T/(4*pi)
            eps = xn - 1.0
            out[near] = (self.T / (4.0 * math.pi)) * (1.0 - 1.5 * eps)
        return out

    def eval_Y_from_zeros(self, u_grid: np.ndarray, N_E: int, rank: int, zeros: list) -> np.ndarray:
        """
        Exact zero-truncation-free dual prime-power signal Y(u) computed ONLY from zeros <= T:
            Y(u) = w_hat(u)*(log N_E - 2*log(2*pi))
                   + (2/pi) * int_0^T Re psi(1 + it) w_T(t) cos(t u) dt
                   - (r * w_T(0) + 2 * sum_{0 < gamma <= T} w_T(gamma) cos(gamma u))
        """
        # Note: int_{-T}^T Re psi(1+it) w_T(t) cos(tu) dt = 2 * int_0^T ... (even integrand!)
        cos_tu = np.cos(np.outer(u_grid, self.t_q))  # (n_u, n_quad)
        gamma_term = (2.0 / math.pi) * (cos_tu @ (self.psi_q * self.w_q * self.tw))
        geom_term = self.w_hat(u_grid) * (math.log(N_E) - 2.0 * math.log(2.0 * math.pi))

        z = np.array([g for g in zeros if 0.0 < g <= self.T], dtype=np.float64)
        zero_sum = np.full(len(u_grid), float(rank), dtype=np.float64)  # w_T(0) = 1.0
        if len(z) > 0:
            wz = 0.5 * (1.0 + np.cos(math.pi * z / self.T))
            zero_sum += 2.0 * (np.cos(np.outer(u_grid, z)) @ wz)
        return geom_term + gamma_term - zero_sum

    def kernel_atom(self, u_grid: np.ndarray, p: int, m: int) -> np.ndarray:
        """Exact kernel K(u; p^m) = (log p / p^m) * [w_hat(m*log p - u) + w_hat(m*log p + u)]."""
        u0 = m * math.log(p)
        return (math.log(p) / float(p ** m)) * (self.w_hat(u0 - u_grid) + self.w_hat(u0 + u_grid))


def _legal_ap_values(p: int, N_E: int) -> np.ndarray:
    """Exact legal integer lattice for a_p(E) given conductor N_E."""
    if N_E % p == 0:
        # Bad reduction: a_p in {-1, 0, +1} (additive = 0 if p^2 | N_E, multiplicative = +-1 if p || N_E)
        if N_E % (p * p) == 0:
            return np.array([0], dtype=np.int64)
        return np.array([-1, 1], dtype=np.int64)
    bound = int(math.floor(2.0 * math.sqrt(p)))
    return np.arange(-bound, bound + 1, dtype=np.int64)


def _prime_harmonic_contribution(win: DualWindowT, u_grid: np.ndarray, p: int, N_E: int,
                                 ap: int, max_pm: int, include_harmonics: bool) -> np.ndarray:
    """Exact contribution of prime p (and its powers p^m <= max_pm if include_harmonics=True)."""
    if not include_harmonics:
        return float(ap) * win.kernel_atom(u_grid, p, 1)
    out = np.zeros_like(u_grid)
    if N_E % p == 0:
        if ap == 0:
            return out
        pm, m = p, 1
        while pm <= max_pm:
            out += float(ap ** m) * win.kernel_atom(u_grid, p, m)
            pm *= p
            m += 1
        return out
    else:
        s_prev2, s_prev1 = 2.0, float(ap)
        pm, m = p, 1
        while pm <= max_pm:
            sm = s_prev1 if m == 1 else (ap * s_prev1 - p * s_prev2)
            if m >= 2:
                s_prev2, s_prev1 = s_prev1, sm
            out += sm * win.kernel_atom(u_grid, p, m)
            pm *= p
            m += 1
        return out


def _build_atom_lookup(win: DualWindowT, u_grid: np.ndarray, primes_target: np.ndarray,
                       N_E: int, max_pm: int, include_harmonics: bool):
    """Precompute exact response vector for every (p, legal a_p) for ultra-fast lattice search."""
    lookup = {}
    for p_np in primes_target:
        p = int(p_np)
        vals = _legal_ap_values(p, N_E)
        vecs = np.array([
            _prime_harmonic_contribution(win, u_grid, p, N_E, int(v), max_pm, include_harmonics)
            for v in vals
        ], dtype=np.float64)  # (n_vals, n_u)
        lookup[p] = (vals, vecs)
    return lookup


def decode_all_four_methods(win: DualWindowT, N_E: int, rank: int, zeros: list,
                            primes_target: np.ndarray, primes_fit: np.ndarray = None):
    """
    Runs all four progressive decoders on the EXACT same zero list <= T:
      1. Linear Matched Filter + Hasse Rounding
      2. Joint Linear Deconvolution (LS on primes <= P_fit) + Hasse Rounding
      3. Discrete Integer-Lattice Descent + Pairwise Search (m=1 linear only)
      4. Full Nonlinear Integer-Lattice Decoder WITH Exact p^m Harmonic Coupling (p^m <= P_fit)
    Uses primes_fit (including a small right guard band above primes_target) so edge
    primes in primes_target do not alias with unmodeled neighbors.
    """
    if primes_fit is None:
        primes_fit = primes_target
    P_fit = int(primes_fit[-1])
    max_pm_model = P_fit
    u_grid = np.linspace(0.35, math.log(P_fit) + 0.15, 420)
    Y = win.eval_Y_from_zeros(u_grid, N_E, rank, zeros)

    # --- Method 1: Linear Matched Filter + Hasse Rounding ---
    u_primes = np.log(primes_target.astype(np.float64))
    Y_at_p = win.eval_Y_from_zeros(u_primes, N_E, rank, zeros)
    pred1 = {}
    for i, p_np in enumerate(primes_target):
        p = int(p_np)
        k_self = float(win.kernel_atom(np.array([math.log(p)]), p, 1)[0])
        raw = Y_at_p[i] / k_self
        legal = _legal_ap_values(p, N_E)
        pred1[p] = int(legal[int(np.argmin(np.abs(legal - raw)))])

    # --- Method 2: Joint Linear Deconvolution (LS over primes <= P_fit, slight ridge) + Hasse Rounding ---
    K_mat = np.column_stack([win.kernel_atom(u_grid, int(p), 1) for p in primes_fit])
    gram = K_mat.T @ K_mat
    reg = 1e-4 * float(np.mean(np.diag(gram)))
    a_ls = np.linalg.solve(gram + reg * np.eye(len(primes_fit)), K_mat.T @ Y)
    pred2_full = {}
    for i, p_np in enumerate(primes_fit):
        p = int(p_np)
        legal = _legal_ap_values(p, N_E)
        pred2_full[p] = int(legal[int(np.argmin(np.abs(legal - a_ls[i])))])
    pred2 = {int(p): pred2_full[int(p)] for p in primes_target}

    def _run_lattice_solver(include_harmonics: bool):
        lookup = _build_atom_lookup(win, u_grid, primes_fit, N_E, max_pm_model, include_harmonics)
        if include_harmonics:
            bg = np.zeros_like(u_grid)
            for p_np in primes_fit:
                p = int(p_np)
                if N_E % p != 0 and p * p <= max_pm_model:
                    bg += (-float(p)) * win.kernel_atom(u_grid, p, 2)
            a_init_ls = np.linalg.solve(gram + reg * np.eye(len(primes_fit)), K_mat.T @ (Y - bg))
            cur_idx = {}
            for i, p_np in enumerate(primes_fit):
                p = int(p_np)
                vals, _ = lookup[p]
                cur_idx[p] = int(np.argmin(np.abs(vals - a_init_ls[i])))
        else:
            cur_idx = {}
            for p_np in primes_fit:
                p = int(p_np)
                vals, _ = lookup[p]
                cur_idx[p] = int(np.argmin(np.abs(vals - pred2_full[p])))

        model = np.zeros_like(u_grid)
        for p_np in primes_fit:
            p = int(p_np)
            model += lookup[p][1][cur_idx[p]]
        res = Y - model

        p_list = [int(p) for p in primes_fit]
        for _sweep in range(6):
            changed = False
            for p in p_list:
                vals, vecs = lookup[p]
                if len(vals) <= 1:
                    continue
                res_without = res + vecs[cur_idx[p]]
                errs = np.sum((res_without[None, :] - vecs) ** 2, axis=1)
                best_j = int(np.argmin(errs))
                if best_j != cur_idx[p]:
                    res = res_without - vecs[best_j]
                    cur_idx[p] = best_j
                    changed = True

            for k in range(len(p_list) - 1):
                p1, p2 = p_list[k], p_list[k + 1]
                v1, m1 = lookup[p1]
                v2, m2 = lookup[p2]
                if len(v1) * len(v2) <= 1 or math.log(p2 / p1) > 0.75:
                    continue
                res_wo = res + m1[cur_idx[p1]] + m2[cur_idx[p2]]
                r_dot_1 = m1 @ res_wo
                r_dot_2 = m2 @ res_wo
                n1 = np.sum(m1 * m1, axis=1)
                n2 = np.sum(m2 * m2, axis=1)
                cross = m1 @ m2.T
                sse_2d = (n1[:, None] - 2.0 * r_dot_1[:, None]) + (n2[None, :] - 2.0 * r_dot_2[None, :]) + 2.0 * cross
                flat_best = int(np.argmin(sse_2d))
                j1, j2 = divmod(flat_best, len(v2))
                if j1 != cur_idx[p1] or j2 != cur_idx[p2]:
                    res = res_wo - m1[j1] - m2[j2]
                    cur_idx[p1], cur_idx[p2] = j1, j2
                    changed = True
            if not changed:
                break

        return {int(p): int(lookup[int(p)][0][cur_idx[int(p)]]) for p in primes_target}

    pred3 = _run_lattice_solver(include_harmonics=False)
    pred4 = _run_lattice_solver(include_harmonics=True)
    return pred1, pred2, pred3, pred4


def main():
    print("=" * 94)
    print("THREAD D: INTEGER-LATTICE COMPRESSED SENSING FOR ELLIPTIC-CURVE a_p WITH p^2 COUPLING")
    print("=" * 94)

    # Select 20 functionally-verified elliptic curves across ranks 0, 1, 2 (N <= 650 so T=42 is fast!)
    curve_indices = [
        0, 1, 2, 3, 4, 5, 6, 7,        # 8 rank-0 curves (11a1..24a1)
        16, 17, 18, 19, 20, 21, 22,    # 7 rank-1 curves (37a1..65a1)
        34, 35, 36, 37, 38,            # 5 rank-2 curves (389a1..643a1)
    ]
    T_list = [12.0, 16.0, 20.0, 25.0]
    T_max = max(T_list)
    primes_target = _sieve_primes(29)  # 10 interior target primes: 2..29
    primes_fit = _sieve_primes(37)     # 2-prime guard band (31, 37) to prevent right-edge aliasing

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_path = os.path.join(root, "results", "elliptic20_zeros_T25_cache.json")
    t0 = time.perf_counter()
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            curves_data = json.load(f)
        for cd in curves_data:
            cd["true_ap"] = {int(k): int(v) for k, v in cd["true_ap"].items()}
    else:
        curves_data = []
        for idx in curve_indices:
            lbl, ainvs, N_E, w_E, r = CURATED_ELLIPTIC_CURVES[idx]
            afe = compute_elliptic_afe_zeros(ainvs, N_E, w_E, r, t_max=T_max, dt=0.04, verify_count=True)
            assert afe["arg_principle_check"]["count_matches_arg_principle"], f"Arg-principle failed on {lbl}"
            true_ap = {int(p): elliptic_ap(ainvs, int(p)) for p in primes_target}
            curves_data.append({
                "label": lbl, "N_E": N_E, "w_E": w_E, "rank": r,
                "zeros": afe["zeros"], "true_ap": true_ap,
            })
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(curves_data, f)
    print(f"Loaded/certified zeros up to T={T_max:.0f} on "
          f"{len(curves_data)}/{len(curves_data)} elliptic curves in {time.perf_counter() - t0:.2f}s.")
    print(f"Target primes ({len(primes_target)}): {primes_target.tolist()} "
          f"(lattice sizes 3 to {2*int(math.floor(2*math.sqrt(37)))+1} integers/prime)\n")

    # Quick zero-truncation identity sanity check on 11a1 at u = log(2), log(3), log(5)
    win_chk = DualWindowT(T_max)
    u_chk = np.log(np.array([2.0, 3.0, 5.0]))
    Y_chk = win_chk.eval_Y_from_zeros(u_chk, curves_data[0]["N_E"], curves_data[0]["rank"], curves_data[0]["zeros"])
    print(f"  [Sanity] 11a1 dual signal at T={T_max:.0f}: true a_2,a_3,a_5 = "
          f"({curves_data[0]['true_ap'][2]}, {curves_data[0]['true_ap'][3]}, {curves_data[0]['true_ap'][5]}) | "
          f"raw Y/K = ({Y_chk[0]/win_chk.kernel_atom(u_chk[:1],2,1)[0]:.2f}, "
          f"{Y_chk[1]/win_chk.kernel_atom(u_chk[1:2],3,1)[0]:.2f}, "
          f"{Y_chk[2]/win_chk.kernel_atom(u_chk[2:3],5,1)[0]:.2f})\n")

    summary_by_T = {}
    print(f"{'Height T':>8} | {'Method':<42} | {'Exact a_p':>11} | {'p<=19 Exact':>11} | {'Within +-1':>10} | {'MAE':>6}")
    print("-" * 102)

    for T in T_list:
        win = DualWindowT(T)
        # Track stats for all 4 methods across all 20 curves x 12 primes = 240 integer traces!
        m_names = [
            "1. Linear Matched Filter + Rounding",
            "2. Joint Linear Deconv + Rounding",
            "3. Lattice Search (m=1 linear only)",
            "4. Lattice Search + Nonlinear p^m Coupling",
        ]
        stats = [{"exact": 0, "exact_small": 0, "within1": 0, "abs_err": 0, "tot": 0, "tot_small": 0,
                  "per_p_exact": {int(p): 0 for p in primes_target}} for _ in range(4)]

        for cd in curves_data:
            preds = decode_all_four_methods(win, cd["N_E"], cd["rank"], cd["zeros"],
                                            primes_target, primes_fit=primes_fit)
            for mi in range(4):
                pr = preds[mi]
                for p_np in primes_target:
                    p = int(p_np)
                    err = abs(pr[p] - cd["true_ap"][p])
                    stats[mi]["tot"] += 1
                    stats[mi]["abs_err"] += err
                    if err == 0:
                        stats[mi]["exact"] += 1
                        stats[mi]["per_p_exact"][p] += 1
                    if err <= 1:
                        stats[mi]["within1"] += 1
                    if p <= 19:
                        stats[mi]["tot_small"] += 1
                        if err == 0:
                            stats[mi]["exact_small"] += 1

        summary_by_T[str(T)] = {}
        for mi in range(4):
            st = stats[mi]
            ex_pct = 100.0 * st["exact"] / st["tot"]
            sm_pct = 100.0 * st["exact_small"] / st["tot_small"]
            w1_pct = 100.0 * st["within1"] / st["tot"]
            mae = st["abs_err"] / st["tot"]
            print(f"{T:>8.1f} | {m_names[mi]:<42} | {st['exact']:>3d}/{st['tot']:<3d} ({ex_pct:5.1f}%) | "
                  f"{sm_pct:>9.1f}% | {w1_pct:>8.1f}% | {mae:>6.3f}")
            summary_by_T[str(T)][m_names[mi]] = {
                "exact": st["exact"], "total": st["tot"], "exact_pct": round(ex_pct, 2),
                "p_le_19_exact_pct": round(sm_pct, 2), "within1_pct": round(w1_pct, 2),
                "mae": round(mae, 4), "per_p_exact": st["per_p_exact"],
            }
        print("-" * 102)

    # Print per-prime breakdown at T = 20 and T = 25 comparing Method 3 (no p^2) vs Method 4 (with p^2)!
    print("\nPer-prime exact recovery (out of 20 curves) at T = 20.0 and T = 25.0: Linear Lattice vs. Nonlinear p^m Coupling:")
    m3_k = "3. Lattice Search (m=1 linear only)"
    m4_k = "4. Lattice Search + Nonlinear p^m Coupling"
    print(f"  {'p':>4} {'|L_p|':>6} | {'T=20 Lin':>9} {'T=20 +p^m':>10} {'Gain':>6} | {'T=25 Lin':>9} {'T=25 +p^m':>10} {'Gain':>6}")
    for p_np in primes_target:
        p = int(p_np)
        lsize = 2 * int(math.floor(2.0 * math.sqrt(p))) + 1
        c20_3 = summary_by_T["20.0"][m3_k]["per_p_exact"][p]
        c20_4 = summary_by_T["20.0"][m4_k]["per_p_exact"][p]
        c25_3 = summary_by_T["25.0"][m3_k]["per_p_exact"][p]
        c25_4 = summary_by_T["25.0"][m4_k]["per_p_exact"][p]
        print(f"  {p:>4d} {lsize:>6d} | {c20_3:>6d}/20 {c20_4:>7d}/20 {c20_4 - c20_3:>+6d} | "
              f"{c25_3:>6d}/20 {c25_4:>7d}/20 {c25_4 - c25_3:>+6d}")

    # Clean falsifiable test for p = 29 failure at T = 25: reveal ONLY true a_31 (and compare a_37, {31,37})
    print("\nFalsifiable p=29 interference ablation at T = 25.0 (holding all else fixed):")
    win25 = DualWindowT(25.0)
    u_grid25 = np.linspace(0.35, math.log(int(primes_fit[-1])) + 0.15, 420)
    K_mat25 = np.column_stack([win25.kernel_atom(u_grid25, int(p), 1) for p in primes_fit])
    gram25 = K_mat25.T @ K_mat25
    reg25 = 1e-4 * float(np.mean(np.diag(gram25)))
    # Collect true a_31, a_37 for the 20 curves
    extra_true = {}
    for cd, idx in zip(curves_data, curve_indices):
        lbl, ainvs, N_E, w_E, r = CURATED_ELLIPTIC_CURVES[idx]
        extra_true[cd["label"]] = {31: elliptic_ap(ainvs, 31), 37: elliptic_ap(ainvs, 37)}

    p29_ablation = {}
    for oracle_ps, tag in [([], "baseline_no_oracle"), ([31], "reveal_only_a31"),
                           ([37], "reveal_only_a37"), ([31, 37], "reveal_a31_and_a37")]:
        hits29, w1_29, errs29, hits23, tot10 = 0, 0, [], 0, 0
        for cd in curves_data:
            N_E, rank, zeros = cd["N_E"], cd["rank"], cd["zeros"]
            Y = win25.eval_Y_from_zeros(u_grid25, N_E, rank, zeros)
            lookup = _build_atom_lookup(win25, u_grid25, primes_fit, N_E, int(primes_fit[-1]), True)
            for op in oracle_ps:
                v_tr = extra_true[cd["label"]][op]
                vec_tr = _prime_harmonic_contribution(win25, u_grid25, op, N_E, v_tr, int(primes_fit[-1]), True)
                lookup[op] = (np.array([v_tr], dtype=np.int64), np.array([vec_tr], dtype=np.float64))
            bg = np.zeros_like(u_grid25)
            for p_np in primes_fit:
                p = int(p_np)
                if N_E % p != 0 and p * p <= int(primes_fit[-1]):
                    bg += (-float(p)) * win25.kernel_atom(u_grid25, p, 2)
            a_init = np.linalg.solve(gram25 + reg25 * np.eye(len(primes_fit)), K_mat25.T @ (Y - bg))
            cur_idx = {int(p): int(np.argmin(np.abs(lookup[int(p)][0] - a_init[i]))) for i, p in enumerate(primes_fit)}
            model = sum(lookup[int(p)][1][cur_idx[int(p)]] for p in primes_fit)
            res = Y - model
            p_list = [int(p) for p in primes_fit]
            for _ in range(8):
                changed = False
                for p in p_list:
                    vals, vecs = lookup[p]
                    if len(vals) <= 1:
                        continue
                    rw = res + vecs[cur_idx[p]]
                    bj = int(np.argmin(np.sum((rw[None, :] - vecs) ** 2, axis=1)))
                    if bj != cur_idx[p]:
                        res = rw - vecs[bj]
                        cur_idx[p] = bj
                        changed = True
                for k in range(len(p_list) - 1):
                    p1, p2 = p_list[k], p_list[k + 1]
                    v1, m1 = lookup[p1]
                    v2, m2 = lookup[p2]
                    if len(v1) * len(v2) <= 1 or math.log(p2 / p1) > 0.75:
                        continue
                    rw = res + m1[cur_idx[p1]] + m2[cur_idx[p2]]
                    r1, r2 = m1 @ rw, m2 @ rw
                    n1, n2 = np.sum(m1 * m1, axis=1), np.sum(m2 * m2, axis=1)
                    sse = (n1[:, None] - 2.0 * r1[:, None]) + (n2[None, :] - 2.0 * r2[None, :]) + 2.0 * (m1 @ m2.T)
                    j1, j2 = divmod(int(np.argmin(sse)), len(v2))
                    if j1 != cur_idx[p1] or j2 != cur_idx[p2]:
                        res = rw - m1[j1] - m2[j2]
                        cur_idx[p1], cur_idx[p2] = j1, j2
                        changed = True
                if not changed:
                    break
            for p_np in primes_target:
                pi = int(p_np)
                pred = int(lookup[pi][0][cur_idx[pi]])
                if pred == cd["true_ap"][pi]:
                    tot10 += 1
                    if pi == 29:
                        hits29 += 1
                    elif pi == 23:
                        hits23 += 1
                if pi == 29:
                    e29 = abs(pred - cd["true_ap"][29])
                    errs29.append(e29)
                    if e29 <= 1:
                        w1_29 += 1
        p29_ablation[tag] = {
            "p29_exact": hits29, "p29_within1": w1_29, "p29_mae": round(float(np.mean(errs29)), 3),
            "p23_exact": hits23, "all10_exact": tot10, "all10_pct": round(0.5 * tot10, 2),
        }
        print(f"  {tag:<22}: p=29 exact={hits29:2d}/20 (within +-1: {w1_29:2d}/20, MAE={np.mean(errs29):.2f}) | "
              f"p=23={hits23:2d}/20 | all10={tot10:3d}/200 ({0.5*tot10:.1f}%)")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "results", "elliptic_lattice_inversion_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "n_curves": len(curves_data),
            "primes_target": primes_target.tolist(),
            "T_list": T_list,
            "summary_by_T": summary_by_T,
            "p29_interference_ablation_T25": p29_ablation,
        }, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
