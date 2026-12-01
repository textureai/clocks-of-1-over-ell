#!/usr/bin/env python3
"""
tools/baseline_and_edge_refinements.py
======================================
EXPERIMENT 2 (Direction 3): Matching the Explicit-Formula Baseline, Band-Edge Mass,
                            Full Prime Powers p^m <= X, and Ramified p = 3 Euler Factor

WHAT IT DOES
------------
Quantifies four targeted numerical refinements to the prime-side explicit formula:

  1. CONVOLVED VS. POINTWISE GAMMA BASELINE (Delta B_U(t) / H_1 vs t and U)
     In the Gaussian-tapered explicit formula, the archimedean digamma contribution
     is the Gaussian convolution of Re psi(1/2 + i*t), not its pointwise value.
     Measures the discrepancy in single-zero units H_1 = sqrt(pi)*U/2 across
     U in {4.5, 6.2, 7.5, 8.2, 10.0} and t in [0, 5], showing:
       - At t = 0, pointwise Re psi(1/2) underestimates the convolved baseline by
         +0.168 H_1 (for r_C=1, U=4.5) and +0.336 H_1 (for r_C=2, L_5 at U=4.5),
         completely removing the negative rank-0 offset seen earlier at small U;
       - Effect on W_emp(0) and USp vs SO(even) separation across the 1,000-field
         pure cubic family.

  2. MATCHED BAND-EDGE MASS AUDIT
     Demonstrates that integrating W_U(t) over [t_lo, t_hi] and subtracting a hard
     count of candidate centers inside [t_lo, t_hi] creates a +/-0.5 mass bias when
     a zero sits on the band boundary, whereas integrating the modeled residual
     (W_U(t) - M_cand(t)) / pi with candidates supplied past the edges eliminates
     the edge bias to < 0.01.

  3. FULL PRIME POWERS (p^m <= X BEYOND m = 4) vs. FIELD-SPECIFIC RAMIFIED p = 3
     The multi-base engine truncates prime powers at m <= 4 and omits p = 3 for all
     fields. Separately evaluates:
       (a) Missing higher prime powers m >= 5 (p^m <= 5e6, starting at 2^5 = 32),
       (b) Missing ramified p = 3 Euler factor for Type I fields (b == +-1 mod 9,
           where L_{3,b,3}(s) = (1 - 3^{-s})^{-1} gives a(3^m) = +1 for all m >= 1,
           while Type II has L_{3,b,3}(s) = 1 -> a(3^m) = 0),
     and measures how much each correction shifts W_b(0)/H_1, W_emp(0), and the
     top-20 / top-50 low-zero rankings across all 1,000 pure cubic fields.

HOW TO RUN
----------
    python3 tools/baseline_and_edge_refinements.py
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.special import digamma, loggamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import (
    DU, U_BINS, N_LIST, MB_DU, MB_UBINS,
    compute_spectrum_fft, weil_baseline, weil_baseline_convolved, pure_cubic_conductor,
)
from tools.lavrik_afe import compute_cubic_afe_zeros


def test_gamma_convolution_vs_pointwise():
    """Measure (B_convolved(t) - B_pointwise(t)) / H_1 across U and t (for r_C = 1)."""
    t_pts = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0])
    U_list = [4.5, 6.2, 7.5, 8.2, 10.0]
    rows = []
    for U in U_list:
        H1 = 0.5 * math.sqrt(math.pi) * U
        b_pt = weil_baseline(t_pts, 1000.0, r_C=1)
        b_cv = weil_baseline_convolved(t_pts, 1000.0, r_C=1, U=U)
        diff_H1 = (b_cv - b_pt) / H1
        rows.append({
            "U": U,
            "H1": round(H1, 4),
            "delta_B_at_0": round(float(b_cv[0] - b_pt[0]), 5),
            "delta_H1_units_by_t": {str(float(t)): round(float(v), 5) for t, v in zip(t_pts, diff_H1)},
        })

    # Direct check on actual L_5 (r_C = 2, rank 0) at U = 4.5, 6.0, 7.5!
    l5_check = []
    grid_path = "data_clocks/s05_1e8.bin"
    if os.path.exists(grid_path):
        u_grids = np.fromfile(grid_path, dtype=np.float64).reshape(len(N_LIST), U_BINS)
        g5 = u_grids[N_LIST.index(5)]
        N5 = float((2 ** 4) * (5 ** 5))
        for U in (4.5, 6.0, 7.5):
            _, F = compute_spectrum_fft(g5, U=U, u_cut=math.log(1e8))
            H1 = 0.5 * math.sqrt(math.pi) * U
            h_pt = float((F[0].real + weil_baseline(np.array([0.0]), N5, 2)[0]) / H1)
            h_cv = float((F[0].real + weil_baseline_convolved(np.array([0.0]), N5, 2, U)[0]) / H1)
            l5_check.append({"U": U, "h0_pointwise": round(h_pt, 4), "h0_convolved": round(h_cv, 4)})

    return {"rC1_delta_table": rows, "L5_rank0_central_check": l5_check}


def test_band_edge_mass_audit():
    """
    Compare hard-count vs residual-integral mass audit on L_3 (b=2, N=108)
    when the upper band edge t_hi sits DIRECTLY ON a certified AFE zero!
    """
    afe = compute_cubic_afe_zeros(2, t_max=18.0)
    gammas = afe["zeros"]
    # Pick the 5th zero (~8.646) as the exact upper edge t_hi!
    t_edge = gammas[4]
    U = 7.5
    H1 = 0.5 * math.sqrt(math.pi) * U

    u_grids = np.fromfile("data_clocks/s05_1e8.bin", dtype=np.float64).reshape(len(N_LIST), U_BINS)
    t, F = compute_spectrum_fft(u_grids[N_LIST.index(3)], U=U, u_cut=math.log(1e8))
    W = F.real + weil_baseline_convolved(t, 108.0, 1, U)

    # Model spectrum built from ALL certified zeros (including those beyond t_edge!)
    M = np.zeros_like(t)
    for g in gammas:
        M += H1 * (np.exp(-((t - g) ** 2) * (U ** 2) / 4.0)
                   + np.exp(-((t + g) ** 2) * (U ** 2) / 4.0))

    mask = (t >= 0.0) & (t <= t_edge)
    # Old method: integral(W)/pi - hard count of centers <= t_edge
    n_weil = float(np.trapezoid(W[mask], t[mask]) / math.pi)
    n_hard_incl = sum(1 for g in gammas if 0.0 <= g <= t_edge + 1e-9)
    n_hard_excl = sum(1 for g in gammas if 0.0 <= g < t_edge - 1e-9)
    # Matched method: integral(W - M)/pi over [0, t_edge]
    mass_resid = float(np.trapezoid((W - M)[mask], t[mask]) / math.pi)

    # Also test with 1 zero deleted inside [0, t_edge]
    M_del = M - H1 * (np.exp(-((t - gammas[2]) ** 2) * (U ** 2) / 4.0)
                      + np.exp(-((t + gammas[2]) ** 2) * (U ** 2) / 4.0))
    mass_resid_del1 = float(np.trapezoid((W - M_del)[mask], t[mask]) / math.pi)

    return {
        "L3_edge_zero_t": round(t_edge, 6),
        "n_weil_integral": round(n_weil, 4),
        "old_hard_count_inclusive_bias": round(n_weil - n_hard_incl, 4),
        "old_hard_count_exclusive_bias": round(n_weil - n_hard_excl, 4),
        "matched_residual_integral_complete": round(mass_resid, 4),
        "matched_residual_integral_1_deleted": round(mass_resid_del1, 4),
    }


def test_prime_powers_and_ramified_p3(data_dir: str = "data_clocks", U: float = 8.2):
    """
    Separately compute the exact u-domain corrections omitted by the fast multibase
    C engine (which stops at m <= 4 and skips p = 3):
      (A) Higher prime powers m >= 5 with p^m <= 5e6 (only p <= 5e6^{1/5} = 21 -> p in {2,5,7,11,13,17,19}!)
      (B) Ramified p = 3 Euler factor for Type I fields (b == +-1 mod 9: a(3^m) = +1 for all 3^m <= 5e6, m = 1..14)
      (C) Convolved vs pointwise gamma baseline
    Evaluate how much EACH correction shifts W_emp(0), USp/SO(even) z-score, and the
    top-20 / top-50 low-zero rankings across all 1,000 pure cubic fields!
    """
    X = 5000000
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    nb = len(bases)
    grids = np.fromfile(os.path.join(data_dir, "mb_grids.bin"), dtype=np.float64).reshape(nb, MB_UBINS)

    nfft = 1 << 18
    u = np.arange(MB_UBINS, dtype=np.float64) * MB_DU
    taper = np.exp(-((u / U) ** 2))
    taper[u >= math.log(X)] = 0.0
    dt = 2.0 * math.pi / (nfft * MB_DU)
    t_full = np.arange(nfft // 2, dtype=np.float64) * dt
    t12 = t_full[t_full <= 12.0]
    H1 = 0.5 * math.sqrt(math.pi) * U

    psi_pt = digamma(0.5 + 1j * t12).real
    # Convolved digamma offset (independent of N_b!)
    psi_cv = weil_baseline_convolved(t12, 1.0, 1, U) + math.log(2.0 * math.pi)
    lg12 = loggamma(0.5 + 1j * t12).imag

    # Precompute the exact Type I p = 3 spectrum contribution:
    # delta_F_p3(t) = -sum_{m=1}^{14} (log 3 / 3^{m/2}) * exp(-(m log 3 / U)^2) * cos(t * m * log 3)
    p3_ms = np.arange(1, 15, dtype=np.float64)  # 3^14 = 4,782,969 <= 5e6
    p3_u = p3_ms * math.log(3.0)
    p3_w = (math.log(3.0) / (3.0 ** (0.5 * p3_ms))) * np.exp(-((p3_u / U) ** 2))
    dF_p3_type1 = -(np.cos(np.outer(t12, p3_u)) @ p3_w)

    # Precompute higher prime-power correction (m >= 5, p^m <= 5e6) for p in {2, 5, 7, 11, 13, 17, 19}
    # Note: for p == 2 mod 3 (p in {2, 5, 11, 17}), a(p^m) = +2 for even m >= 6 (when p !| b), 0 for odd m
    # For p == 1 mod 3 (p in {7, 13, 19}), a(p^m) depends on whether b is a cube mod p (for m >= 5)
    small_ps = [2, 5, 7, 11, 13, 17, 19]
    p_hi_spec = {}
    for p in small_ps:
        lp = math.log(float(p))
        if p % 3 == 2:
            ms = [m for m in range(6, 30, 2) if p ** m <= X]
            us = np.array([m * lp for m in ms])
            ws = np.array([2.0 * lp / (p ** (0.5 * m)) * math.exp(-((m * lp / U) ** 2)) for m in ms])
            p_hi_spec[(p, "unram")] = -(np.cos(np.outer(t12, us)) @ ws)
        else:
            ms = [m for m in range(5, 20) if p ** m <= X]
            us = np.array([m * lp for m in ms])
            w_cube = np.array([2.0 * lp / (p ** (0.5 * m)) * math.exp(-((m * lp / U) ** 2)) for m in ms])
            w_non = np.array([(2.0 if m % 3 == 0 else -1.0) * lp / (p ** (0.5 * m)) * math.exp(-((m * lp / U) ** 2)) for m in ms])
            p_hi_spec[(p, True)] = -(np.cos(np.outer(t12, us)) @ w_cube)
            p_hi_spec[(p, False)] = -(np.cos(np.outer(t12, us)) @ w_non)

    # Evaluate 4 configurations across all 1,000 fields:
    #   (0) Baseline (m<=4, no p=3, pointwise digamma)
    #   (1) + Convolved digamma only
    #   (2) + Convolved digamma + Higher prime powers (m >= 5)
    #   (3) + Convolved digamma + Higher prime powers + Ramified p=3 (Type I) [FULL]
    configs = ["0_orig_pointwise", "1_convolved_gamma", "2_plus_higher_pm", "3_full_plus_ram_p3"]
    W0_dens = {k: [] for k in configs}
    x1_maps = {k: {} for k in configs}
    h0_shifts_pm = []
    h0_shifts_p3_type1 = []

    buf = np.zeros(nfft, dtype=np.float64)
    for bi, b in enumerate(bases):
        N_b, _, ftype = pure_cubic_conductor(b)
        buf[:MB_UBINS] = grids[bi] * taper
        buf[MB_UBINS:] = 0.0
        F_base = -np.fft.rfft(buf)[:len(t12)].real

        # Compute higher prime-power correction for field b
        dF_pm = np.zeros_like(t12)
        for p in small_ps:
            if b % p == 0:
                continue
            if p % 3 == 2:
                dF_pm += p_hi_spec[(p, "unram")]
            else:
                is_cube = (pow(b % p, (p - 1) // 3, p) == 1)
                dF_pm += p_hi_spec[(p, is_cube)]

        dF_p3 = dF_p3_type1 if ftype == 1 else np.zeros_like(t12)
        h0_shifts_pm.append(float(dF_pm[0] / H1))
        if ftype == 1:
            h0_shifts_p3_type1.append(float(dF_p3[0] / H1))

        base_pt = 0.5 * math.log(N_b) - math.log(2.0 * math.pi) + psi_pt
        base_cv = 0.5 * math.log(N_b) - math.log(2.0 * math.pi) + psi_cv
        N_b_t = (t12 / (2.0 * math.pi)) * math.log(N_b) + (lg12 - t12 * math.log(2.0 * math.pi)) / math.pi

        Ws = {
            "0_orig_pointwise": F_base + base_pt,
            "1_convolved_gamma": F_base + base_cv,
            "2_plus_higher_pm": F_base + dF_pm + base_cv,
            "3_full_plus_ram_p3": F_base + dF_pm + dF_p3 + base_cv,
        }

        for k, W_b in Ws.items():
            if N_b >= 10000:
                rho0 = float(base_cv[0] / math.pi) if k != "0_orig_pointwise" else float(base_pt[0] / math.pi)
                W0_dens[k].append(float(W_b[0] / (math.pi * rho0)))
            # Lowest peak
            p_idx = np.where((W_b[1:-1] > W_b[:-2]) & (W_b[1:-1] >= W_b[2:]) & (W_b[1:-1] > 0.45 * H1))[0] + 1
            g1 = None
            for idx_p in p_idx:
                if t12[idx_p] >= 0.12:
                    y0, y1, y2 = W_b[idx_p - 1], W_b[idx_p], W_b[idx_p + 1]
                    den = y0 - 2.0 * y1 + y2
                    delta = 0.5 * (y0 - y2) / den if abs(den) > 1e-15 else 0.0
                    g1 = float(t12[idx_p] + delta * dt)
                    break
            if g1 is not None and N_b >= 10000:
                x1_maps[k][b] = float(np.interp(g1, t12, N_b_t))

    # Compare W_emp(0) and ranking stability across the 4 configurations
    summary = {}
    top20_orig = set(sorted(x1_maps["0_orig_pointwise"], key=lambda b: x1_maps["0_orig_pointwise"][b])[:20])
    top50_orig = set(sorted(x1_maps["0_orig_pointwise"], key=lambda b: x1_maps["0_orig_pointwise"][b])[:50])
    for k in configs:
        arr = np.array(W0_dens[k])
        t20 = set(sorted(x1_maps[k], key=lambda b: x1_maps[k][b])[:20])
        t50 = set(sorted(x1_maps[k], key=lambda b: x1_maps[k][b])[:50])
        summary[k] = {
            "W_emp_0": round(float(np.mean(arr)), 4),
            "W_se_0": round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 4),
            "top20_overlap_with_orig": len(t20 & top20_orig),
            "top50_overlap_with_orig": len(t50 & top50_orig),
        }

    # Specifically identify which fields moved in top-50 from ramified p=3 alone vs cumulative from orig!
    top50_no_p3 = set(sorted(x1_maps["2_plus_higher_pm"], key=lambda b: x1_maps["2_plus_higher_pm"][b])[:50])
    top50_full = set(sorted(x1_maps["3_full_plus_ram_p3"], key=lambda b: x1_maps["3_full_plus_ram_p3"][b])[:50])
    entered_p3 = sorted(top50_full - top50_no_p3)
    exited_p3 = sorted(top50_no_p3 - top50_full)
    entered_cum = sorted(top50_full - top50_orig)
    exited_cum = sorted(top50_orig - top50_full)

    return {
        "n_fields": nb,
        "U": U,
        "higher_pm_central_shift_H1_max_abs": round(float(np.max(np.abs(h0_shifts_pm))), 5),
        "ramified_p3_type1_central_shift_H1": round(float(h0_shifts_p3_type1[0]), 5),
        "ramified_p3_type1_count": len(h0_shifts_p3_type1),
        "config_comparison": summary,
        "top50_movers_from_ramified_p3_alone": {
            "stayed": len(top50_full & top50_no_p3),
            "entered": entered_p3,
            "exited": exited_p3,
        },
        "top50_movers_cumulative_from_orig": {
            "stayed": len(top50_full & top50_orig),
            "entered": entered_cum,
            "exited": exited_cum,
        },
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("EXPERIMENT 2: GAMMA CONVOLUTION, BAND-EDGE MASS & SMALL-PRIME REFINEMENTS")
    print("=" * 78)

    g_res = test_gamma_convolution_vs_pointwise()
    print("\n[1] Convolved vs Pointwise Gamma Baseline (Delta B_U(t) / H_1, r_C = 1):")
    print(f"    {'U':>4} {'dB(0)':>8} {'t=0.0':>9} {'t=0.25':>9} {'t=0.5':>9} {'t=1.0':>9} {'t=2.0':>9}")
    print("    " + "-" * 62)
    for row in g_res["rC1_delta_table"]:
        d = row["delta_H1_units_by_t"]
        print(f"    {row['U']:>4.1f} {row['delta_B_at_0']:>+8.4f} "
              f"{d['0.0']:>+9.5f} {d['0.25']:>+9.5f} {d['0.5']:>+9.5f} {d['1.0']:>+9.5f} {d['2.0']:>+9.5f}")

    if g_res["L5_rank0_central_check"]:
        print("\n  Direct test on actual L_5 (r_C = 2, rank 0) central height h(U) = W_U(0)/H_1:")
        for c in g_res["L5_rank0_central_check"]:
            print(f"    U = {c['U']:.1f}: pointwise = {c['h0_pointwise']:+.4f}  -->  convolved = {c['h0_convolved']:+.4f}")

    e_res = test_band_edge_mass_audit()
    print(f"\n[2] Band-Edge Mass Audit (L_3, upper edge placed exactly on certified zero t = {e_res['L3_edge_zero_t']:.6f}):")
    print(f"    Old hard-count (inclusive):  error = {e_res['old_hard_count_inclusive_bias']:+.4f} zeros")
    print(f"    Old hard-count (exclusive):  error = {e_res['old_hard_count_exclusive_bias']:+.4f} zeros")
    print(f"    Matched residual integral (complete table):  error = {e_res['matched_residual_integral_complete']:+.4f} zeros")
    print(f"    Matched residual integral (1 zero deleted):  mass  = {e_res['matched_residual_integral_1_deleted']:+.4f} zeros")

    p_res = test_prime_powers_and_ramified_p3("data_clocks", U=8.2)
    print(f"\n[3] Higher Prime Powers (m >= 5) & Ramified p = 3 (Type I) Across {p_res['n_fields']} Cubic Fields (U={p_res['U']}):")
    print(f"    Max |Delta W(0)/H_1| from higher prime powers m >= 5: {p_res['higher_pm_central_shift_H1_max_abs']:.5f} H_1")
    print(f"    Exact Delta W(0)/H_1 from ramified p=3 on {p_res['ramified_p3_type1_count']} Type I fields: {p_res['ramified_p3_type1_central_shift_H1']:+.5f} H_1")
    print(f"\n    {'Configuration':<22} {'W_emp(0)':>10} {'SE':>8} {'Top-20 stay':>12} {'Top-50 stay':>12}")
    print("    " + "-" * 68)
    for k, v in p_res["config_comparison"].items():
        print(f"    {k:<22} {v['W_emp_0']:>10.4f} {v['W_se_0']:>8.4f} "
              f"{v['top20_overlap_with_orig']:>9d}/20 {v['top50_overlap_with_orig']:>9d}/50")
    m_p3 = p_res["top50_movers_from_ramified_p3_alone"]
    m_cm = p_res["top50_movers_cumulative_from_orig"]
    print(f"    Top-50 movers from ramified p=3 alone ({m_p3['stayed']}/50 stayed): entered={m_p3['entered']}, exited={m_p3['exited']}")
    print(f"    Top-50 movers cumulative from orig    ({m_cm['stayed']}/50 stayed): entered={m_cm['entered']}, exited={m_cm['exited']}")

    os.makedirs("results", exist_ok=True)
    with open("results/baseline_and_edge_refinements_results.json", "w") as f:
        json.dump({
            "gamma_convolution": g_res,
            "band_edge_mass": e_res,
            "prime_powers_and_p3": p_res,
        }, f, indent=2)
    print(f"\nSaved results/baseline_and_edge_refinements_results.json ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
