#!/usr/bin/env python3
"""
tools/positivity_scale_test.py
==============================
FOLLOW-UP EXPERIMENT 2:
  1. Exact Quantitative Near-Saturation of the Weil Positivity Bound at t = 0:
       Positivity W_I(0) >= 0 requires Delta_{I-II}(0) >= -W_II(0), so the
       minimum allowed compensation from p != 3 is R_min = -C_3(0) - W_II(0),
       and the exact excess above minimum is R_obs - R_min == W_I(0)!
  2. Decisive Conductor-Scale vs. Taper-Scale Test:
       Bins each field's Type I - Type II prime compensation at t = 0 by:
         (a) Conductor-scaled coordinate  v = log(p) / log(N_b)
         (b) Taper-scaled coordinate      w = log(p) / U
       across 3 well-separated conductor bands AND varying U in {4.5, 6.0, 7.5, 9.0}
       WITHIN each conductor band!
       - A genuine conductor-scale phenomenon (p ~ sqrt(N_b)) stays anchored near
         v ~ 1/2 as both N_b and U vary (while w shifts as (log N_b / U) * v).
       - A Gaussian-taper artifact tracks w = log(p)/U (while v shifts with U/log N_b).

HOW TO RUN
----------
    python3 tools/positivity_scale_test.py
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import MB_DU, MB_UBINS, pure_cubic_conductor, weil_baseline_convolved
from tools.type1_type2_p3_shape_test import C3_curve, match_type1_type2_pairs
from tools.lavrik_afe import compute_cubic_afe_zeros


def run_positivity_saturation_exact(bases, U: float = 7.5, n_pairs: int = 75):
    """Exact measurement of W_I(0), W_II(0), C_3(0), R_min, R_obs, and excess = W_I(0) on independent AFE zeros."""
    pairs = match_type1_type2_pairs(bases, N_min=10000, N_max=900000, max_pairs=n_pairs)
    H1 = 0.5 * math.sqrt(math.pi) * U
    c3_0 = float(C3_curve(np.array([0.0]), U)[0])

    w1_vals, w2_vals, c3_norms = [], [], []
    for b1, N1, b2, N2, _ in pairs:
        # Only need t_max = 3.0 to evaluate W_AFE(0; U=7.5) to < 1e-12!
        r1 = compute_cubic_afe_zeros(b1, t_max=3.0, dt=0.03)
        r2 = compute_cubic_afe_zeros(b2, t_max=3.0, dt=0.03)
        z1 = np.asarray(r1["zeros"], dtype=np.float64)
        z2 = np.asarray(r2["zeros"], dtype=np.float64)
        B1 = float(weil_baseline_convolved(np.array([0.0]), float(N1), 1, U)[0])
        B2 = float(weil_baseline_convolved(np.array([0.0]), float(N2), 1, U)[0])
        W1_0 = float(np.sum(2.0 * H1 * np.exp(-((z1 * U) ** 2) / 4.0))) / B1
        W2_0 = float(np.sum(2.0 * H1 * np.exp(-((z2 * U) ** 2) / 4.0))) / B2
        w1_vals.append(W1_0)
        w2_vals.append(W2_0)
        c3_norms.append(c3_0 / B1)

    w1 = np.array(w1_vals)
    w2 = np.array(w2_vals)
    c3 = np.array(c3_norms)
    n = len(pairs)

    mean_w1 = float(np.mean(w1))
    se_w1 = float(np.std(w1, ddof=1) / math.sqrt(n))
    mean_w2 = float(np.mean(w2))
    se_w2 = float(np.std(w2, ddof=1) / math.sqrt(n))
    mean_c3 = float(np.mean(c3))

    # Positivity bound: Delta_{I-II}(0) = W_I(0) - W_II(0) >= -W_II(0)
    # Required compensation from p != 3: R_min = -C_3 - W_II(0)
    # Observed compensation: R_obs = (W_I(0) - W_II(0)) - C_3 = R_min + W_I(0)
    r_min = -mean_c3 - mean_w2
    r_obs = (mean_w1 - mean_w2) - mean_c3
    se_diff = float(np.std(w1 - w2, ddof=1) / math.sqrt(n))
    frac_saturated = r_min / r_obs if r_obs > 0 else 0.0

    return {
        "n_pairs": n,
        "U": U,
        "W_TypeI_AFE_0": round(mean_w1, 5),
        "W_TypeI_SE": round(se_w1, 5),
        "W_TypeII_AFE_0": round(mean_w2, 5),
        "W_TypeII_SE": round(se_w2, 5),
        "Delta_obs_I_minus_II_0": round(mean_w1 - mean_w2, 5),
        "Delta_obs_SE": round(se_diff, 5),
        "C3_pred_0": round(mean_c3, 5),
        "positivity_min_required_comp_Rmin": round(r_min, 5),
        "observed_comp_Robs": round(r_obs, 5),
        "excess_above_positivity_bound_eq_W1": round(r_obs - r_min, 5),
        "saturation_ratio_Rmin_over_Robs": round(frac_saturated, 4),
    }


def run_v_vs_w_scale_test(data_dir: str = "data_clocks"):
    """
    Bin Type I - Type II prime compensation (p != 3) at t = 0 by:
      - v = log(p) / log(N_b)  (conductor scale: p ~ sqrt(N_b) => v = 0.5)
      - w = log(p) / U         (taper scale)
    across 3 conductor bands AND varying U in {4.5, 6.0, 7.5, 9.0} within each band!
    """
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    grids = np.fromfile(os.path.join(data_dir, "mb_grids.bin"), dtype=np.float64).reshape(len(bases), MB_UBINS)
    b2i = {b: i for i, b in enumerate(bases)}

    u_arr = np.arange(MB_UBINS, dtype=np.float64) * MB_DU
    X = 5000000
    u_active = u_arr < math.log(X)

    # 3 well-separated conductor bands spanning 3 orders of magnitude
    bands_def = [
        ("Low-N [1e4, 2e5]",    10000,   200000),
        ("Mid-N [2e5, 1.5e6]",  200000,  1500000),
        ("High-N [1.5e6, 1e7]", 1500000, 10000000),
    ]
    U_list = [4.5, 6.0, 7.5, 9.0]

    # Fine bins for computing exact center-of-mass and smooth profiles
    v_edges = np.array([0.0, 0.20, 0.35, 0.45, 0.55, 0.65, 0.80, 1.00, 1.50])
    v_mids = 0.5 * (v_edges[:-1] + v_edges[1:])
    w_edges = np.array([0.0, 0.35, 0.60, 0.85, 1.10, 1.40, 1.80, 2.40, 3.50])
    w_mids = 0.5 * (w_edges[:-1] + w_edges[1:])

    results = []
    plot_data = {}

    for band_label, N_lo, N_hi in bands_def:
        # Match Type I and Type II fields 1-to-1 in log(N) inside this conductor band!
        pairs = match_type1_type2_pairs(bases, N_min=N_lo, N_max=N_hi, max_pairs=120)
        mean_logN = float(np.mean([math.log(p[1]) for p in pairs]))

        band_u_rows = []
        for U in U_list:
            taper = np.exp(-((u_arr / U) ** 2))
            taper[~u_active] = 0.0

            v_prof_pairs = []
            w_prof_pairs = []
            tot_comp_pairs = []

            for b1, N1, b2, N2, _ in pairs:
                lN1 = math.log(float(N1))
                lN2 = math.log(float(N2))
                B1 = float(weil_baseline_convolved(np.array([0.0]), float(N1), 1, U)[0])
                B2 = float(weil_baseline_convolved(np.array([0.0]), float(N2), 1, U)[0])

                # Weighted prime-side contribution in W_b(0) = B_b(0) - sum_u grid[u]*taper[u]
                # So the prime-side term contributing to W_b(0)/B_b(0) is -grid * taper / B_b
                c1 = -(grids[b2i[b1]] * taper) / B1
                c2 = -(grids[b2i[b2]] * taper) / B2

                # Bin into v = u / log(N_b)
                v1_bin = np.histogram(u_arr / lN1, bins=v_edges, weights=c1)[0]
                v2_bin = np.histogram(u_arr / lN2, bins=v_edges, weights=c2)[0]
                v_prof_pairs.append(v1_bin - v2_bin)

                # Bin into w = u / U
                w1_bin = np.histogram(u_arr / U, bins=w_edges, weights=c1)[0]
                w2_bin = np.histogram(u_arr / U, bins=w_edges, weights=c2)[0]
                w_prof_pairs.append(w1_bin - w2_bin)

                tot_comp_pairs.append(float(np.sum(c1) - np.sum(c2)))

            v_arr = np.array(v_prof_pairs)
            w_arr = np.array(w_prof_pairs)
            v_mean = np.mean(v_arr, axis=0)
            v_se = np.std(v_arr, axis=0, ddof=1) / math.sqrt(len(pairs))
            w_mean = np.mean(w_arr, axis=0)
            w_se = np.std(w_arr, axis=0, ddof=1) / math.sqrt(len(pairs))

            # Center of mass of positive compensating weight (clipped at >= 0 to measure where compensation sits)
            v_pos = np.maximum(v_mean, 0.0)
            w_pos = np.maximum(w_mean, 0.0)
            v_com = float(np.sum(v_mids * v_pos) / max(np.sum(v_pos), 1e-12))
            w_com = float(np.sum(w_mids * w_pos) / max(np.sum(w_pos), 1e-12))
            v_peak = float(v_mids[int(np.argmax(v_mean))])
            w_peak = float(w_mids[int(np.argmax(w_mean))])

            # Also exact unbinned mean v = (sum_u (u/logN) * diff) / sum_u diff over u >= log(10)
            # and fraction of total positive compensation sitting in v in [0.35, 0.65]
            frac_v_mid = float(np.sum(v_pos[(v_mids >= 0.35) & (v_mids <= 0.65)]) / max(np.sum(v_pos), 1e-12))
            tot_c = float(np.mean(tot_comp_pairs))
            tot_se = float(np.std(tot_comp_pairs, ddof=1) / math.sqrt(len(pairs)))

            # Compare with exact C_3(0)/B_1(0) in this band and U
            c3_0 = float(C3_curve(np.array([0.0]), U)[0])
            c3_norm = float(np.mean([c3_0 / float(weil_baseline_convolved(np.array([0.0]), float(p[1]), 1, U)[0]) for p in pairs]))

            row = {
                "band": band_label,
                "n_pairs": len(pairs),
                "mean_logN": round(mean_logN, 3),
                "U": U,
                "total_comp_p_ne_3": round(tot_c, 4),
                "total_comp_SE": round(tot_se, 4),
                "C3_norm_0": round(c3_norm, 4),
                "v_com": round(v_com, 4),
                "v_peak_bin_mid": round(v_peak, 3),
                "frac_pos_comp_in_v_0p35_0p65": round(frac_v_mid, 3),
                "w_com": round(w_com, 4),
                "w_peak_bin_mid": round(w_peak, 3),
                "v_profile": [round(float(x), 4) for x in v_mean],
                "v_profile_se": [round(float(x), 4) for x in v_se],
                "w_profile": [round(float(x), 4) for x in w_mean],
            }
            band_u_rows.append(row)
            plot_data[(band_label, U)] = (v_mean, v_se, w_mean, w_se, v_com, w_com)

        results.append({
            "band": band_label,
            "n_pairs": len(pairs),
            "mean_logN": round(mean_logN, 3),
            "by_U": band_u_rows,
        })

    # Summary stability metric across ALL 12 (band, U) cells: CV(v_com) vs CV(w_com)!
    all_v = np.array([r["v_com"] for b in results for r in b["by_U"]])
    all_w = np.array([r["w_com"] for b in results for r in b["by_U"]])
    cv_v = float(np.std(all_v, ddof=1) / np.mean(all_v))
    cv_w = float(np.std(all_w, ddof=1) / np.mean(all_w))

    return {
        "v_edges": v_edges.tolist(),
        "v_mids": v_mids.tolist(),
        "w_edges": w_edges.tolist(),
        "w_mids": w_mids.tolist(),
        "bands": results,
        "global_summary": {
            "v_com_mean_std_across_12_cells": [round(float(np.mean(all_v)), 4), round(float(np.std(all_v, ddof=1)), 4)],
            "v_com_CV": round(cv_v, 4),
            "w_com_mean_std_across_12_cells": [round(float(np.mean(all_w)), 4), round(float(np.std(all_w, ddof=1)), 4)],
            "w_com_CV": round(cv_w, 4),
        },
    }, plot_data


def make_figure(scale_res, plot_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.2,
        "legend.fontsize": 8.0,
    })

    v_mids = np.array(scale_res["v_mids"])
    w_mids = np.array(scale_res["w_mids"])
    bands = [b["band"] for b in scale_res["bands"]]
    U_list = [4.5, 6.0, 7.5, 9.0]
    u_colors = {4.5: "#dc2626", 6.0: "#d97706", 7.5: "#2563eb", 9.0: "#059669"}

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.6), dpi=180)
    for col, bl in enumerate(bands):
        # Top row: binned in v = log(p) / log(N_b)
        ax_v = axes[0, col]
        ax_v.axhline(0.0, color="#64748b", lw=0.8, ls="--")
        ax_v.axvline(0.5, color="#0f172a", lw=1.0, ls=":", alpha=0.7, label=r"$v = 1/2\;(p=\sqrt{N_b})$")
        for U in U_list:
            vm, vse, _, _, vcom, _ = plot_data[(bl, U)]
            ax_v.plot(v_mids, vm, "o-", color=u_colors[U], lw=1.5, ms=4,
                      label=rf"$U={U}$ ($\bar{{v}}={vcom:.2f}$)")
        ax_v.set_title(f"{bl}\n(Conductor scale $v = \\log p / \\log N_b$)")
        ax_v.set_xlabel(r"$v = \log p / \log N_b$")
        if col == 0:
            ax_v.set_ylabel(r"Type I $-$ II comp. per bin")
        ax_v.set_xlim(0.0, 1.35)
        ax_v.legend(loc="upper right", frameon=True, framealpha=0.9)
        ax_v.grid(True, alpha=0.25)

        # Bottom row: binned in w = log(p) / U
        ax_w = axes[1, col]
        ax_w.axhline(0.0, color="#64748b", lw=0.8, ls="--")
        for U in U_list:
            _, _, wm, wse, _, wcom = plot_data[(bl, U)]
            ax_w.plot(w_mids, wm, "s-", color=u_colors[U], lw=1.5, ms=4,
                      label=rf"$U={U}$ ($\bar{{w}}={wcom:.2f}$)")
        ax_w.set_title(r"(Taper scale $w = \log p / U$)")
        ax_w.set_xlabel(r"$w = \log p / U$")
        if col == 0:
            ax_w.set_ylabel(r"Type I $-$ II comp. per bin")
        ax_w.set_xlim(0.0, 3.0)
        ax_w.legend(loc="upper right", frameon=True, framealpha=0.9)
        ax_w.grid(True, alpha=0.25)

    plt.tight_layout()
    os.makedirs("papers/figures", exist_ok=True)
    fig.savefig("papers/figures/positivity_scale_v_vs_w.pdf", bbox_inches="tight")
    fig.savefig("papers/figures/positivity_scale_v_vs_w.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def main():
    t0 = time.time()
    print("=" * 88)
    print("FOLLOW-UP EXP 2: POSITIVITY BOUND NEAR-SATURATION & v = log(p)/log(N) vs w = log(p)/U")
    print("=" * 88)

    bases = [int(b) for b in np.fromfile("data_clocks/mb_bases.bin", dtype=np.int32)]

    print("\n[1] Exact Weil Positivity Bound Near-Saturation on 75 Conductor-Matched AFE Pairs (U=7.5):")
    sat = run_positivity_saturation_exact(bases, U=7.5, n_pairs=75)
    print(f"  W_TypeII^{{AFE}}(0)                  = {sat['W_TypeII_AFE_0']:.5f} +/- {sat['W_TypeII_SE']:.5f}")
    print(f"  W_TypeI^{{AFE}}(0)                   = {sat['W_TypeI_AFE_0']:.5f} +/- {sat['W_TypeI_SE']:.5f}")
    print(f"  C_3(0) / (pi*rho_b)                = {sat['C3_pred_0']:+.5f}")
    print(f"  Positivity min compensation R_min  = {sat['positivity_min_required_comp_Rmin']:+.5f}  (= -C_3 - W_II)")
    print(f"  Observed compensation R_obs        = {sat['observed_comp_Robs']:+.5f} +/- {sat['Delta_obs_SE']:.5f}")
    print(f"  Excess above positivity wall       = {sat['excess_above_positivity_bound_eq_W1']:+.5f}  (== W_I(0) -> {100*sat['saturation_ratio_Rmin_over_Robs']:.2f}% saturated!)")

    print("\n[2] Decisive Scale Test: v = log(p)/log(N_b) vs. w = log(p)/U across 3 Conductor Bands x 4 U values:")
    scale_res, plot_data = run_v_vs_w_scale_test("data_clocks")
    print(f"  {'Band':<21} {'U':>4} {'Pairs':>5} {'<logN>':>6} | {'Comp(p!=3)':>11} {'C3(0)':>8} | {'v_com':>6} {'v[0.35-0.65]':>12} | {'w_com':>6}")
    print("  " + "-" * 96)
    for b in scale_res["bands"]:
        for r in b["by_U"]:
            print(f"  {r['band']:<21} {r['U']:>4.1f} {r['n_pairs']:>5d} {r['mean_logN']:>6.2f} | "
                  f"{r['total_comp_p_ne_3']:>+11.4f} {r['C3_norm_0']:>+8.4f} | "
                  f"{r['v_com']:>6.3f} {100*r['frac_pos_comp_in_v_0p35_0p65']:>11.1f}% | {r['w_com']:>6.3f}")

    gs = scale_res["global_summary"]
    print(f"\n  Global Stability Across All 12 (Band x U) Cells:")
    print(f"    Conductor scale v = log(p)/log(N_b): mean = {gs['v_com_mean_std_across_12_cells'][0]:.4f} +/- {gs['v_com_mean_std_across_12_cells'][1]:.4f}  (CV = {100*gs['v_com_CV']:.1f}%)")
    print(f"    Taper scale     w = log(p)/U:        mean = {gs['w_com_mean_std_across_12_cells'][0]:.4f} +/- {gs['w_com_mean_std_across_12_cells'][1]:.4f}  (CV = {100*gs['w_com_CV']:.1f}%)")

    make_figure(scale_res, plot_data)
    print("\nSaved figure papers/figures/positivity_scale_v_vs_w.{pdf,png}")

    os.makedirs("results", exist_ok=True)
    with open("results/positivity_scale_test_results.json", "w") as f:
        json.dump({
            "positivity_saturation_exact": sat,
            "v_vs_w_scale_test": scale_res,
            "wall_sec": round(time.time() - t0, 2),
        }, f, indent=2)
    print(f"Saved results/positivity_scale_test_results.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
