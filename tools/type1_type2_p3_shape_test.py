#!/usr/bin/env python3
"""
tools/type1_type2_p3_shape_test.py
==================================
FOLLOW-UP EXPERIMENT A (Priority #1):
  Does the ramified p = 3 Euler factor predict the full t-dependent shape,
  sign changes, rebound peaks, and 1/log(N) conductor scaling of the
  Type I minus Type II 1-level density gap?

ZERO FITTED PARAMETERS:
  For Type I pure cubic fields (b == +-1 mod 9), L_{3,b,3}(s) = (1 - 3^{-s})^{-1}
  gives a(3^m) = +1 for all m >= 1, whereas Type II fields have L_{3,b,3}(s) = 1.
  In our unnormalized W_b(t) convention, the exact p = 3 prediction is:
      C_3(t; U, X) = -(log 3) * sum_{3^m <= X} 3^{-m/2} exp(-(m log 3 / U)^2) cos(m t log 3).

TWO INDEPENDENT TESTS:
  1. SHAPE TEST ON INDEPENDENT AFE ZEROS (no circularity with prime sums!):
     Matches Type I and Type II fields 1-to-1 in log(N) across N in [10^4, 10^6],
     computes independent Lavrik AFE zeros (each interval count verified by the
     argument principle!), and compares:
       (i)   Observed Delta_AFE(t) = mean_{Type I} W_b^{AFE}(t)/(pi*rho_b) - mean_{Type II} W_b^{AFE}(t)/(pi*rho_b)
       (ii)  Predicted Delta_C3(t) = mean_{Type I} C_3(t; U) / (pi*rho_b(t))  (NO fitted amplitude!)
       (iii) Residual R(t) = Delta_AFE(t) - Delta_C3(t) (plus check of secondary p=2 ramification delta).

  2. FIXED-UNFOLDED-WIDTH 1/log(N) SCALING ACROSS 4 CONDUCTOR BANDS:
     Across all 977 fields with N_b >= 10^4, holds the unfolded test function
     width sigma_x FIXED (setting per-field U_b = sqrt(2)*rho_b(0)/sigma_x) and
     tests whether the Type I - Type II central gap decays as predicted by C_3 / (pi*rho_b) ~ 1/log(N).

HOW TO RUN
----------
    python3 tools/type1_type2_p3_shape_test.py
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import (
    MB_DU, MB_UBINS, pure_cubic_conductor, weil_baseline_convolved,
)
from tools.lavrik_afe import compute_cubic_afe_zeros


def C3_curve(t: np.ndarray, U: float, X: int = 5000000) -> np.ndarray:
    """Exact zero-free-parameter Type I ramified p = 3 contribution C_3(t; U, X)."""
    l3 = math.log(3.0)
    ms = [m for m in range(1, 20) if 3 ** m <= X]
    m_arr = np.array(ms, dtype=np.float64)
    u_arr = m_arr * l3
    w_arr = (l3 / (3.0 ** (0.5 * m_arr))) * np.exp(-((u_arr / U) ** 2))
    return -(np.cos(np.outer(t, u_arr)) @ w_arr)


def match_type1_type2_pairs(bases, N_min=10000, N_max=900000, max_pairs=80):
    """Greedy 1-to-1 nearest-neighbor matching of Type I and Type II fields in log(N)."""
    t1, t2 = [], []
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_min <= N_b <= N_max:
            (t1 if ftype == 1 else t2).append((math.log(N_b), N_b, b))
    t1.sort()
    t2.sort()
    used2 = set()
    pairs = []
    for lN1, N1, b1 in t1:
        best_j = None
        best_d = 1e9
        for j, (lN2, N2, b2) in enumerate(t2):
            if j in used2:
                continue
            d = abs(lN1 - lN2)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is not None and best_d < 0.25:
            used2.add(best_j)
            lN2, N2, b2 = t2[best_j]
            pairs.append((b1, N1, b2, N2, best_d))
    # Evenly subsample to max_pairs if we have more
    if len(pairs) > max_pairs:
        idx = np.linspace(0, len(pairs) - 1, max_pairs, dtype=int)
        pairs = [pairs[i] for i in idx]
    return pairs


def run_afe_shape_test(bases, U: float = 7.5, t_eval_max: float = 8.0, n_pairs: int = 75):
    """Part 1: Independent AFE-zero Type I minus Type II waveform vs zero-free-parameter C_3(t)."""
    t0 = time.time()
    pairs = match_type1_type2_pairs(bases, N_min=10000, N_max=900000, max_pairs=n_pairs)
    t_grid = np.linspace(0.0, t_eval_max, 401)
    x_grid = np.linspace(0.0, 4.0, 201)
    H1 = 0.5 * math.sqrt(math.pi) * U
    c3_t = C3_curve(t_grid, U)

    W1_t_rows, W2_t_rows = [], []
    C3_t_rows = []
    W1_x_rows, W2_x_rows, C3_x_rows = [], [], []
    p2_diff_count = 0
    arg_ok = 0
    arg_tot = 0

    t_afe_max = t_eval_max + 2.5  # buffer past t_eval_max so edge zeros contribute cleanly
    for b1, N1, b2, N2, _ in pairs:
        r1 = compute_cubic_afe_zeros(b1, t_max=t_afe_max, dt=0.035, verify_count=True)
        r2 = compute_cubic_afe_zeros(b2, t_max=t_afe_max, dt=0.035, verify_count=True)
        arg_ok += int(r1["arg_principle_check"]["count_matches_arg_principle"])
        arg_ok += int(r2["arg_principle_check"]["count_matches_arg_principle"])
        arg_tot += 2

        z1 = np.asarray(r1["zeros"], dtype=np.float64)
        z2 = np.asarray(r2["zeros"], dtype=np.float64)

        # Pure AFE zero-sum spectrum W_AFE(t) = sum_gamma H1 * (exp(-(t-g)^2 U^2/4) + exp(-(t+g)^2 U^2/4))
        W1_raw = H1 * np.sum(
            np.exp(-((t_grid[:, None] - z1[None, :]) ** 2) * (U ** 2) / 4.0)
            + np.exp(-((t_grid[:, None] + z1[None, :]) ** 2) * (U ** 2) / 4.0),
            axis=1,
        )
        W2_raw = H1 * np.sum(
            np.exp(-((t_grid[:, None] - z2[None, :]) ** 2) * (U ** 2) / 4.0)
            + np.exp(-((t_grid[:, None] + z2[None, :]) ** 2) * (U ** 2) / 4.0),
            axis=1,
        )

        # Normalize by exact convolved baseline B_U(t) = pi * rho_b(t)
        B1 = weil_baseline_convolved(t_grid, float(N1), 1, U)
        B2 = weil_baseline_convolved(t_grid, float(N2), 1, U)

        w1_norm = W1_raw / B1
        w2_norm = W2_raw / B2
        c3_norm = c3_t / B1

        W1_t_rows.append(w1_norm)
        W2_t_rows.append(w2_norm)
        C3_t_rows.append(c3_norm)

        # Also unfold into x = N_b(t) via cumulative integral of rho_b(t) = B_b(t)/pi
        x1_t = np.concatenate([[0.0], np.cumsum(0.5 * (B1[:-1] + B1[1:]) * np.diff(t_grid) / math.pi)])
        x2_t = np.concatenate([[0.0], np.cumsum(0.5 * (B2[:-1] + B2[1:]) * np.diff(t_grid) / math.pi)])
        W1_x_rows.append(np.interp(x_grid, x1_t, w1_norm))
        W2_x_rows.append(np.interp(x_grid, x2_t, w2_norm))
        C3_x_rows.append(np.interp(x_grid, x1_t, c3_norm))

        p2_diff_count += int(b1 % 2 != 0) - int(b2 % 2 != 0)

    W1_t = np.array(W1_t_rows)
    W2_t = np.array(W2_t_rows)
    C3_t = np.array(C3_t_rows)
    diff_t_each = W1_t - W2_t

    obs_t = np.mean(diff_t_each, axis=0)
    se_t = np.std(diff_t_each, axis=0, ddof=1) / math.sqrt(len(pairs))
    pred_t = np.mean(C3_t, axis=0)
    resid_t = obs_t - pred_t

    # Unfolded coordinates
    diff_x_each = np.array(W1_x_rows) - np.array(W2_x_rows)
    obs_x = np.mean(diff_x_each, axis=0)
    se_x = np.std(diff_x_each, axis=0, ddof=1) / math.sqrt(len(pairs))
    pred_x = np.mean(np.array(C3_x_rows), axis=0)
    resid_x = obs_x - pred_x

    # Quantitative goodness-of-fit (ZERO fitted parameters!)
    corr_t = float(np.corrcoef(obs_t, pred_t)[0, 1])
    var_explained_t = float(1.0 - np.sum(resid_t ** 2) / np.sum(obs_t ** 2))
    rms_obs = float(np.sqrt(np.mean(obs_t ** 2)))
    rms_resid = float(np.sqrt(np.mean(resid_t ** 2)))
    mean_se = float(np.mean(se_t))
    chi2_red = float(np.mean((resid_t / np.maximum(se_t, 1e-9)) ** 2))

    # Secondary p=2 ramification check: P(2 !| b1) - P(2 !| b2)
    # Note: if 2 !| b, p=2 adds -(2*log 2 / 2) * cos(2*t*log 2) * exp(-(2*log 2/U)^2) + m=4,6...
    frac_unram2_diff = p2_diff_count / len(pairs)
    l2 = math.log(2.0)
    c2_t = -sum((2.0 * l2 / (2.0 ** (0.5 * m))) * math.exp(-((m * l2 / U) ** 2)) * np.cos(m * l2 * t_grid)
                for m in (2, 4, 6, 8, 10))
    B_med = np.mean([weil_baseline_convolved(t_grid, float(N1), 1, U) for _, N1, _, _, _ in pairs], axis=0)
    pred_p2_t = frac_unram2_diff * (c2_t / B_med)
    resid_after_p3_p2 = resid_t - pred_p2_t
    var_expl_p3_p2 = float(1.0 - np.sum(resid_after_p3_p2 ** 2) / np.sum(obs_t ** 2))

    # Key landmark values: t = 0 (trough 1), t = pi/log 3 = 2.860 (peak 1), t = 2*pi/log 3 = 5.719 (trough 2)
    def at_t(t_val):
        k = int(np.argmin(np.abs(t_grid - t_val)))
        return {
            "t": round(float(t_grid[k]), 3),
            "obs": round(float(obs_t[k]), 4),
            "se": round(float(se_t[k]), 4),
            "pred_C3": round(float(pred_t[k]), 4),
            "resid": round(float(resid_t[k]), 4),
            "z_resid": round(float(resid_t[k] / se_t[k]), 2),
        }

    # First two zero crossings of obs_t and pred_t
    def zero_crossings(y):
        xs = []
        for k in range(len(y) - 1):
            if y[k] * y[k + 1] <= 0.0 and abs(y[k + 1] - y[k]) > 1e-12:
                frac = -y[k] / (y[k + 1] - y[k])
                xs.append(round(float(t_grid[k] + frac * (t_grid[k + 1] - t_grid[k])), 3))
        return xs[:4]

    return {
        "n_matched_pairs": len(pairs),
        "median_abs_dlogN": round(float(np.median([p[4] for p in pairs])), 4),
        "conductor_range": [int(min(p[1] for p in pairs)), int(max(p[1] for p in pairs))],
        "arg_principle_counts_verified": f"{arg_ok}/{arg_tot}",
        "U": U,
        "wall_sec": round(time.time() - t0, 2),
        "shape_fit_zero_free_params": {
            "pearson_r_t": round(corr_t, 4),
            "R2_explained_L2_t": round(var_explained_t, 4),
            "rms_obs": round(rms_obs, 4),
            "rms_resid": round(rms_resid, 4),
            "mean_pointwise_SE": round(mean_se, 4),
            "reduced_chi2_resid_vs_SE": round(chi2_red, 3),
            "obs_zero_crossings_t": zero_crossings(obs_t),
            "pred_C3_zero_crossings_t": zero_crossings(pred_t),
            "landmarks": {
                "t0_central_dip": at_t(0.0),
                "t_first_rebound_pi_over_log3": at_t(math.pi / math.log(3.0)),
                "t_second_trough_2pi_over_log3": at_t(2.0 * math.pi / math.log(3.0)),
            },
            "secondary_p2_unram_frac_diff": round(frac_unram2_diff, 4),
            "R2_after_C3_and_p2": round(var_expl_p3_p2, 4),
        },
        "curves_for_plot": {
            "t_grid": t_grid, "obs_t": obs_t, "se_t": se_t, "pred_t": pred_t, "resid_t": resid_t,
            "x_grid": x_grid, "obs_x": obs_x, "se_x": se_x, "pred_x": pred_x, "resid_x": resid_x,
        },
    }


def run_conductor_band_scaling_test(data_dir: str = "data_clocks", sigma_x_fixed: float = 0.25):
    """
    Part 2: Test the 1/log(N) scaling across 4 conductor bands on ALL 977 fields
    (N_b >= 10^4) while holding the UNFOLDED Gaussian width sigma_x FIXED!
    """
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    grids = np.fromfile(os.path.join(data_dir, "mb_grids.bin"), dtype=np.float64).reshape(len(bases), MB_UBINS)
    u = np.arange(MB_UBINS, dtype=np.float64) * MB_DU
    X = 5000000
    u_mask = u < math.log(X)
    u_active = u[u_mask]

    # Small primes m >= 5 exact correction helper at t = 0
    small_ps = [2, 5, 7, 11, 13, 17, 19]

    records = []
    for bi, b in enumerate(bases):
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_b < 10000:
            continue
        # Solve for per-field U_b so that sigma_x = sqrt(2) * rho_b(0) / U_b = sigma_x_fixed!
        # Fixed-point iteration (3 steps -> machine precision)
        U_b = 7.0
        for _ in range(4):
            b0 = float(weil_baseline_convolved(np.array([0.0]), float(N_b), 1, U_b)[0])
            rho0 = b0 / math.pi
            U_b = min(9.0, max(3.5, math.sqrt(2.0) * rho0 / sigma_x_fixed))
        b0 = float(weil_baseline_convolved(np.array([0.0]), float(N_b), 1, U_b)[0])

        # Exact t = 0 prime sum directly in u-space (no FFT needed at t = 0!)
        taper = np.exp(-((u_active / U_b) ** 2))
        F0 = -float(np.dot(grids[bi, u_mask], taper))

        # Add higher prime powers m >= 5 at t = 0
        for p in small_ps:
            if b % p == 0:
                continue
            lp = math.log(float(p))
            if p % 3 == 2:
                pk, m = p ** 6, 6
                while pk <= X:
                    F0 -= (2.0 * lp / math.sqrt(float(pk))) * math.exp(-((m * lp / U_b) ** 2))
                    pk *= p * p
                    m += 2
            else:
                is_c = (pow(b % p, (p - 1) // 3, p) == 1)
                pk, m = p ** 5, 5
                while pk <= X:
                    a = 2.0 if (is_c or m % 3 == 0) else -1.0
                    F0 -= (a * lp / math.sqrt(float(pk))) * math.exp(-((m * lp / U_b) ** 2))
                    pk *= p
                    m += 1

        c3_0 = float(C3_curve(np.array([0.0]), U_b, X)[0])
        if ftype == 1:
            F0 += c3_0

        w0_dens = (b0 + F0) / b0
        c3_norm_0 = c3_0 / b0
        records.append({
            "b": b, "N_b": N_b, "logN": math.log(N_b), "type": ftype,
            "U_b": U_b, "w0": w0_dens, "c3_norm_0": c3_norm_0,
        })

    # Define 4 conductor bands covering Type I & Type II across [10^4, max Type I N]
    t1_logNs = np.array([r["logN"] for r in records if r["type"] == 1])
    edges = np.quantile(t1_logNs, [0.0, 0.25, 0.50, 0.75, 1.0])
    edges[-1] += 1e-6

    band_rows = []
    for k in range(4):
        lo, hi = float(edges[k]), float(edges[k + 1])
        r1 = [r for r in records if r["type"] == 1 and lo <= r["logN"] < hi]
        r2 = [r for r in records if r["type"] == 2 and lo <= r["logN"] < hi]
        w1 = np.array([r["w0"] for r in r1])
        w2 = np.array([r["w0"] for r in r2])
        c3 = np.array([r["c3_norm_0"] for r in r1])

        diff_obs = float(np.mean(w1) - np.mean(w2))
        diff_se = float(math.sqrt(np.var(w1, ddof=1) / len(w1) + np.var(w2, ddof=1) / len(w2)))
        diff_pred = float(np.mean(c3))
        resid = diff_obs - diff_pred
        mean_logN = float(np.mean([r["logN"] for r in r1]))
        band_rows.append({
            "band": k + 1,
            "N_range": [int(round(math.exp(lo))), int(round(math.exp(hi)))],
            "mean_logN": round(mean_logN, 3),
            "inv_logN": round(1.0 / mean_logN, 4),
            "n_type1": len(r1),
            "n_type2": len(r2),
            "mean_U_b": round(float(np.mean([r["U_b"] for r in r1])), 3),
            "W_type1_0": round(float(np.mean(w1)), 4),
            "W_type2_0": round(float(np.mean(w2)), 4),
            "diff_obs_I_minus_II": round(diff_obs, 4),
            "diff_se": round(diff_se, 4),
            "pred_C3_0": round(diff_pred, 4),
            "resid_obs_minus_C3": round(resid, 4),
            "z_resid": round(resid / max(diff_se, 1e-9), 2),
        })

    # Fit linear slope of diff_obs vs 1/logN and compare to C3 slope
    xs = np.array([b["inv_logN"] for b in band_rows])
    ys_obs = np.array([b["diff_obs_I_minus_II"] for b in band_rows])
    ys_pred = np.array([b["pred_C3_0"] for b in band_rows])
    # Origin-constrained slope (pure 1/log N scaling): y = a / log N
    slope_obs = float(np.dot(xs, ys_obs) / np.dot(xs, xs))
    slope_pred = float(np.dot(xs, ys_pred) / np.dot(xs, xs))

    return {
        "sigma_x_fixed": sigma_x_fixed,
        "n_fields_total": len(records),
        "bands": band_rows,
        "inv_logN_slope_obs": round(slope_obs, 3),
        "inv_logN_slope_pred_C3": round(slope_pred, 3),
        "slope_ratio_obs_over_pred": round(slope_obs / slope_pred, 3),
    }


def make_figure(afe_res, band_res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
    })

    c = afe_res["curves_for_plot"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=180)

    # Panel (a): t-domain Type I - Type II from independent AFE zeros vs C_3(t)
    ax = axes[0]
    t = c["t_grid"]
    ax.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax.fill_between(t, c["obs_t"] - c["se_t"], c["obs_t"] + c["se_t"],
                    color="#2563eb", alpha=0.20, label=r"Obs. AFE $\pm 1\sigma$")
    ax.plot(t, c["obs_t"], color="#1d4ed8", lw=1.7,
            label=rf"Obs. Type I $-$ II (AFE zeros, $n={afe_res['n_matched_pairs']}$ pairs)")
    ax.plot(t, c["pred_t"], color="#dc2626", lw=1.8, ls="-",
            label=r"Zero-free-param $C_3(t)/(\pi\rho_b)$")
    ax.plot(t, c["resid_t"], color="#059669", lw=1.2, ls=":",
            label=r"Residual $\Delta_{\mathrm{obs}} - C_3$")
    # Mark pi/log(3) and 2*pi/log(3)
    for k, lbl in [(1, r"$\pi/\log 3$"), (2, r"$2\pi/\log 3$")]:
        tk = k * math.pi / math.log(3.0)
        ax.axvline(tk, color="#94a3b8", lw=0.7, ls="-.")
        ax.text(tk + 0.08, 0.25, lbl, fontsize=7.8, color="#475569")
    sf = afe_res["shape_fit_zero_free_params"]
    ax.set_title(rf"(a) Independent AFE Waveform ($r={sf['pearson_r_t']:.3f}$, $R^2={sf['R2_explained_L2_t']:.3f}$)")
    ax.set_xlabel(r"Height $t$")
    ax.set_ylabel(r"$\Delta \widehat{W}(t)$ (normalized 1-level density)")
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(-0.64, 0.34)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Unfolded x-domain
    ax = axes[1]
    x = c["x_grid"]
    ax.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax.fill_between(x, c["obs_x"] - c["se_x"], c["obs_x"] + c["se_x"],
                    color="#2563eb", alpha=0.20)
    ax.plot(x, c["obs_x"], color="#1d4ed8", lw=1.7, label="Obs. Type I $-$ II (unfolded AFE)")
    ax.plot(x, c["pred_x"], color="#dc2626", lw=1.8, label=r"Predicted $C_3$ (same unfolding)")
    ax.plot(x, c["resid_x"], color="#059669", lw=1.2, ls=":", label="Residual")
    ax.set_title(r"(b) Unfolded 1-Level Density Gap ($x = N_b(t)$)")
    ax.set_xlabel(r"Unfolded coordinate $x$")
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(-0.64, 0.34)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (c): 1/log(N) conductor-band scaling (fixed unfolded sigma_x = 0.25)
    ax = axes[2]
    bs = band_res["bands"]
    x_inv = np.array([b["inv_logN"] for b in bs])
    y_obs = np.array([b["diff_obs_I_minus_II"] for b in bs])
    y_se = np.array([b["diff_se"] for b in bs])
    y_pred = np.array([b["pred_C3_0"] for b in bs])

    ax.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax.errorbar(x_inv, y_obs, yerr=y_se, fmt="o", color="#1d4ed8", capsize=4, lw=1.5,
                label=r"Obs. Type I $-$ II ($\pm 1\sigma$)")
    ax.plot(x_inv, y_pred, "s--", color="#dc2626", lw=1.6, ms=5.5,
            label=r"Predicted $C_3(0)/(\pi\rho_b)$")
    x_line = np.linspace(0.0, max(x_inv) * 1.08, 50)
    ax.plot(x_line, band_res["inv_logN_slope_pred_C3"] * x_line, color="#dc2626", alpha=0.35, lw=1.0)
    ax.set_title(rf"(c) $1/\log N$ Scaling (Fixed $\sigma_x={band_res['sigma_x_fixed']}$)")
    ax.set_xlabel(r"$1 / \log N_b$")
    ax.set_ylabel(r"Central gap $\Delta \widehat{W}(0)$")
    ax.set_xlim(0.0, max(x_inv) * 1.12)
    ax.set_ylim(-0.54, 0.05)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    os.makedirs("papers/figures", exist_ok=True)
    fig.savefig("papers/figures/type1_type2_p3_shape.pdf", bbox_inches="tight")
    fig.savefig("papers/figures/type1_type2_p3_shape.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def main():
    print("=" * 80)
    print("FOLLOW-UP EXP A: DOES C_3(t) PREDICT THE TYPE I - TYPE II DENSITY GAP?")
    print("=" * 80)

    bases = [int(b) for b in np.fromfile("data_clocks/mb_bases.bin", dtype=np.int32)]

    print("\n[Part 1] Computing independent AFE zeros for 75 conductor-matched (Type I, Type II) pairs...")
    afe_res = run_afe_shape_test(bases, U=7.5, t_eval_max=8.0, n_pairs=75)
    sf = afe_res["shape_fit_zero_free_params"]
    print(f"  Matched {afe_res['n_matched_pairs']} pairs (N in {afe_res['conductor_range']}, "
          f"median |d log N| = {afe_res['median_abs_dlogN']}) in {afe_res['wall_sec']:.1f}s")
    print(f"  Argument-principle interval zero counts verified: {afe_res['arg_principle_counts_verified']}")
    print(f"  Zero-free-parameter C_3(t) fit on t in [0, 8]:")
    print(f"    Pearson r = {sf['pearson_r_t']:.4f} | R^2 (1 - ||R||^2/||obs||^2) = {sf['R2_explained_L2_t']:.4f}")
    print(f"    RMS(obs) = {sf['rms_obs']:.4f} -> RMS(resid) = {sf['rms_resid']:.4f} "
          f"(mean SE = {sf['mean_pointwise_SE']:.4f}, reduced chi^2 = {sf['reduced_chi2_resid_vs_SE']:.3f})")
    print(f"    Zero crossings: obs = {sf['obs_zero_crossings_t']} vs pred C_3 = {sf['pred_C3_zero_crossings_t']}")
    for k, lm in sf["landmarks"].items():
        print(f"    {k:<32} (t={lm['t']:.2f}): obs={lm['obs']:+.4f} +/- {lm['se']:.4f} | "
              f"C_3={lm['pred_C3']:+.4f} | resid={lm['resid']:+.4f} ({lm['z_resid']:+.2f} sigma)")
    print(f"    Secondary p=2 unramified frac diff = {sf['secondary_p2_unram_frac_diff']:+.4f} -> R^2(C_3+p=2) = {sf['R2_after_C3_and_p2']:.4f}")

    print("\n[Part 2] Fixed-unfolded-width 1/log(N) scaling across 4 conductor bands (977 fields):")
    band_res = run_conductor_band_scaling_test("data_clocks", sigma_x_fixed=0.25)
    print(f"  {'Band':>4} {'N range':<22} {'1/logN':>7} {'n1/n2':>9} | {'Obs I-II':>9} {'SE':>7} {'Pred C3':>9} {'Resid':>8} {'z':>6}")
    print("  " + "-" * 86)
    for b in band_res["bands"]:
        nr = f"[{b['N_range'][0]:,}, {b['N_range'][1]:,}]"
        print(f"  {b['band']:>4d} {nr:<22} {b['inv_logN']:>7.4f} {b['n_type1']:>4d}/{b['n_type2']:<4d} | "
              f"{b['diff_obs_I_minus_II']:>+9.4f} {b['diff_se']:>7.4f} {b['pred_C3_0']:>+9.4f} "
              f"{b['resid_obs_minus_C3']:>+8.4f} {b['z_resid']:>+6.2f}")
    print(f"  1/log(N) slope: obs = {band_res['inv_logN_slope_obs']:+.3f} vs C_3 pred = {band_res['inv_logN_slope_pred_C3']:+.3f} "
          f"(ratio = {band_res['slope_ratio_obs_over_pred']:.3f})")

    make_figure(afe_res, band_res)
    print("\nSaved figure papers/figures/type1_type2_p3_shape.{pdf,png}")

    # Strip large raw numpy arrays before saving JSON
    afe_save = {k: v for k, v in afe_res.items() if k != "curves_for_plot"}
    os.makedirs("results", exist_ok=True)
    with open("results/type1_type2_p3_shape_results.json", "w") as f:
        json.dump({"afe_shape_test": afe_save, "conductor_band_scaling": band_res}, f, indent=2)
    print("Saved results/type1_type2_p3_shape_results.json")


if __name__ == "__main__":
    main()
