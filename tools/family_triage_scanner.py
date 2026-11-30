#!/usr/bin/env python3
"""
tools/family_triage_scanner.py
==============================
APPLICATION 4 (HYBRID 2): Family-Scale Katz-Sarnak 1-Level Density &
                          Extreme-Zero Anomaly Triage Scanner

WHAT IT DOES
------------
With the binary-clock engine (`clocks_engine multibase`: 200 cubic fields in 0.87s,
or 1,000 cubic fields in ~8s) and the Weil baseline, you get the smoothed
continuous 1-level density across the entire family without having to locate
individual zeros:

  1. REFINED PRIME-SIDE WEIL SPECTRUM
     Includes all three systematic refinements:
       - Exact Gaussian-convolved digamma baseline B_U(t);
       - Full higher prime powers p^m <= X (m >= 5);
       - Exact field-specific ramified p = 3 Euler factor for Type I fields
         (b == +-1 mod 9, where a(3^m) = +1 for all m >= 1).

  2. PER-FIELD EXACT THEORETICAL AVERAGING & COMPOSITION SENSITIVITY
     Rather than comparing the family average against Katz-Sarnak theory smoothed
     at a single median width, convolves W_{USp} and W_{SO(even)} separately at
     each individual field's unfolding width sigma_{x,b} and averages those curves
     with the exact same weights as the observations. Also checks symmetry
     separation across conductor-stratified subsets (Type I vs Type II, lower-N
     half vs upper-N half).

  3. EXTREME-ZERO ANOMALY TRIAGE
     Ranks every field in the family by its unfolded lowest-zero coordinate
     x_1 = N_b(gamma_1) and normalized central Weil height W_b(0)/H_1, surfacing
     the rarest low-zero outliers for selective high-precision AFE follow-up.

HOW TO RUN
----------
    ./bin/clocks_engine multibase 1000     # or 200 for the 0.87s sweep
    python3 tools/family_triage_scanner.py
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.special import loggamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import MB_DU, MB_UBINS, pure_cubic_conductor, weil_baseline_convolved


def _per_field_ks_at_zero(sigma_x_arr: np.ndarray):
    """
    Exact per-field Gaussian-convolved Katz-Sarnak central densities at x = 0:
      int_{-inf}^{inf} (sin(2*pi*y)/(2*pi*y)) * (1/(sqrt(2*pi)*s)) * exp(-y^2/(2*s^2)) dy
      = erf(sqrt(2)*pi*s) / (2*sqrt(2*pi)*s)? Let's compute exact via erf!
    Actually by Parseval:
      FT of sinc(2y) = (1/2) * 1_{|xi| <= 1}  (in freq xi where e^{-2*pi*i*xi*y}),
      FT of Gaussian(sigma) = exp(-2*pi^2 * sigma^2 * xi^2).
      So int sinc(2y) * G_s(y) dy = (1/2) * int_{-1}^{1} exp(-2*pi^2 * s^2 * xi^2) dxi
                                  = erf(sqrt(2)*pi*s) / (2*sqrt(2*pi)*s)  !
    Closed-form exact for every field's sigma_{x,b} with zero quadrature error!
    """
    from scipy.special import erf
    s = np.asarray(sigma_x_arr, dtype=np.float64)
    # exact integral I(s) = erf(sqrt(2)*pi*s) / (2*sqrt(2*pi)*s)
    sinc_conv = erf(math.sqrt(2.0) * math.pi * s) / (2.0 * math.sqrt(2.0 * math.pi) * s)
    return 1.0 - sinc_conv, 1.0 + sinc_conv


def run_family_triage(data_dir: str = "data_clocks", N_min: float = 1e4, U: float = 8.2):
    t_start = time.time()
    bases_path = os.path.join(data_dir, "mb_bases.bin")
    grids_path = os.path.join(data_dir, "mb_grids.bin")
    if not (os.path.exists(bases_path) and os.path.exists(grids_path)):
        print(f"[ERROR] Multi-base files missing in {data_dir}/. Run `./bin/clocks_engine multibase 200` (or 1000).")
        sys.exit(1)

    bases = [int(b) for b in np.fromfile(bases_path, dtype=np.int32)]
    nb = len(bases)
    grids = np.fromfile(grids_path, dtype=np.float64).reshape(nb, MB_UBINS)

    X = 5000000
    u_cut = math.log(X)
    nfft = 1 << 18
    u = np.arange(MB_UBINS, dtype=np.float64) * MB_DU
    taper = np.exp(-((u / U) ** 2))
    taper[u >= u_cut] = 0.0
    dt = 2.0 * math.pi / (nfft * MB_DU)
    t_full = np.arange(nfft // 2, dtype=np.float64) * dt
    H1 = 0.5 * math.sqrt(math.pi) * U

    t12 = t_full[t_full <= 12.0]
    m6 = t12 <= 6.0
    psi_cv = weil_baseline_convolved(t12, 1.0, 1, U) + math.log(2.0 * math.pi)
    lg12 = loggamma(0.5 + 1j * t12).imag

    # Precompute ramified p=3 (Type I) and higher prime-power (m >= 5) corrections
    p3_ms = np.arange(1, 15, dtype=np.float64)
    p3_u = p3_ms * math.log(3.0)
    p3_w = (math.log(3.0) / (3.0 ** (0.5 * p3_ms))) * np.exp(-((p3_u / U) ** 2))
    dF_p3_type1 = -(np.cos(np.outer(t12, p3_u)) @ p3_w)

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

    x_grid = np.linspace(0.0, 3.0, 301)

    field_records = []
    W_emp_rows = []
    hc_meta = []  # (N_b, ftype, sigma_x_b, W_emp_0_b)

    buf = np.zeros(nfft, dtype=np.float64)
    for bi, b in enumerate(bases):
        N_b, _, ftype = pure_cubic_conductor(b)
        buf[:MB_UBINS] = grids[bi] * taper
        buf[MB_UBINS:] = 0.0
        F = -np.fft.rfft(buf)[:len(t12)].real

        # Add higher prime powers m >= 5 and exact Type I ramified p = 3 Euler factor
        for p in small_ps:
            if b % p == 0:
                continue
            if p % 3 == 2:
                F = F + p_hi_spec[(p, "unram")]
            else:
                F = F + p_hi_spec[(p, pow(b % p, (p - 1) // 3, p) == 1)]
        if ftype == 1:
            F = F + dF_p3_type1

        base_b = 0.5 * math.log(N_b) - math.log(2.0 * math.pi) + psi_cv
        W_b = F + base_b
        rho_b = base_b / math.pi
        N_b_t = (t12 / (2.0 * math.pi)) * math.log(N_b) + (lg12 - t12 * math.log(2.0 * math.pi)) / math.pi

        int_N6 = float(np.trapezoid(W_b[m6], t12[m6])) / math.pi
        rvm_N6 = float(N_b_t[m6][-1])
        ratio = int_N6 / rvm_N6
        h0 = float(W_b[0] / H1)

        p_idx = np.where((W_b[1:-1] > W_b[:-2]) & (W_b[1:-1] >= W_b[2:]) & (W_b[1:-1] > 0.45 * H1))[0] + 1
        g1 = None
        for k in p_idx:
            if t12[k] >= 0.12:
                y0, y1, y2 = W_b[k - 1], W_b[k], W_b[k + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-15 else 0.0
                g1 = float(t12[k] + delta * dt)
                break
        x1 = float(np.interp(g1, t12, N_b_t)) if g1 is not None else None

        field_records.append({
            "b": b,
            "N_b": N_b,
            "type": ftype,
            "count_ratio": round(ratio, 4),
            "central_height_H1": round(h0, 4),
            "gamma_1": round(g1, 4) if g1 is not None else None,
            "x_1": round(x1, 4) if x1 is not None else None,
        })

        if N_b >= N_min:
            row = np.interp(x_grid, N_b_t, W_b / (math.pi * rho_b))
            W_emp_rows.append(row)
            m_x1 = N_b_t <= 1.0
            rho_eff = float(np.mean(rho_b[m_x1])) if np.any(m_x1) else float(rho_b[0])
            sig_x = math.sqrt(2.0) * rho_eff / U
            hc_meta.append((N_b, ftype, sig_x, float(row[0])))

    # Per-field exact theoretical averaging (and composition sensitivity splits!)
    N_arr = np.array([m[0] for m in hc_meta], dtype=np.float64)
    ft_arr = np.array([m[1] for m in hc_meta], dtype=np.int32)
    sx_arr = np.array([m[2] for m in hc_meta], dtype=np.float64)
    w0_arr = np.array([m[3] for m in hc_meta], dtype=np.float64)
    usp_each, soe_each = _per_field_ks_at_zero(sx_arr)

    def summarize_subset(mask, label):
        n_sub = int(np.sum(mask))
        w_m = float(np.mean(w0_arr[mask]))
        w_se = float(np.std(w0_arr[mask], ddof=1) / math.sqrt(n_sub))
        u_th = float(np.mean(usp_each[mask]))
        s_th = float(np.mean(soe_each[mask]))
        return {
            "subset": label,
            "n_fields": n_sub,
            "W_emp_0": round(w_m, 4),
            "W_se_0": round(w_se, 4),
            "W_USp_0_per_field_avg": round(u_th, 4),
            "W_SOeven_0_per_field_avg": round(s_th, 4),
            "z_vs_USp": round((w_m - u_th) / max(w_se, 1e-9), 2),
            "z_rejecting_SOeven": round((s_th - w_m) / max(w_se, 1e-9), 1),
        }

    med_N = float(np.median(N_arr))
    all_mask = np.ones(len(hc_meta), dtype=bool)
    full_ks = summarize_subset(all_mask, f"all (N >= {int(N_min)})")
    subsets = [
        summarize_subset(ft_arr == 1, "Type I (b == +-1 mod 9)"),
        summarize_subset(ft_arr == 2, "Type II (other b)"),
        summarize_subset(N_arr <= med_N, f"Lower-N half (N <= {int(med_N):,})"),
        summarize_subset(N_arr > med_N, f"Upper-N half (N > {int(med_N):,})"),
    ]

    # Also compare median-sigma theory vs per-field averaged theory
    u_med, s_med = _per_field_ks_at_zero(np.array([float(np.median(sx_arr))]))

    valid_x1 = [r for r in field_records if r["x_1"] is not None and r["N_b"] >= N_min]
    top_low_zero = sorted(valid_x1, key=lambda r: r["x_1"])[:12]
    top_central_h = sorted(field_records, key=lambda r: -r["central_height_H1"])[:12]
    ratios = np.array([r["count_ratio"] for r in field_records])
    x1_vals = np.array([r["x_1"] for r in valid_x1])

    elapsed = time.time() - t_start
    return {
        "n_fields_total": nb,
        "n_fields_high_conductor": len(W_emp_rows),
        "N_min": N_min,
        "U": U,
        "python_analysis_sec": round(elapsed, 2),
        "zero_count_audit": {
            "mean_ratio": round(float(np.mean(ratios)), 4),
            "std_ratio": round(float(np.std(ratios)), 4),
            "min_ratio": round(float(np.min(ratios)), 4),
            "max_ratio": round(float(np.max(ratios)), 4),
        },
        "katz_sarnak_1level": {
            "sigma_x_median": round(float(np.median(sx_arr)), 4),
            "W_emp_0": full_ks["W_emp_0"],
            "W_se_0": full_ks["W_se_0"],
            "W_USp_0_theory": full_ks["W_USp_0_per_field_avg"],
            "W_SOeven_0_theory": full_ks["W_SOeven_0_per_field_avg"],
            "W_USp_0_median_sigma_only": round(float(u_med[0]), 4),
            "z_vs_USp": full_ks["z_vs_USp"],
            "z_score_rejecting_SOeven": full_ks["z_rejecting_SOeven"],
            "mean_x1": round(float(np.mean(x1_vals)), 4),
            "median_x1": round(float(np.median(x1_vals)), 4),
        },
        "composition_sensitivity": subsets,
        "top_low_zero_anomalies": top_low_zero,
        "top_central_height_anomalies": top_central_h,
    }


def main():
    print("=" * 78)
    print("TOOL 4 (HYBRID 2): FAMILY-SCALE KATZ-SARNAK & ANOMALY TRIAGE SCANNER")
    print("=" * 78)

    res = run_family_triage("data_clocks")
    zc = res["zero_count_audit"]
    ks = res["katz_sarnak_1level"]

    print(f"\nScanned {res['n_fields_total']} distinct pure cubic fields Q(b^{{1/3}}) "
          f"in {res['python_analysis_sec']:.2f}s (convolved baseline + m>=5 + Type I p=3):")
    print(f"  Global Weil zero-count audit ([0, 6]): N_Weil / N_RvM = {zc['mean_ratio']:.4f} +/- {zc['std_ratio']:.4f}")
    print(f"\n[Smoothed Continuous 1-Level Density on {res['n_fields_high_conductor']} fields (N_b >= {int(res['N_min'])})]:")
    print(f"  Empirical W_emp(0)                = {ks['W_emp_0']:.4f} +/- {ks['W_se_0']:.4f}")
    print(f"  Per-field averaged USp theory     = {ks['W_USp_0_theory']:.4f}  (z = {ks['z_vs_USp']:+.2f} sigma; median-sigma = {ks['W_USp_0_median_sigma_only']:.4f})")
    print(f"  Per-field averaged SO(even)       = {ks['W_SOeven_0_theory']:.4f}  (rejected at {ks['z_score_rejecting_SOeven']:.1f} sigma)")
    print(f"  Unfolded lowest zero              = mean x_1 = {ks['mean_x1']:.4f}, median x_1 = {ks['median_x1']:.4f}")

    print("\n[Composition Sensitivity (Per-Field Averaged Theory vs Empirical across Subsets)]:")
    print(f"  {'Subset':<32} {'N':>5} {'W_emp(0)':>10} {'USp_avg':>9} {'z(USp)':>8} {'z(SOe)':>8}")
    print("  " + "-" * 76)
    for sub in res["composition_sensitivity"]:
        print(f"  {sub['subset']:<32} {sub['n_fields']:>5d} {sub['W_emp_0']:>10.4f} "
              f"{sub['W_USp_0_per_field_avg']:>9.4f} {sub['z_vs_USp']:>+8.2f} {sub['z_rejecting_SOeven']:>8.1f}")

    print("\n[Top 10 Lowest-Zero Outliers Flagged for Selective High-Precision Follow-Up]:")
    print(f"  {'Rank':>4} {'b':>6} {'N_b':>12} {'gamma_1':>9} {'x_1':>8} {'W(0)/H1':>9}")
    print("  " + "-" * 54)
    for rank, r in enumerate(res["top_low_zero_anomalies"][:10], 1):
        print(f"  {rank:>4d} {r['b']:>6d} {r['N_b']:>12d} {r['gamma_1']:>9.4f} "
              f"{r['x_1']:>8.4f} {r['central_height_H1']:>9.4f}")

    os.makedirs("results", exist_ok=True)
    with open("results/family_triage_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nSaved results/family_triage_results.json")


if __name__ == "__main__":
    main()
