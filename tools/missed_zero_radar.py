#!/usr/bin/env python3
"""
tools/missed_zero_radar.py
==========================
APPLICATION 3 (HYBRID 1): Weil-Baseline Missed-Zero, Displacement & Lehmer-Pair Radar
                          (Zero-Table Completeness Auditor)

WHAT IT DOES
------------
Given a prime-clock spectrum Re F_{0.5}(t) and ANY candidate zero list
{gamma_1, ..., gamma_K} (e.g. from LMFDB, lcalc, or PARI/GP), this tool:
  1. Adds the exact Gaussian-convolved Weil conductor-digamma baseline B_U(t) to
     form the universal positive zero comb W_U(t);
  2. Subtracts the exact Gaussian contribution of every candidate zero (including
     candidates supplied beyond the band edges) to form the normalized residual
     R_U(t) = (W_U(t) - M_cand(t)) / H_1 in single-zero units;
  3. Integrates the residual itself over [t_lo, scan_hi] so band-edge weights
     match identically (eliminating the +/-0.5 boundary bias of hard counting);
  4. Classifies four distinct table defects:
       - DISPLACED_ZERO_REFINE_ORDINATE: matched adjacent (+, -) dipole pair
         within ~3.2/U (indicates a misplaced ordinate near the midpoint);
       - MISSED_SIMPLE_ZERO: isolated positive spike (~+1.0x);
       - MISSED_CLOSE_PAIR_OR_MULT_k: positive spike of height >= 1.5x (missed
         close Lehmer pair or higher multiplicity);
       - SPURIOUS_OR_DUPLICATE_ZERO: isolated negative dip (~-1.0x).

HOW TO RUN
----------
    python3 tools/missed_zero_radar.py
"""

import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import (
    U_BINS, N_LIST,
    compute_spectrum_fft, weil_baseline_convolved, rvm_count_artin, find_peaks_1d,
)


def audit_zero_table(
    t: np.ndarray,
    re_F: np.ndarray,
    N_cond: float,
    r_C: int,
    U: float,
    candidate_gammas: list,
    t_lo: float = 0.0,
    t_hi: float = 12.0,
    spike_thresh: float = 0.45,
    dipole_thresh: float = 0.22,
    use_convolved_baseline: bool = True,
):
    """
    Audit a candidate list of positive zeros `candidate_gammas` on [t_lo, t_hi]
    against the Gaussian-convolved Weil zero comb W_U(t).

    Supplying candidate zeros past t_hi (at least to t_hi + 3/U) ensures matched
    band-edge Gaussian weights in the residual mass integral.
    """
    H1 = 0.5 * math.sqrt(math.pi) * U
    if use_convolved_baseline:
        B_t = weil_baseline_convolved(t, N_cond, r_C, U)
    else:
        from tools.core_spectra import weil_baseline
        B_t = weil_baseline(t, N_cond, r_C)
    W_U = re_F + B_t

    # Subtract exact Gaussian peaks for every candidate zero (including mirror at -gamma)
    model = np.zeros_like(t)
    for g in candidate_gammas:
        model += H1 * (np.exp(-((t - g) ** 2) * (U ** 2) / 4.0)
                       + np.exp(-((t + g) ** 2) * (U ** 2) / 4.0))

    resid_units = (W_U - model) / H1

    scan_lo = max(t_lo + 0.1, 0.1)
    scan_hi = max(scan_lo + 0.5, t_hi - 2.5 / U)

    # First detect moderate positive & negative extrema to catch displacement dipoles
    pks_pos_d, hts_pos_d = find_peaks_1d(t, resid_units, scan_lo, scan_hi, abs_thresh=dipole_thresh)
    pks_neg_d, hts_neg_d = find_peaks_1d(t, -resid_units, scan_lo, scan_hi, abs_thresh=dipole_thresh)

    # Match adjacent (+, -) lobes separated by <= 3.6/U with comparable amplitude as
    # displacement dipoles ("refine ordinate near midpoint").
    dipole_max_sep = 3.6 / U
    used_pos = set()
    used_neg = set()
    displacement_flags = []

    cand_pairs = []
    for ip, (gp, hp) in enumerate(zip(pks_pos_d, hts_pos_d)):
        for ineg, (gn, hn) in enumerate(zip(pks_neg_d, hts_neg_d)):
            sep = abs(gp - gn)
            if 0.04 <= sep <= dipole_max_sep:
                amp_ratio = min(hp, hn) / max(hp, hn)
                # True displacement dipole has roughly balanced + and - lobes (ratio >= 0.45)
                if amp_ratio >= 0.45:
                    cand_pairs.append((sep, ip, ineg, float(gp), float(hp), float(gn), float(hn)))
    cand_pairs.sort(key=lambda x: x[0])

    for sep, ip, ineg, gp, hp, gn, hn in cand_pairs:
        if ip in used_pos or ineg in used_neg:
            continue
        # Only flag if at least one lobe is clearly above dipole_thresh and not a full +1/-1 unrelated pair
        mid = 0.5 * (gp + gn)
        # Positive peak lies on the TRUE zero side; negative dip lies on the MISPLACED candidate side.
        direction = "SHIFT_UP" if gp > gn else "SHIFT_DOWN"
        # For small shift delta, peak dipole height ~ (sqrt(2/e) * U / 2) * delta -> delta ~ 2.33 * peak / U
        est_shift = 2.33 * 0.5 * (hp + hn) / U
        used_pos.add(ip)
        used_neg.add(ineg)
        displacement_flags.append({
            "t_midpoint": round(mid, 4),
            "t_pos_lobe": round(gp, 4),
            "t_neg_lobe": round(gn, 4),
            "dipole_amp_zero_units": round(0.5 * (hp + hn), 3),
            "estimated_shift_mag": round(est_shift, 4),
            "direction_to_true_zero": direction,
            "diagnosis": "DISPLACED_ZERO_REFINE_ORDINATE",
        })

    # Remaining strong positive peaks -> missed simple zero or missed close pair
    missing_flags = []
    for ip, (gp, hp) in enumerate(zip(pks_pos_d, hts_pos_d)):
        if ip in used_pos or hp < spike_thresh:
            continue
        mult = max(1, int(round(hp)))
        kind = "MISSED_SIMPLE_ZERO" if mult == 1 else f"MISSED_CLOSE_PAIR_OR_MULT_{mult}"
        missing_flags.append({
            "t_flagged": round(float(gp), 4),
            "height_zero_units": round(float(hp), 3),
            "estimated_missing_count": mult,
            "diagnosis": kind,
        })

    # Remaining strong negative dips -> spurious / duplicate zero
    spurious_flags = []
    for ineg, (gn, hn) in enumerate(zip(pks_neg_d, hts_neg_d)):
        if ineg in used_neg or hn < spike_thresh:
            continue
        spurious_flags.append({
            "t_flagged": round(float(gn), 4),
            "depth_zero_units": round(float(-hn), 3),
            "diagnosis": "SPURIOUS_OR_DUPLICATE_ZERO",
        })

    # Matched band-edge mass integral: integrate (W_U - model) / pi over [t_lo, scan_hi]
    mask = (t >= t_lo) & (t <= scan_hi)
    n_weil_int = float(np.trapezoid(W_U[mask], t[mask]) / math.pi)
    n_model_int = float(np.trapezoid(model[mask], t[mask]) / math.pi)
    matched_mass_deficit = float(np.trapezoid((W_U - model)[mask], t[mask]) / math.pi)
    n_rvm = rvm_count_artin(scan_hi, 2 * r_C, N_cond, r_C) - rvm_count_artin(t_lo, 2 * r_C, N_cond, r_C)

    return {
        "scan_band": [t_lo, round(scan_hi, 3)],
        "n_weil_integral": round(n_weil_int, 3),
        "n_model_integral": round(n_model_int, 3),
        "matched_mass_deficit": round(matched_mass_deficit, 4),
        "n_rvm_expected": round(n_rvm, 2),
        "missing_flags": missing_flags,
        "spurious_flags": spurious_flags,
        "displacement_flags": displacement_flags,
        "clean_audit": (len(missing_flags) == 0 and len(spurious_flags) == 0 and len(displacement_flags) == 0),
    }


def main():
    print("=" * 78)
    print("TOOL 3 (HYBRID 1): WEIL-BASELINE MISSED-ZERO, DISPLACEMENT & LEHMER-PAIR RADAR")
    print("=" * 78)

    grid_path = "data_clocks/s05_1e8.bin"
    if not os.path.exists(grid_path):
        print(f"[ERROR] {grid_path} not found. Run `./bin/clocks_engine base2 100000000` first.")
        sys.exit(1)

    u_grids = np.fromfile(grid_path, dtype=np.float64).reshape(len(N_LIST), U_BINS)
    idx = {n: i for i, n in enumerate(N_LIST)}
    U = 7.5
    u_cut = math.log(1e8)

    # Benchmark 1: L_3 (N = 108, r_C = 1) using INDEPENDENT Lavrik AFE zeros!
    from tools.lavrik_afe import compute_cubic_afe_zeros
    gammas3 = compute_cubic_afe_zeros(2, t_max=18.0)["zeros"]
    t3, F3 = compute_spectrum_fft(u_grids[idx[3]], U=U, u_cut=u_cut)
    N3 = 108.0

    audit_3_clean = audit_zero_table(t3, F3.real, N3, 1, U, gammas3, 0.0, 14.0)
    deleted_g3 = gammas3[4]
    audit_3_del = audit_zero_table(t3, F3.real, N3, 1, U,
                                   [g for i, g in enumerate(gammas3) if i != 4], 0.0, 14.0)
    audit_3_spur = audit_zero_table(t3, F3.real, N3, 1, U,
                                    sorted(gammas3 + [6.50]), 0.0, 14.0)
    # Displacement test: shift gammas3[3] (~7.207) by +0.14
    g3_disp = list(gammas3)
    g3_disp[3] += 0.14
    audit_3_disp = audit_zero_table(t3, F3.real, N3, 1, U, sorted(g3_disp), 0.0, 14.0)

    print(f"\n[Benchmark 1: L_3 (N=108) audited against INDEPENDENT Lavrik AFE zeros]:")
    print(f"  (a) Complete AFE table:          clean={audit_3_clean['clean_audit']} "
          f"(matched mass deficit = {audit_3_clean['matched_mass_deficit']:+.4f})")
    print(f"  (b) Deleted gamma={deleted_g3:.4f}:   missing={audit_3_del['missing_flags']}")
    print(f"  (c) Added spurious t=6.5000:     spurious={audit_3_spur['spurious_flags']}")
    print(f"  (d) Displaced {gammas3[3]:.4f} by +0.14: displacement={audit_3_disp['displacement_flags']}")

    # Benchmark 2: L_7 (N = 5.27e7, r_C = 3) — missed close doublet (5.162, 5.379)
    t7, F7 = compute_spectrum_fft(u_grids[idx[7]], U=U, u_cut=u_cut)
    t7_hi, F7_hi = compute_spectrum_fft(u_grids[idx[7]], U=11.0, u_cut=u_cut)
    N7 = float((2**6) * (7**7))
    W7_hi = F7_hi.real + weil_baseline_convolved(t7_hi, N7, 3, 11.0)
    H1_hi = 0.5 * math.sqrt(math.pi) * 11.0
    raw7, _ = find_peaks_1d(t7_hi, W7_hi, 0.2, 8.0, abs_thresh=0.40 * H1_hi)
    gammas7_complete = [float(g) for g in raw7 if not (5.05 < g < 5.50)] + [5.1615, 5.3789]
    gammas7_complete.sort()
    gammas7_missed_pair = [g for g in gammas7_complete if not (5.05 < g < 5.50)]
    gammas7_half_pair = sorted(gammas7_missed_pair + [5.270])

    audit_7_clean = audit_zero_table(t7, F7.real, N7, 3, U, gammas7_complete, 0.0, 6.8)
    audit_7_pair = audit_zero_table(t7, F7.real, N7, 3, U, gammas7_missed_pair, 0.0, 6.8)
    audit_7_half = audit_zero_table(t7, F7.real, N7, 3, U, gammas7_half_pair, 0.0, 6.8)

    print(f"\n[Benchmark 2: L_7 (N=5.27e7) Close-Doublet / Lehmer-Pair Radar]:")
    print(f"  (a) Complete table (with 5.162 & 5.379):    clean={audit_7_clean['clean_audit']}")
    print(f"  (b) Missed ENTIRE doublet (5.162 & 5.379):  missing={audit_7_pair['missing_flags']}")
    print(f"  (c) Merged doublet into 1 peak at 5.270:    missing={audit_7_half['missing_flags']}")

    os.makedirs("results", exist_ok=True)
    out = {
        "L3_clean": audit_3_clean,
        "L3_deleted_zero": {"deleted": round(deleted_g3, 4), "audit": audit_3_del},
        "L3_spurious_zero": {"added": 6.50, "audit": audit_3_spur},
        "L3_displaced_zero": {"true": round(gammas3[3], 4), "shift": 0.14, "audit": audit_3_disp},
        "L7_clean": audit_7_clean,
        "L7_missed_doublet": audit_7_pair,
        "L7_merged_doublet": audit_7_half,
    }
    with open("results/missed_zero_radar_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/missed_zero_radar_results.json")


if __name__ == "__main__":
    main()
