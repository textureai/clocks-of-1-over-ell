#!/usr/bin/env python3
"""
tools/missed_zero_radar.py
==========================
APPLICATION 3 (HYBRID 1): Weil-Baseline Missed-Zero & Lehmer-Pair Radar
                          (LMFDB / Zero-Table Completeness Auditor)

WHAT IT DOES
------------
When a high-precision L-function solver (like `lcalc`, Pari/GP, or Arb) finds zeros
of a high-degree L-function by tracking sign changes of the Hardy Z-function, two
classic failure modes occur:
  - A closely spaced Lehmer pair (two zeros closer than the search step) produces a
    double sign change and is SILENTLY MISSED;
  - A single simple zero near a sharp feature is skipped if the grid is too coarse.

This tool provides an independent, O(1)-cost spectral completeness audit! Given a
clock spectrum Re F_{0.5}(t) and ANY candidate zero list {gamma_1, ..., gamma_K}, it:
  1. Adds the exact Weil conductor-digamma baseline B(t) to form the universal
     positive zero comb W_U(t);
  2. Subtracts the exact Gaussian contribution of every candidate zero:
         R_U(t) = [ W_U(t) - (sqrt(pi)*U/2) * sum_j (exp(-(t-gamma_j)^2*U^2/4)
                                                   + exp(-(t+gamma_j)^2*U^2/4)) ] / H_1;
  3. Checks TWO independent alarms:
       (a) Global Riemann-von Mangoldt mass deficit: integral(R_U) / (sqrt(pi) * ...)
       (b) Localized positive spikes in R_U(t):
             - A height ~1.0 spike flags an EXACTLY MISSED SIMPLE ZERO at that t!
             - A height ~2.0 spike flags a MISSED CLOSE LEHMER PAIR at that t!
             - A negative dip ~-1.0 flags a SPURIOUS / DUPLICATE ZERO in the table!

You immediately get the EXACT coordinates to hand back to a targeted local root-finder
(like Arb or Brent's method) — turning a blind global search into instant verification!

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
    DU, U_BINS, N_LIST,
    compute_spectrum_fft, weil_baseline, rvm_count_artin, find_peaks_1d,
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
):
    """
    Audit a candidate list of positive zeros `candidate_gammas` on [t_lo, t_hi]
    against the exact Weil zero comb W_U(t).

    Returns:
      - `missing_flags`: list of localized missed-zero alerts with (t, height_units,
        estimated_multiplicity = 1 for simple zero, 2 for close Lehmer pair, ...)
      - `spurious_flags`: list of negative-dip alerts indicating false/duplicate zeros
      - `global_count_audit`: comparison of Weil integrated count vs candidate count vs N_RvM
    """
    H1 = 0.5 * math.sqrt(math.pi) * U
    W_U = re_F + weil_baseline(t, N_cond, r_C)

    # Subtract exact Gaussian peaks for every candidate zero (including mirror at -gamma)
    model = np.zeros_like(t)
    for g in candidate_gammas:
        model += H1 * (np.exp(-((t - g) ** 2) * (U ** 2) / 4.0)
                       + np.exp(-((t + g) ** 2) * (U ** 2) / 4.0))

    # Normalized residual in units of a SINGLE simple zero height H1
    resid_units = (W_U - model) / H1

    # Find positive spikes (missed zeros / missed Lehmer pairs)
    # Keep a small buffer from t_hi so truncation of zeros above t_hi doesn't leak in
    scan_hi = max(t_lo + 0.5, t_hi - 2.5 / U)
    pks_pos, hts_pos = find_peaks_1d(t, resid_units, t_lo + 0.1, scan_hi, abs_thresh=spike_thresh)
    missing_flags = []
    for g, h in zip(pks_pos, hts_pos):
        mult = max(1, int(round(h)))
        kind = "MISSED_SIMPLE_ZERO" if mult == 1 else f"MISSED_CLOSE_PAIR_OR_MULT_{mult}"
        missing_flags.append({
            "t_flagged": round(float(g), 4),
            "height_zero_units": round(float(h), 3),
            "estimated_missing_count": mult,
            "diagnosis": kind,
        })

    # Find negative dips (spurious / duplicate zeros)
    pks_neg, hts_neg = find_peaks_1d(t, -resid_units, t_lo + 0.1, scan_hi, abs_thresh=spike_thresh)
    spurious_flags = []
    for g, h in zip(pks_neg, hts_neg):
        spurious_flags.append({
            "t_flagged": round(float(g), 4),
            "depth_zero_units": round(float(-h), 3),
            "diagnosis": "SPURIOUS_OR_DUPLICATE_ZERO",
        })

    # Global integral zero-count audit on [t_lo, scan_hi]
    mask = (t >= t_lo) & (t <= scan_hi)
    n_weil_int = float(np.trapezoid(W_U[mask], t[mask]) / math.pi)
    n_cand = sum(1 for g in candidate_gammas if t_lo <= g <= scan_hi)
    n_rvm = rvm_count_artin(scan_hi, 2 * r_C, N_cond, r_C) - rvm_count_artin(t_lo, 2 * r_C, N_cond, r_C)

    return {
        "scan_band": [t_lo, round(scan_hi, 3)],
        "n_candidates_in_band": n_cand,
        "n_weil_integral": round(n_weil_int, 2),
        "n_rvm_expected": round(n_rvm, 2),
        "missing_mass_est": round(n_weil_int - n_cand, 2),
        "missing_flags": missing_flags,
        "spurious_flags": spurious_flags,
        "clean_audit": (len(missing_flags) == 0 and len(spurious_flags) == 0),
    }


def main():
    print("=" * 78)
    print("TOOL 3 (HYBRID 1): WEIL-BASELINE MISSED-ZERO & LEHMER-PAIR RADAR")
    print("=" * 78)

    grid_path = "data_clocks/s05_1e8.bin"
    if not os.path.exists(grid_path):
        print(f"[ERROR] {grid_path} not found. Run `./bin/clocks_engine base2 100000000` first.")
        sys.exit(1)

    u_grids = np.fromfile(grid_path, dtype=np.float64).reshape(len(N_LIST), U_BINS)
    idx = {n: i for i, n in enumerate(N_LIST)}
    U = 7.5
    u_cut = math.log(1e8)

    # Benchmark 1: L_3 (N = 108, r_C = 1) — clean vs deleted simple zero vs spurious zero
    t3, F3 = compute_spectrum_fft(u_grids[idx[3]], U=U, u_cut=u_cut)
    N3 = 108.0
    W3 = F3.real + weil_baseline(t3, N3, 1)
    H1 = 0.5 * math.sqrt(math.pi) * U
    gammas3, _ = find_peaks_1d(t3, W3, 0.2, 16.0, abs_thresh=0.45 * H1)
    gammas3 = [float(g) for g in gammas3]

    audit_3_clean = audit_zero_table(t3, F3.real, N3, 1, U, gammas3, 0.0, 14.0)
    deleted_g3 = gammas3[4]
    audit_3_del = audit_zero_table(t3, F3.real, N3, 1, U,
                                   [g for i, g in enumerate(gammas3) if i != 4], 0.0, 14.0)
    audit_3_spur = audit_zero_table(t3, F3.real, N3, 1, U,
                                    sorted(gammas3 + [6.50]), 0.0, 14.0)

    print(f"\n[Benchmark 1: L_3 (N=108)] {len(gammas3)} reference zeros on [0, 16]:")
    print(f"  (a) Complete table:          clean={audit_3_clean['clean_audit']} "
          f"(missing={len(audit_3_clean['missing_flags'])}, spurious={len(audit_3_clean['spurious_flags'])})")
    print(f"  (b) Deleted gamma={deleted_g3:.4f}:   flagged={audit_3_del['missing_flags']}")
    print(f"  (c) Added spurious t=6.5000: flagged={audit_3_spur['spurious_flags']}")

    # Benchmark 2: L_7 (N = 5.27e7, r_C = 3) — missed close doublet (5.162, 5.379)!
    t7, F7 = compute_spectrum_fft(u_grids[idx[7]], U=U, u_cut=u_cut)
    t7_hi, F7_hi = compute_spectrum_fft(u_grids[idx[7]], U=11.0, u_cut=u_cut)
    N7 = float((2**6) * (7**7))
    W7_hi = F7_hi.real + weil_baseline(t7_hi, N7, 3)
    H1_hi = 0.5 * math.sqrt(math.pi) * 11.0
    # Build complete low-zero table for L_7 on [0, 8.0] from sharp U=11 spectrum + exact 5.1615/5.3789 doublet
    raw7, _ = find_peaks_1d(t7_hi, W7_hi, 0.2, 8.0, abs_thresh=0.40 * H1_hi)
    gammas7_complete = [float(g) for g in raw7 if not (5.05 < g < 5.50)] + [5.1615, 5.3789]
    gammas7_complete.sort()

    # Simulate an L-function solver that missed BOTH zeros of the close doublet (5.162, 5.379)!
    gammas7_missed_pair = [g for g in gammas7_complete if not (5.05 < g < 5.50)]
    # Also simulate a solver that merged the doublet into ONE zero at the midpoint 5.270!
    gammas7_half_pair = sorted(gammas7_missed_pair + [5.270])

    audit_7_clean = audit_zero_table(t7, F7.real, N7, 3, U, gammas7_complete, 0.0, 6.8)
    audit_7_pair = audit_zero_table(t7, F7.real, N7, 3, U, gammas7_missed_pair, 0.0, 6.8)
    audit_7_half = audit_zero_table(t7, F7.real, N7, 3, U, gammas7_half_pair, 0.0, 6.8)

    print(f"\n[Benchmark 2: L_7 (N=5.27e7) Close-Doublet / Lehmer-Pair Radar]:")
    print(f"  (a) Complete table (with 5.162 & 5.379):    clean={audit_7_clean['clean_audit']}")
    print(f"  (b) Missed ENTIRE doublet (5.162 & 5.379):  flagged={audit_7_pair['missing_flags']}")
    print(f"  (c) Merged doublet into 1 peak at 5.270:    flagged={audit_7_half['missing_flags']}")

    os.makedirs("results", exist_ok=True)
    out = {
        "L3_clean": audit_3_clean,
        "L3_deleted_zero": {"deleted": round(deleted_g3, 4), "audit": audit_3_del},
        "L3_spurious_zero": {"added": 6.50, "audit": audit_3_spur},
        "L7_clean": audit_7_clean,
        "L7_missed_doublet": audit_7_pair,
        "L7_merged_doublet": audit_7_half,
    }
    with open("results/missed_zero_radar_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/missed_zero_radar_results.json")


if __name__ == "__main__":
    main()
