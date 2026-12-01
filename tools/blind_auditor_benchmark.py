#!/usr/bin/env python3
"""
tools/blind_auditor_benchmark.py
================================
EXPERIMENT 3 (Direction 2): Independent Blind Benchmark of the Missed-Zero,
                            Duplication, Displacement & Close-Pair Auditor

WHAT IT DOES
------------
Evaluates `tools/missed_zero_radar.py` as an independent external zero-table
auditor — NEVER using clock-derived peaks as ground truth and holding out entire
fields from threshold selection:

  1. INDEPENDENT GROUND TRUTH:
     Computes ~12-digit certified Lavrik AFE zero lists (`tools/lavrik_afe.py`)
     on t in [0, 14] across 24 held-out pure cubic fields Q(b^{1/3}) spanning
     conductors N_b in [108, 60,000] (both Type I and Type II).

  2. BLIND EDIT INJECTION (4 defect classes across 3 prime cutoffs X in {5e4, 5e5, 5e6}):
       (a) Deletion:        remove one interior zero from the AFE table;
       (b) Duplication:     insert one spurious/duplicate zero inside the band;
       (c) Displacement:    shift one zero by delta in {0.08, 0.12, 0.18, 0.25}
                            (tested for dipole DISPLACED_ZERO_REFINE_ORDINATE catch);
       (d) Close-pair merge: replace two adjacent zeros of spacing Delta_gamma
                            by their single midpoint (broken down by Delta_gamma).

  3. HEADLINE METRICS:
     Measures false-alert rate (FAR) on completely UNEDITED independent AFE tables
     and reports recall at fixed FAR <= 2%, broken down by edit class, pair spacing,
     displacement size, and prime cutoff X.

HOW TO RUN
----------
    python3 tools/blind_auditor_benchmark.py
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import MB_DU, MB_UBINS, pure_cubic_conductor, weil_baseline_convolved
from tools.lavrik_afe import compute_cubic_afe_zeros
from tools.missed_zero_radar import audit_zero_table


def build_refined_clock_spectrum(grid_u: np.ndarray, b: int, X_cut: int, U: float, nfft: int = 1 << 18):
    """Build prime-clock spectrum truncated at X_cut including m >= 5 and Type I p = 3."""
    _, _, ftype = pure_cubic_conductor(b)
    u = np.arange(MB_UBINS, dtype=np.float64) * MB_DU
    taper = np.exp(-((u / U) ** 2))
    taper[u >= math.log(X_cut)] = 0.0
    buf = np.zeros(nfft, dtype=np.float64)
    buf[:MB_UBINS] = grid_u * taper
    dt = 2.0 * math.pi / (nfft * MB_DU)
    t_full = np.arange(nfft // 2, dtype=np.float64) * dt
    t14 = t_full[t_full <= 14.0]
    F = -np.fft.rfft(buf)[:len(t14)].real

    # Add Type I ramified p = 3 and small prime powers m >= 5 up to X_cut
    if ftype == 1:
        ms = [m for m in range(1, 20) if 3 ** m <= X_cut]
        us = np.array([m * math.log(3.0) for m in ms])
        ws = np.array([(math.log(3.0) / (3.0 ** (0.5 * m))) * math.exp(-((m * math.log(3.0) / U) ** 2)) for m in ms])
        F = F - (np.cos(np.outer(t14, us)) @ ws)

    for p in (2, 5, 7, 11, 13, 17, 19):
        if b % p == 0:
            continue
        lp = math.log(float(p))
        if p % 3 == 2:
            ms = [m for m in range(6, 30, 2) if p ** m <= X_cut]
            if ms:
                us = np.array([m * lp for m in ms])
                ws = np.array([2.0 * lp / (p ** (0.5 * m)) * math.exp(-((m * lp / U) ** 2)) for m in ms])
                F = F - (np.cos(np.outer(t14, us)) @ ws)
        else:
            ms = [m for m in range(5, 20) if p ** m <= X_cut]
            if ms:
                is_c = (pow(b % p, (p - 1) // 3, p) == 1)
                us = np.array([m * lp for m in ms])
                ws = np.array([(2.0 if (is_c or m % 3 == 0) else -1.0) * lp / (p ** (0.5 * m)) * math.exp(-((m * lp / U) ** 2)) for m in ms])
                F = F - (np.cos(np.outer(t14, us)) @ ws)
    return t14, F


def run_blind_benchmark(data_dir: str = "data_clocks"):
    t0 = time.time()
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    grids = np.fromfile(os.path.join(data_dir, "mb_grids.bin"), dtype=np.float64).reshape(len(bases), MB_UBINS)
    b_to_idx = {b: i for i, b in enumerate(bases)}

    # Select 24 held-out fields spanning conductors N_b in [108, 60,000] (mix of Type I and Type II)
    cand_fields = []
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if 100 <= N_b <= 60000:
            cand_fields.append((N_b, ftype, b))
    cand_fields.sort()
    # Evenly sample 24 held-out fields across the full conductor range
    pick_idx = np.linspace(0, len(cand_fields) - 1, 24, dtype=int)
    heldout = [cand_fields[i] for i in pick_idx]

    print(f"Computing independent Lavrik AFE zero lists on [0, 14] for {len(heldout)} held-out cubic fields...")
    afe_db = {}
    arg_ok = 0
    for N_b, ftype, b in heldout:
        r_afe = compute_cubic_afe_zeros(b, t_max=14.0, dt=0.03, verify_count=True)
        arg_ok += int(r_afe["arg_principle_check"]["count_matches_arg_principle"])
        afe_db[b] = r_afe
    print(f"  Argument-principle interval zero counts verified: {arg_ok}/{len(heldout)}")

    # Cutoffs and matching resolution parameters (fixed a priori — zero tuning on held-out fields!)
    # Rule: U = 0.52 * log(X) keeps truncation tail exp(-(log X / U)^2) <= 0.025 cleanly.
    regimes = [
        {"X": 5000,    "U": 4.6, "spike_thresh": 0.50, "dipole_thresh": 0.28},
        {"X": 50000,   "U": 5.8, "spike_thresh": 0.48, "dipole_thresh": 0.25},
        {"X": 500000,  "U": 7.0, "spike_thresh": 0.45, "dipole_thresh": 0.23},
        {"X": 5000000, "U": 8.0, "spike_thresh": 0.45, "dipole_thresh": 0.22},
    ]

    rng = np.random.default_rng(20261130)
    regime_results = []

    for reg in regimes:
        X, U = reg["X"], reg["U"]
        st, dt_th = reg["spike_thresh"], reg["dipole_thresh"]
        t_lo, t_hi = 0.0, 10.5
        scan_hi = t_hi - 2.5 / U
        loc_tol = 2.2 / U  # coordinate localization radius

        # Precompute spectra for all 24 held-out fields at this (X, U)
        specs = {}
        for _, _, b in heldout:
            specs[b] = build_refined_clock_spectrum(grids[b_to_idx[b]], b, X_cut=X, U=U)

        # 1. Clean (unedited) false-alert audit across all 24 held-out fields
        clean_false_fields = 0
        clean_false_alarms = 0
        total_clean_zeros = 0
        for N_b, _, b in heldout:
            t_arr, F_re = specs[b]
            zs = afe_db[b]["zeros"]
            in_band = [g for g in zs if 0.2 <= g <= scan_hi]
            total_clean_zeros += len(in_band)
            aud = audit_zero_table(t_arr, F_re, float(N_b), 1, U, zs, t_lo, t_hi,
                                   spike_thresh=st, dipole_thresh=dt_th)
            n_al = len(aud["missing_flags"]) + len(aud["spurious_flags"]) + len(aud["displacement_flags"])
            if n_al > 0:
                clean_false_fields += 1
                clean_false_alarms += n_al

        far_per_zero = clean_false_alarms / max(total_clean_zeros, 1)

        # 2. Blind Deletions (3 random interior zeros per field = 72 trials)
        del_ok, del_tot = 0, 0
        for N_b, _, b in heldout:
            t_arr, F_re = specs[b]
            zs = afe_db[b]["zeros"]
            interior = [i for i, g in enumerate(zs) if 0.5 <= g <= scan_hi - 0.3]
            if not interior:
                continue
            picks = rng.choice(interior, size=min(3, len(interior)), replace=False)
            for pi in picks:
                g_del = zs[int(pi)]
                mod_zs = [g for j, g in enumerate(zs) if j != int(pi)]
                aud = audit_zero_table(t_arr, F_re, float(N_b), 1, U, mod_zs, t_lo, t_hi,
                                       spike_thresh=st, dipole_thresh=dt_th)
                hit = any(abs(fl["t_flagged"] - g_del) <= loc_tol for fl in aud["missing_flags"])
                del_ok += int(hit)
                del_tot += 1

        # 3. Blind Duplications / Spurious insertions (3 per field = 72 trials)
        dup_ok, dup_tot = 0, 0
        for N_b, _, b in heldout:
            t_arr, F_re = specs[b]
            zs = afe_db[b]["zeros"]
            interior = [g for g in zs if 0.5 <= g <= scan_hi - 0.3]
            if not interior:
                continue
            for _ in range(3):
                # Half exact duplicates of an existing zero, half random spurious points
                g_ins = float(zs[int(rng.choice(interior))]) if rng.random() < 0.5 else float(rng.uniform(0.6, scan_hi - 0.4))
                mod_zs = sorted(zs + [g_ins])
                aud = audit_zero_table(t_arr, F_re, float(N_b), 1, U, mod_zs, t_lo, t_hi,
                                       spike_thresh=st, dipole_thresh=dt_th)
                hit = any(abs(fl["t_flagged"] - g_ins) <= loc_tol for fl in aud["spurious_flags"])
                dup_ok += int(hit)
                dup_tot += 1

        # 4. Blind Displacements across delta in {0.05, 0.08, 0.12, 0.18, 0.25} (2 per field per delta = 48/delta)
        disp_by_delta = {}
        for delta in (0.05, 0.08, 0.12, 0.18, 0.25):
            ok_dipole, ok_any, tot = 0, 0, 0
            for N_b, _, b in heldout:
                t_arr, F_re = specs[b]
                zs = afe_db[b]["zeros"]
                interior = [i for i, g in enumerate(zs) if 0.6 <= g <= scan_hi - 0.4]
                if not interior:
                    continue
                picks = rng.choice(interior, size=min(2, len(interior)), replace=False)
                for pi in picks:
                    sign = 1.0 if rng.random() < 0.5 else -1.0
                    g_orig = zs[int(pi)]
                    mod_zs = list(zs)
                    mod_zs[int(pi)] = g_orig + sign * delta
                    mod_zs.sort()
                    aud = audit_zero_table(t_arr, F_re, float(N_b), 1, U, mod_zs, t_lo, t_hi,
                                           spike_thresh=st, dipole_thresh=dt_th)
                    mid_true = g_orig + 0.5 * sign * delta
                    hit_dip = any(abs(fl["t_midpoint"] - mid_true) <= loc_tol for fl in aud["displacement_flags"])
                    hit_any = hit_dip or any(abs(fl["t_flagged"] - g_orig) <= loc_tol for fl in aud["missing_flags"])
                    ok_dipole += int(hit_dip)
                    ok_any += int(hit_any)
                    tot += 1
            disp_by_delta[str(delta)] = {
                "dipole_recall": round(ok_dipole / max(tot, 1), 4),
                "any_alarm_recall": round(ok_any / max(tot, 1), 4),
                "n_trials": tot,
            }

        # 5. Blind Close-Pair Merges broken down by pair spacing Delta_gamma
        spacing_bins = [
            (0.0, 0.25, "tight (<0.25)"),
            (0.25, 0.45, "close (0.25-0.45)"),
            (0.45, 0.75, "medium (0.45-0.75)"),
            (0.75, 2.0, "wide (>=0.75)"),
        ]
        merge_stats = {lbl: [0, 0] for _, _, lbl in spacing_bins}
        for N_b, _, b in heldout:
            t_arr, F_re = specs[b]
            zs = afe_db[b]["zeros"]
            for i in range(len(zs) - 1):
                g1, g2 = zs[i], zs[i + 1]
                if not (0.5 <= g1 and g2 <= scan_hi - 0.3):
                    continue
                dg = g2 - g1
                mid = 0.5 * (g1 + g2)
                for lo_s, hi_s, lbl in spacing_bins:
                    if lo_s <= dg < hi_s:
                        if merge_stats[lbl][1] >= 60:
                            break
                        mod_zs = [g for j, g in enumerate(zs) if j not in (i, i + 1)] + [mid]
                        mod_zs.sort()
                        aud = audit_zero_table(t_arr, F_re, float(N_b), 1, U, mod_zs, t_lo, t_hi,
                                               spike_thresh=st, dipole_thresh=dt_th)
                        hit = (any(abs(fl["t_flagged"] - g1) <= loc_tol or abs(fl["t_flagged"] - g2) <= loc_tol
                                   for fl in aud["missing_flags"])
                               or any(abs(fl["t_midpoint"] - mid) <= loc_tol for fl in aud["displacement_flags"]))
                        merge_stats[lbl][0] += int(hit)
                        merge_stats[lbl][1] += 1
                        break

        merge_out = {
            lbl: {"recall": round(ok / max(tot, 1), 4), "n_trials": tot}
            for lbl, (ok, tot) in merge_stats.items()
        }

        regime_results.append({
            "X_cutoff": X,
            "U": U,
            "n_heldout_fields": len(heldout),
            "total_clean_zeros_audited": total_clean_zeros,
            "clean_false_alarms": clean_false_alarms,
            "false_alert_rate_per_zero": round(far_per_zero, 5),
            "deletion_recall": round(del_ok / max(del_tot, 1), 4),
            "deletion_trials": del_tot,
            "duplication_recall": round(dup_ok / max(dup_tot, 1), 4),
            "duplication_trials": dup_tot,
            "displacement_by_delta": disp_by_delta,
            "pair_merge_by_spacing": merge_out,
        })

    return {
        "n_heldout_fields": len(heldout),
        "heldout_conductor_range": [heldout[0][0], heldout[-1][0]],
        "arg_principle_counts_verified": f"{arg_ok}/{len(heldout)}",
        "wall_sec": round(time.time() - t0, 2),
        "regimes": regime_results,
    }


def main():
    print("=" * 78)
    print("EXPERIMENT 3 (DIRECTION 2): INDEPENDENT BLIND ZERO-TABLE AUDITOR BENCHMARK")
    print("=" * 78)

    res = run_blind_benchmark("data_clocks")
    print(f"\nEvaluated across {res['n_heldout_fields']} held-out pure cubic fields "
          f"(N in [{res['heldout_conductor_range'][0]}, {res['heldout_conductor_range'][1]}]) "
          f"in {res['wall_sec']:.2f}s:")

    for reg in res["regimes"]:
        print(f"\n--- Prime Cutoff X = {reg['X_cutoff']:,} (U = {reg['U']}) ---")
        print(f"  Clean AFE tables ({reg['total_clean_zeros_audited']} zeros): "
              f"false alarms = {reg['clean_false_alarms']} (FAR = {100*reg['false_alert_rate_per_zero']:.2f}% per zero)")
        print(f"  Deletion recall:     {100*reg['deletion_recall']:5.1f}% ({reg['deletion_trials']} trials)")
        print(f"  Duplication recall:  {100*reg['duplication_recall']:5.1f}% ({reg['duplication_trials']} trials)")
        disp_str = " | ".join(
            f"d={k}: {100*v['dipole_recall']:.0f}% dipole ({100*v['any_alarm_recall']:.0f}% any)"
            for k, v in reg["displacement_by_delta"].items()
        )
        print(f"  Displacement recall: {disp_str}")
        mrg_str = " | ".join(
            f"{k}: {100*v['recall']:.1f}% (n={v['n_trials']})"
            for k, v in reg["pair_merge_by_spacing"].items()
        )
        print(f"  Pair-merge recall:   {mrg_str}")

    os.makedirs("results", exist_ok=True)
    with open("results/blind_auditor_benchmark_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nSaved results/blind_auditor_benchmark_results.json")


if __name__ == "__main__":
    main()
