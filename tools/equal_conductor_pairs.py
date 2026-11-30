#!/usr/bin/env python3
"""
tools/equal_conductor_pairs.py
==============================
EXPERIMENT 1: Equal-Conductor Pure Cubic Fields as a Controlled Experiment

WHAT IT DOES
------------
Two distinct pure cubic fields with identical absolute discriminant N_b and
identical archimedean factor Gamma_C(s) — starting with the canonical pair
K_6 = Q(6^{1/3}) and K_12 = Q(12^{1/3}), both Type II with N = 972 — share the
EXACT same Weil conductor and gamma baseline. Subtracting their prime-clock
spectra cancels both the conductor term (1/2)*log(N) and the archimedean
digamma term identically:

    Delta F_{0.5}(t) = Re F_{0.5}^{(b1)}(t) - Re F_{0.5}^{(b2)}(t)
                     = (sqrt(pi)*U/2) * [ sum_{gamma in Z(b1)} exp(-(t-gamma)^2 U^2/4)
                                        - sum_{gamma in Z(b2)} exp(-(t-gamma)^2 U^2/4) ].

This turns the prime-side explicit formula into a clean controlled experiment:
  1. FLAGSHIP PAIR (K_6 vs K_12, N = 972):
     - Computes independent ~12-digit Lavrik AFE zeros for both L_{3,6} and L_{3,12};
     - Compares the clock difference spectrum Delta F_{0.5}(t) directly against the
       exact zero-predicted difference Delta W_U(t) (verifying baseline cancellation
       and quantitative agreement);
     - Progressively adds bands of primes p <= P (P = 20, 50, 100, 300, 1000, 5000,
       50000, 5e6) to measure how much prime data is needed to recover the low-lying
       spectral difference and which single small primes (starting with p = 7, where
       a_6(7) = +2 vs a_12(7) = -1) dominate the low-zero separation.
  2. FAMILY-WIDE EQUAL-CONDUCTOR CENSUS:
     - Identifies EVERY equal-conductor pair (and triplet/quadruplet!) across all
       1,000 pure cubic fields Q(b^{1/3}) in `data_clocks/mb_grids.bin`;
     - Runs progressive prime-band ablation across all equal-conductor pairs (matching
       both conductor N_b and ramification Type I/II), measuring the distribution of
       prime cutoffs needed to recover 50%, 80%, and 95% of the low-lying spectral
       difference on t in [0, 8], and quantifying how often the first 5 distinguishing
       primes account for >50% of the signal.

HOW TO RUN
----------
    python3 tools/equal_conductor_pairs.py
"""

import json
import math
import os
import sys
import time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import MB_DU, MB_UBINS, pure_cubic_conductor
from tools.lavrik_afe import compute_cubic_afe_zeros


def sieve_primes(limit: int) -> np.ndarray:
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    return np.nonzero(sieve)[0]


def cubic_trace_prime_powers(b: int, primes: np.ndarray, X: int) -> tuple:
    """
    Exact von Mangoldt trace a_{3,b}(p^m) for all prime powers p^m <= X,
    including exact ramified p = 3 (Type I: a(3^m) = 1; Type II: 0) and p | b (0).
    For p == 1 mod 3, p !| b:
      cube:     a(p^m) = +2 for all m >= 1
      non-cube: a(p^m) = -1 if m%3 != 0 else +2
    For p == 2 mod 3, p !| b:
      a(p^m) = 0 if m odd else +2
    Returns arrays (u_vals, weights, prime_p) for all nonzero prime-power terms.
    """
    _, _, ftype = pure_cubic_conductor(b)
    u_list = []
    w_list = []
    p_list = []
    for p_np in primes:
        p = int(p_np)
        if b % p == 0:
            continue
        lp = math.log(float(p))
        if p == 3:
            if ftype != 1:
                continue
            pk = 3
            m = 1
            while pk <= X:
                u_list.append(m * lp)
                w_list.append(lp / math.sqrt(float(pk)))
                p_list.append(3)
                pk *= 3
                m += 1
        elif p % 3 == 2:
            # Nonzero only at even powers m = 2, 4, 6, ...
            p2 = p * p
            pk = p2
            m = 2
            while pk <= X:
                u_list.append(m * lp)
                w_list.append(2.0 * lp / math.sqrt(float(pk)))
                p_list.append(p)
                if pk > X // p2:
                    break
                pk *= p2
                m += 2
        else:
            is_cube = (pow(b % p, (p - 1) // 3, p) == 1)
            pk = p
            m = 1
            while pk <= X:
                if is_cube or (m % 3 == 0):
                    a = 2.0
                else:
                    a = -1.0
                u_list.append(m * lp)
                w_list.append(a * lp / math.sqrt(float(pk)))
                p_list.append(p)
                if pk > X // p:
                    break
                pk *= p
                m += 1
    return np.array(u_list), np.array(w_list), np.array(p_list, dtype=np.int32)


def diff_prime_terms(b1: int, b2: int, primes: np.ndarray, X: int):
    """
    Compute ONLY the exact nonzero prime-power differences (a_{b1}(p^m) - a_{b2}(p^m))
    for two pure cubic fields of the SAME conductor N_b and SAME ramification Type.
    Remark: for p == 2 mod 3 (p !| b1*b2), a_{b1}(p^m) == a_{b2}(p^m) identically!
    So ONLY primes p == 1 mod 3 where one of b1, b2 is a cube and the other is not
    (at powers m not divisible by 3) contribute to the spectral difference!
    """
    u_list, w_list, p_list, da_list = [], [], [], []
    for p_np in primes:
        p = int(p_np)
        if p % 3 != 1:
            continue
        if (b1 % p == 0) or (b2 % p == 0):
            continue
        c1 = (pow(b1 % p, (p - 1) // 3, p) == 1)
        c2 = (pow(b2 % p, (p - 1) // 3, p) == 1)
        if c1 == c2:
            continue
        da = 3.0 if (c1 and not c2) else -3.0  # (+2 - (-1)) = +3 or (-1 - (+2)) = -3
        lp = math.log(float(p))
        pk = p
        m = 1
        while pk <= X:
            if m % 3 != 0:
                u_list.append(m * lp)
                w_list.append(da * lp / math.sqrt(float(pk)))
                p_list.append(p)
                da_list.append(da)
            if pk > X // p:
                break
            pk *= p
            m += 1
    return (np.array(u_list, dtype=np.float64),
            np.array(w_list, dtype=np.float64),
            np.array(p_list, dtype=np.int32),
            np.array(da_list, dtype=np.float64))


def eval_diff_spectrum_direct(t: np.ndarray, u_arr: np.ndarray, w_arr: np.ndarray, U: float) -> np.ndarray:
    """Exact direct evaluation of Delta F_{0.5}(t) = -sum w_k * exp(-(u_k/U)^2) * cos(t * u_k)."""
    if len(u_arr) == 0:
        return np.zeros_like(t)
    wt = w_arr * np.exp(-((u_arr / U) ** 2))
    # Chunked matrix multiply for memory efficiency
    out = np.zeros_like(t)
    chunk = 4096
    for s in range(0, len(u_arr), chunk):
        out -= np.cos(np.outer(t, u_arr[s:s + chunk])) @ wt[s:s + chunk]
    return out


def eval_afe_diff_comb(t: np.ndarray, z1: list, z2: list, U: float) -> np.ndarray:
    """Exact zero-predicted difference Delta W_U(t) from independent AFE zero lists."""
    H1 = 0.5 * math.sqrt(math.pi) * U
    out = np.zeros_like(t)
    for g in z1:
        out += H1 * (np.exp(-((t - g) ** 2) * (U ** 2) / 4.0)
                     + np.exp(-((t + g) ** 2) * (U ** 2) / 4.0))
    for g in z2:
        out -= H1 * (np.exp(-((t - g) ** 2) * (U ** 2) / 4.0)
                     + np.exp(-((t + g) ** 2) * (U ** 2) / 4.0))
    return out


def analyze_flagship_pair(b1: int = 6, b2: int = 12, U: float = 6.5, X: int = 500000):
    N1, _, t1 = pure_cubic_conductor(b1)
    N2, _, t2 = pure_cubic_conductor(b2)
    assert N1 == N2 and t1 == t2, f"Fields {b1}, {b2} do not have identical conductor/type!"

    # 1. Independent Lavrik AFE zeros up to t = 18.0 (plenty of guard above [0, 12])
    afe1 = compute_cubic_afe_zeros(b1, t_max=18.0)
    afe2 = compute_cubic_afe_zeros(b2, t_max=18.0)

    t_grid = np.linspace(0.0, 12.0, 1201)
    afe_diff = eval_afe_diff_comb(t_grid, afe1["zeros"], afe2["zeros"], U=U)

    primes = sieve_primes(X)
    u_arr, w_arr, p_arr, _ = diff_prime_terms(b1, b2, primes, X)
    full_clock_diff = eval_diff_spectrum_direct(t_grid, u_arr, w_arr, U=U)

    # Agreement between prime-clock difference and independent AFE zero difference
    corr_afe = float(np.corrcoef(full_clock_diff, afe_diff)[0, 1])
    H1 = 0.5 * math.sqrt(math.pi) * U
    rms_afe_units = float(np.sqrt(np.mean((full_clock_diff - afe_diff) ** 2)) / H1)

    # Progressive prime-band ablation
    band_cutoffs = [10, 20, 50, 100, 250, 500, 1000, 2500, 10000, 50000, X]
    bands = []
    tot_energy = float(np.sum(afe_diff ** 2))
    for P in band_cutoffs:
        m = p_arr <= P
        sub = eval_diff_spectrum_direct(t_grid, u_arr[m], w_arr[m], U=U)
        r = float(np.corrcoef(sub, afe_diff)[0, 1]) if np.std(sub) > 0 else 0.0
        r2 = float(1.0 - np.sum((afe_diff - sub) ** 2) / tot_energy)
        n_dist_primes = int(len(np.unique(p_arr[m])))
        bands.append({
            "P_max": int(P),
            "n_distinguishing_primes": n_dist_primes,
            "corr_vs_AFE": round(r, 4),
            "R2_vs_AFE": round(r2, 4),
            "rms_H1_units": round(float(np.sqrt(np.mean((afe_diff - sub) ** 2)) / H1), 4),
        })

    # Individual single-prime contributions (top 10 smallest distinguishing primes)
    unique_ps = np.unique(p_arr)[:10]
    single_primes = []
    for p_val in unique_ps:
        m = p_arr == p_val
        sp = eval_diff_spectrum_direct(t_grid, u_arr[m], w_arr[m], U=U)
        # Signed projection onto afe_diff (fractional variance contribution)
        frac = float(np.dot(sp, afe_diff) / tot_energy)
        c1 = (pow(b1 % int(p_val), (int(p_val) - 1) // 3, int(p_val)) == 1)
        single_primes.append({
            "p": int(p_val),
            "a_b1": 2 if c1 else -1,
            "a_b2": -1 if c1 else 2,
            "delta_a": 3 if c1 else -3,
            "projection_fraction_of_AFE_diff": round(frac, 4),
            "corr_alone_vs_AFE": round(float(np.corrcoef(sp, afe_diff)[0, 1]), 4),
        })

    return {
        "pair": [b1, b2],
        "conductor": N1,
        "type": t1,
        "U": U,
        "X_primes": X,
        "afe_zeros_b1_first6": [round(z, 6) for z in afe1["zeros"][:6]],
        "afe_zeros_b2_first6": [round(z, 6) for z in afe2["zeros"][:6]],
        "clock_vs_AFE_corr": round(corr_afe, 6),
        "clock_vs_AFE_rms_H1_units": round(rms_afe_units, 5),
        "progressive_bands": bands,
        "top_single_primes": single_primes,
    }


def analyze_all_equal_conductor_pairs(data_dir: str = "data_clocks", U: float = 6.5):
    """
    Find EVERY equal-conductor multiplet among the 1,000 pure cubic fields in
    `mb_bases.bin` / `mb_grids.bin`, verify baseline cancellation across ALL
    pairs, and measure how much prime data is needed to recover the low-lying
    spectral difference on t in [0, 8].
    """
    bases_path = os.path.join(data_dir, "mb_bases.bin")
    grids_path = os.path.join(data_dir, "mb_grids.bin")
    bases = [int(b) for b in np.fromfile(bases_path, dtype=np.int32)]
    nb = len(bases)
    grids = np.fromfile(grids_path, dtype=np.float64).reshape(nb, MB_UBINS)

    by_cond = defaultdict(list)
    for idx, b in enumerate(bases):
        N_b, rad_b, ftype = pure_cubic_conductor(b)
        by_cond[(N_b, ftype)].append((idx, b))

    multiplets = {k: v for k, v in by_cond.items() if len(v) >= 2}
    # Build all canonical pairs from each multiplet (limit huge quadruplets cleanly: all pairs)
    pairs = []
    for (N_b, ftype), members in sorted(multiplets.items()):
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.append((N_b, ftype, members[i][0], members[i][1], members[j][0], members[j][1]))

    # Precompute FFT of full X = 5e6 difference directly from mb_grids!
    nfft = 1 << 17
    u_vec = np.arange(MB_UBINS, dtype=np.float64) * MB_DU
    taper = np.exp(-((u_vec / U) ** 2))
    taper[u_vec >= math.log(5e6)] = 0.0
    dt = 2.0 * math.pi / (nfft * MB_DU)
    t_full = np.arange(nfft // 2, dtype=np.float64) * dt
    m8 = t_full <= 8.0
    t8 = t_full[m8]

    # Measure progressive prime-cutoff recovery on every pair using u_cut = log(P)
    cutoffs = [30, 100, 300, 1000, 3000, 10000, 50000, 500000]
    u_cuts = [math.log(P) for P in cutoffs]

    # Precompute small primes <= 500 for exact first-5-primes dominance check
    small_primes = sieve_primes(500)

    r_by_P = {P: [] for P in cutoffs}
    r2_by_P = {P: [] for P in cutoffs}
    top5_r2 = []
    pair_summaries = []

    buf = np.zeros(nfft, dtype=np.float64)
    for N_b, ftype, i1, b1, i2, b2 in pairs:
        dg = grids[i1] - grids[i2]
        buf[:MB_UBINS] = dg * taper
        buf[MB_UBINS:] = 0.0
        ref = -np.fft.rfft(buf)[:len(t8)].real
        ref_energy = float(np.sum(ref ** 2))
        if ref_energy < 1e-12:
            continue

        row_r2 = {}
        for P, uc in zip(cutoffs, u_cuts):
            buf[:MB_UBINS] = np.where(u_vec <= uc, dg * taper, 0.0)
            buf[MB_UBINS:] = 0.0
            sub = -np.fft.rfft(buf)[:len(t8)].real
            r = float(np.corrcoef(sub, ref)[0, 1]) if np.std(sub) > 0 else 0.0
            r2 = float(1.0 - np.sum((ref - sub) ** 2) / ref_energy)
            r_by_P[P].append(r)
            r2_by_P[P].append(r2)
            row_r2[P] = r2

        # Check dominance of the FIRST 5 distinguishing primes p == 1 mod 3
        u_d, w_d, p_d, _ = diff_prime_terms(b1, b2, small_primes, 500)
        uniq_5 = np.unique(p_d)[:5]
        if len(uniq_5) > 0:
            m5 = np.isin(p_d, uniq_5)
            sub5 = eval_diff_spectrum_direct(t8, u_d[m5], w_d[m5], U=U)
            r2_5 = float(1.0 - np.sum((ref - sub5) ** 2) / ref_energy)
        else:
            r2_5 = 0.0
        top5_r2.append(r2_5)

        pair_summaries.append({
            "b1": b1, "b2": b2, "N": N_b, "type": ftype,
            "R2_P100": round(row_r2[100], 3),
            "R2_P1000": round(row_r2[1000], 3),
            "R2_P10000": round(row_r2[10000], 3),
            "R2_first5_primes": round(r2_5, 3),
        })

    # Multiplet size histogram
    size_counts = defaultdict(int)
    for members in multiplets.values():
        size_counts[len(members)] += 1

    band_agg = []
    for P in cutoffs:
        arr_r = np.array(r_by_P[P])
        arr_r2 = np.array(r2_by_P[P])
        band_agg.append({
            "P_max": P,
            "median_corr": round(float(np.median(arr_r)), 4),
            "mean_corr": round(float(np.mean(arr_r)), 4),
            "median_R2": round(float(np.median(arr_r2)), 4),
            "iqr_R2": [round(float(np.percentile(arr_r2, 25)), 4),
                       round(float(np.percentile(arr_r2, 75)), 4)],
        })

    top5_arr = np.array(top5_r2)
    most_small_prime_dom = sorted(pair_summaries, key=lambda d: -d["R2_first5_primes"])[:8]

    return {
        "n_fields_scanned": nb,
        "n_equal_conductor_groups": len(multiplets),
        "multiplet_size_histogram": dict(sorted(size_counts.items())),
        "n_equal_conductor_pairs": len(pair_summaries),
        "U": U,
        "band_recovery_across_all_pairs": band_agg,
        "first5_primes_R2_median": round(float(np.median(top5_arr)), 4),
        "first5_primes_R2_max": round(float(np.max(top5_arr)), 4),
        "frac_pairs_first5_R2_gt_0p25": round(float(np.mean(top5_arr > 0.25)), 4),
        "most_small_prime_dominated_pairs": most_small_prime_dom,
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("EXPERIMENT 1: EQUAL-CONDUCTOR PURE CUBIC FIELDS (CONTROLLED EXPERIMENT)")
    print("=" * 78)

    flag = analyze_flagship_pair(6, 12, U=6.5, X=500000)
    print(f"\n[1] Flagship Pair: K_6 = Q(6^{{1/3}}) vs K_12 = Q(12^{{1/3}}) (both Type {flag['type']}, N = {flag['conductor']})")
    print(f"  Independent Lavrik AFE zeros K_6:  {flag['afe_zeros_b1_first6']}")
    print(f"  Independent Lavrik AFE zeros K_12: {flag['afe_zeros_b2_first6']}")
    print(f"  Prime-clock diff vs AFE zero diff (t in [0, 12], U={flag['U']}): "
          f"r = {flag['clock_vs_AFE_corr']:.6f}, RMS = {flag['clock_vs_AFE_rms_H1_units']:.5f} H_1 units")

    print("\n  Top single distinguishing primes (p == 1 mod 3, where only one of 6, 12 is a cube):")
    for sp in flag["top_single_primes"][:7]:
        print(f"    p = {sp['p']:3d}: a_6 = {sp['a_b1']:+d}, a_12 = {sp['a_b2']:+d} (delta = {sp['delta_a']:+d}) | "
              f"proj frac = {sp['projection_fraction_of_AFE_diff']:+.4f} | corr alone = {sp['corr_alone_vs_AFE']:+.4f}")

    print("\n  Progressive prime-band recovery of K_6 - K_12 difference (vs independent AFE):")
    print(f"    {'P_max':>8} {'#dist p':>8} {'corr r':>9} {'R^2':>9} {'RMS (H_1)':>10}")
    print("    " + "-" * 48)
    for b in flag["progressive_bands"]:
        print(f"    {b['P_max']:>8d} {b['n_distinguishing_primes']:>8d} "
              f"{b['corr_vs_AFE']:>9.4f} {b['R2_vs_AFE']:>9.4f} {b['rms_H1_units']:>10.4f}")

    fam = analyze_all_equal_conductor_pairs("data_clocks", U=6.5)
    print(f"\n[2] Family-Wide Equal-Conductor Census ({fam['n_fields_scanned']} pure cubic fields):")
    print(f"  Found {fam['n_equal_conductor_groups']} equal-conductor multiplets -> "
          f"{fam['n_equal_conductor_pairs']} pairs (size histogram: {fam['multiplet_size_histogram']})")
    print(f"  First 5 distinguishing primes R^2 on t in [0, 8]: median = {fam['first5_primes_R2_median']:.4f}, "
          f"max = {fam['first5_primes_R2_max']:.4f}, frac(R^2 > 0.25) = {fam['frac_pairs_first5_R2_gt_0p25']:.3f}")
    print("\n  Progressive prime-cutoff recovery across ALL equal-conductor pairs:")
    print(f"    {'P_max':>8} {'med r':>9} {'med R^2':>9} {'IQR R^2':>18}")
    print("    " + "-" * 48)
    for b in fam["band_recovery_across_all_pairs"]:
        print(f"    {b['P_max']:>8d} {b['median_corr']:>9.4f} {b['median_R2']:>9.4f} "
              f"[{b['iqr_R2'][0]:.3f}, {b['iqr_R2'][1]:.3f}]")

    print("\n  Most small-prime-dominated equal-conductor pairs (top 5 by first-5-primes R^2):")
    for p in fam["most_small_prime_dominated_pairs"][:5]:
        print(f"    (b1={p['b1']:4d}, b2={p['b2']:4d}, N={p['N']:8d}, Type {p['type']}): "
              f"first-5 R^2 = {p['R2_first5_primes']:.3f} | P<=100 R^2 = {p['R2_P100']:.3f} | P<=1000 R^2 = {p['R2_P1000']:.3f}")

    os.makedirs("results", exist_ok=True)
    with open("results/equal_conductor_pairs_results.json", "w") as f:
        json.dump({"flagship_K6_K12": flag, "family_census": fam}, f, indent=2)
    print(f"\nSaved results/equal_conductor_pairs_results.json ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
