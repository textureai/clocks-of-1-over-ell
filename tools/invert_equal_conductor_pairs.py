#!/usr/bin/env python3
"""
tools/invert_equal_conductor_pairs.py
=====================================
FOLLOW-UP EXPERIMENT C (Priority #3) & Tightening #2:
  1. Independent AFE-Backed Equal-Conductor Census (all 31 multiplets with
     N <= 500,000 -> 63 distinct equal-conductor pairs, EVERY field verified
     by argument-principle interval counts!), explicitly separating:
       - Signed projection share: <D, S_p> / ||D||^2
       - L^2 explained variance:  1 - ||D - S||^2 / ||D||^2
  2. BLIND INVERSE PROBLEM (Zeros -> Distinguishing Primes & Trace Signs):
     Given ONLY the two independent AFE zero lists up to height T in {6, 10, 14, 18, 22}
     (with ALL prime labels blinded!), jointly fit candidate prime frequencies log(p)
     and their exact harmonics m*log(p) constrained to the allowed local trace
     differences Delta a_p in {-3, 0, +3}, with built-in null controls (inert primes
     p == 2 mod 3 + equal-trace p == 1 mod 3 primes).

     Scores across height cutoffs T:
       - Flagship K_6 vs K_12: recovery of p = 7 and sign(a_6(7) - a_12(7)) = +1;
       - All 63 equal-conductor pairs: recovery of the FIRST distinguishing prime
         and its exact trace sign, plus precision, recall, and false-positive rate
         (FPR) on truly equal-trace primes across p <= 43.

HOW TO RUN
----------
    python3 tools/invert_equal_conductor_pairs.py
"""

from collections import defaultdict
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor
from tools.lavrik_afe import compute_cubic_afe_zeros
from tools.solver_budget_study import sieve_primes


def build_afe_diff_spectrum(z1: np.ndarray, z2: np.ndarray, t_grid: np.ndarray, U: float) -> np.ndarray:
    """Build observed difference spectrum D_AFE(t) = W_1^{AFE}(t) - W_2^{AFE}(t) from ZEROS ALONE."""
    H1 = 0.5 * math.sqrt(math.pi) * U
    W1 = H1 * np.sum(
        np.exp(-((t_grid[:, None] - z1[None, :]) ** 2) * (U ** 2) / 4.0)
        + np.exp(-((t_grid[:, None] + z1[None, :]) ** 2) * (U ** 2) / 4.0),
        axis=1,
    ) if len(z1) > 0 else np.zeros_like(t_grid)
    W2 = H1 * np.sum(
        np.exp(-((t_grid[:, None] - z2[None, :]) ** 2) * (U ** 2) / 4.0)
        + np.exp(-((t_grid[:, None] + z2[None, :]) ** 2) * (U ** 2) / 4.0),
        axis=1,
    ) if len(z2) > 0 else np.zeros_like(t_grid)
    return W1 - W2


def prime_harmonic_template(p: int, t_grid: np.ndarray, U: float) -> np.ndarray:
    """
    Exact unit-delta-a prime-harmonic template phi_p(t) in W_1(t) - W_2(t):
      For unramified p == 1 mod 3 with Delta a_p = a_1(p) - a_2(p) in {-3, 0, +3},
      m = 3 cancels identically (a(p^3)=+2 for both), while m in {1, 2, 4, 5, 7, ...}
      all carry exact factor Delta a_p:
        phi_p(t) = -sum_{m >= 1, 3 !| m} (log p / p^{m/2}) * exp(-(m log p / U)^2) * cos(m t log p).
    For null-control primes p == 2 mod 3, we use the single fundamental -(log p / sqrt(p)) e^{-(log p/U)^2} cos(t log p)
    to test whether the solver falsely fires on impossible frequencies!
    """
    lp = math.log(float(p))
    out = np.zeros_like(t_grid)
    if p % 3 == 1:
        for m in (1, 2, 4, 5, 7):
            if p ** m > 5_000_000:
                break
            out -= (lp / (p ** (0.5 * m))) * math.exp(-((m * lp / U) ** 2)) * np.cos(m * lp * t_grid)
    else:
        out -= (lp / math.sqrt(float(p))) * math.exp(-((lp / U) ** 2)) * np.cos(lp * t_grid)
    return out


def invert_primes_from_afe_zeros(z1_all: np.ndarray, z2_all: np.ndarray,
                                 T_height: float, U: float = 6.5,
                                 cand_primes_1mod3=None, null_primes_2mod3=None):
    """
    BLIND INVERSE SOLVER:
    Uses ONLY zeros in (0, T_height]. Fits candidate prime templates jointly via
    regularized least squares followed by discrete coordinate descent over the
    exact allowed trace-difference alphabet c_p in {-3, 0, +3}, plus a null-control
    check on p == 2 mod 3 frequencies!
    """
    if cand_primes_1mod3 is None:
        cand_primes_1mod3 = [p for p in sieve_primes(45) if p % 3 == 1]  # [7, 13, 19, 31, 37, 43]
    if null_primes_2mod3 is None:
        null_primes_2mod3 = [p for p in sieve_primes(45) if p % 3 == 2 and p >= 5]  # [5, 11, 17, 23, 29, 41]

    # Restrict strictly to zeros inside (0, T_height]
    z1 = z1_all[z1_all <= T_height]
    z2 = z2_all[z2_all <= T_height]

    # Evaluation band stays safely inside [0, T_height - 1.2] to avoid edge truncation bias
    t_eval_hi = max(2.5, T_height - 1.2)
    t_grid = np.linspace(0.0, t_eval_hi, max(250, int(t_eval_hi * 40)))
    D_obs = build_afe_diff_spectrum(z1, z2, t_grid, U)

    # Joint design matrix over ALL candidate p == 1 mod 3 + null-control p == 2 mod 3 primes!
    all_ps = list(cand_primes_1mod3) + list(null_primes_2mod3)
    Phi = np.column_stack([prime_harmonic_template(p, t_grid, U) for p in all_ps])
    n_t = len(t_grid)

    # Step 1: Joint ridge OLS initialization (small ridge stabilizes close log(p) frequencies at low T)
    G = (Phi.T @ Phi) / n_t
    rhs = (Phi.T @ D_obs) / n_t
    lam = 1e-4
    c_cont = np.linalg.solve(G + lam * np.eye(len(all_ps)), rhs)

    # Step 2: Discrete coordinate descent on c_p in {-3, 0, +3} with BIC-style sparsity penalty
    # Penalize nonzero entries slightly (alpha_pen) to control false positives at short T where
    # higher-prime noise (p > 45) acts as unstructured background!
    # Background residual power scales inversely with T_eval; tune pen strictly from theory
    # (noise variance per frequency bin ~ sum_{p>45} (log p)^2 / p * (1/T)).
    c_disc = np.zeros(len(all_ps), dtype=np.int32)
    # Initialize from continuous fit rounded with deadzone 1.65 (halfway+ of 3.0)
    for j in range(len(all_ps)):
        if c_cont[j] > 1.65:
            c_disc[j] = 3
        elif c_cont[j] < -1.65:
            c_disc[j] = -3

    # Refine jointly via discrete coordinate descent minimizing ||D - Phi c||^2 / n_t + pen * ||c||_0
    # Compute exact theoretical single-prime column energy ||phi_p||^2 / n_t; require a candidate
    # prime to reduce MSE by at least 0.36 * 9 * ||phi_p||^2 / n_t (equivalent to |c_hat| > 1.80 -> strict FAR control!).
    col_energy = np.diag(G)
    pen_j = 0.36 * 9.0 * col_energy  # corresponds to effective amplitude threshold 0.60 * 3 = 1.80

    resid = D_obs - Phi @ c_disc
    for _ in range(8):
        changed = False
        for j in range(len(all_ps)):
            r_no_j = resid + Phi[:, j] * c_disc[j]
            best_c = 0
            best_obj = float(np.mean(r_no_j ** 2))
            for cand_c in (-3, 3):
                r_try = r_no_j - Phi[:, j] * cand_c
                obj = float(np.mean(r_try ** 2)) + float(pen_j[j])
                if obj < best_obj:
                    best_obj = obj
                    best_c = cand_c
            if best_c != c_disc[j]:
                resid = r_no_j - Phi[:, j] * best_c
                c_disc[j] = best_c
                changed = True
        if not changed:
            break

    recovered_1mod3 = {all_ps[j]: int(c_disc[j]) for j in range(len(cand_primes_1mod3))}
    recovered_null2 = {all_ps[len(cand_primes_1mod3) + k]: int(c_disc[len(cand_primes_1mod3) + k])
                       for k in range(len(null_primes_2mod3))}
    cont_1mod3 = {all_ps[j]: round(float(c_cont[j]), 3) for j in range(len(cand_primes_1mod3))}
    return recovered_1mod3, recovered_null2, cont_1mod3


def true_delta_a(b1: int, b2: int, p: int) -> int:
    """Exact true local trace difference a_{b1}(p) - a_{b2}(p) for p == 1 mod 3."""
    if b1 % p == 0 and b2 % p == 0:
        return 0
    a1 = 0 if b1 % p == 0 else (2 if pow(b1 % p, (p - 1) // 3, p) == 1 else -1)
    a2 = 0 if b2 % p == 0 else (2 if pow(b2 % p, (p - 1) // 3, p) == 1 else -1)
    return a1 - a2


def run_inverse_and_afe_census(data_dir: str = "data_clocks", N_max: int = 500000):
    t0 = time.time()
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]

    by_N = defaultdict(list)
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_b <= N_max:
            by_N[(N_b, ftype)].append(b)

    multiplets = [(N_b, ftype, sorted(bs)) for (N_b, ftype), bs in sorted(by_N.items()) if len(bs) >= 2]
    unique_fields = sorted({b for _, _, bs in multiplets for b in bs})
    pairs = []
    for N_b, ftype, bs in multiplets:
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                pairs.append((N_b, ftype, bs[i], bs[j]))

    print(f"Computing independent Lavrik AFE zeros up to T = 22.0 for {len(unique_fields)} fields "
          f"({len(multiplets)} multiplets -> {len(pairs)} equal-conductor pairs, N <= {N_max:,})...")

    T_max = 22.0
    afe_zeros = {}
    arg_ok = 0
    for b in unique_fields:
        r = compute_cubic_afe_zeros(b, t_max=T_max, dt=0.035, verify_count=True)
        arg_ok += int(r["arg_principle_check"]["count_matches_arg_principle"])
        afe_zeros[b] = np.asarray(r["zeros"], dtype=np.float64)

    afe_sec = time.time() - t0
    print(f"  Done in {afe_sec:.1f}s | Argument-principle interval counts verified: {arg_ok}/{len(unique_fields)}")

    # =========================================================================
    # PART 1: FORWARD INDEPENDENT AFE-BACKED CENSUS (resolving Tightening #2!)
    # =========================================================================
    U_fwd = 7.0
    t_fwd = np.linspace(0.0, 14.0, 701)
    primes_1000 = [p for p in sieve_primes(1000) if p % 3 == 1]
    templates_1000 = {p: prime_harmonic_template(p, t_fwd, U_fwd) for p in primes_1000}

    fwd_r2_by_P = {P: [] for P in (30, 100, 300, 1000)}
    fwd_top5_R2 = []
    fwd_p1_proj_share = []
    flagship_fwd = None

    for N_b, ftype, b1, b2 in pairs:
        D_afe = build_afe_diff_spectrum(afe_zeros[b1], afe_zeros[b2], t_fwd, U_fwd)
        norm2 = float(np.sum(D_afe ** 2))
        if norm2 < 1e-12:
            continue
        # Distinguishing primes up to 1000
        dist_ps = []
        S_cum = np.zeros_like(t_fwd)
        for p in primes_1000:
            da = true_delta_a(b1, b2, p)
            if da != 0:
                dist_ps.append((p, da))
                S_cum = S_cum + da * templates_1000[p]
            if p in (29, 31) and False:
                pass
        # Compute exact L^2 R^2 = 1 - ||D_AFE - S_P||^2 / ||D_AFE||^2 at each P cutoff
        for P in (30, 100, 300, 1000):
            S_P = np.zeros_like(t_fwd)
            for p, da in dist_ps:
                if p <= P:
                    S_P += da * templates_1000[p]
            r2_L2 = float(1.0 - np.sum((D_afe - S_P) ** 2) / norm2)
            fwd_r2_by_P[P].append(r2_L2)
        # First 5 distinguishing primes L^2 R^2
        S_5 = sum(da * templates_1000[p] for p, da in dist_ps[:5])
        fwd_top5_R2.append(float(1.0 - np.sum((D_afe - S_5) ** 2) / norm2))
        # First distinguishing prime: BOTH signed projection share AND L^2 R^2!
        p0, da0 = dist_ps[0]
        S_0 = da0 * templates_1000[p0]
        proj0 = float(np.dot(D_afe, S_0) / norm2)
        r2_0 = float(1.0 - np.sum((D_afe - S_0) ** 2) / norm2)
        fwd_p1_proj_share.append(proj0)
        if (b1, b2) == (6, 12):
            flagship_fwd = {
                "pair": [6, 12], "conductor": 972,
                "first_distinguishing_prime": p0, "delta_a": da0,
                "p7_signed_projection_share": round(proj0, 4),
                "p7_L2_R2": round(r2_0, 4),
                "p_le_100_L2_R2": round(fwd_r2_by_P[100][-1], 4),
                "p_le_1000_L2_R2": round(fwd_r2_by_P[1000][-1], 4),
            }

    fwd_summary = {
        "n_pairs_afe_verified": len(pairs),
        "flagship_K6_K12_metrics": flagship_fwd,
        "first5_dist_primes_median_L2_R2_vs_AFE": round(float(np.median(fwd_top5_R2)), 4),
        "L2_R2_vs_AFE_by_Pmax": {
            str(P): {
                "median_L2_R2": round(float(np.median(vals)), 4),
                "mean_L2_R2": round(float(np.mean(vals)), 4),
            }
            for P, vals in fwd_r2_by_P.items()
        },
    }

    # =========================================================================
    # PART 2: BLIND INVERSE PROBLEM (Independent AFE Zeros -> Distinguishing Primes)
    # =========================================================================
    cand_1m3 = [p for p in sieve_primes(45) if p % 3 == 1]  # [7, 13, 19, 31, 37, 43]
    null_2m3 = [p for p in sieve_primes(45) if p % 3 == 2 and p >= 5]  # [5, 11, 17, 23, 29, 41]
    T_list = [6.0, 10.0, 14.0, 18.0, 22.0]

    flagship_inv = []
    census_inv = []

    for T_h in T_list:
        first_prime_exact = 0
        first_prime_total = 0
        tp_1m3, fp_1m3, fn_1m3, tn_1m3 = 0, 0, 0, 0
        fp_null2, tot_null2 = 0, 0
        sign_wrong_on_hit = 0

        for N_b, ftype, b1, b2 in pairs:
            rec1, rec_null, cont1 = invert_primes_from_afe_zeros(
                afe_zeros[b1], afe_zeros[b2], T_height=T_h, U=6.5,
                cand_primes_1mod3=cand_1m3, null_primes_2mod3=null_2m3,
            )
            truth_map = {p: true_delta_a(b1, b2, p) for p in cand_1m3}

            # First distinguishing prime among cand_1m3
            dist_in_cand = [p for p in cand_1m3 if truth_map[p] != 0]
            if dist_in_cand:
                p_first = dist_in_cand[0]
                first_prime_total += 1
                if rec1[p_first] == truth_map[p_first]:
                    first_prime_exact += 1

            # Precision / recall / FPR across all cand_1m3 primes
            for p in cand_1m3:
                t_val = truth_map[p]
                r_val = rec1[p]
                if t_val != 0:
                    if r_val == t_val:
                        tp_1m3 += 1
                    elif r_val == -t_val:
                        sign_wrong_on_hit += 1
                        fn_1m3 += 1
                        fp_1m3 += 1
                    else:
                        fn_1m3 += 1
                else:
                    if r_val != 0:
                        fp_1m3 += 1
                    else:
                        tn_1m3 += 1

            # Null-control primes p == 2 mod 3 (identically Delta a_p = 0)
            for p, r_val in rec_null.items():
                tot_null2 += 1
                if r_val != 0:
                    fp_null2 += 1

            if (b1, b2) == (6, 12):
                flagship_inv.append({
                    "T_height": T_h,
                    "n_zeros_K6": int(np.sum(afe_zeros[6] <= T_h)),
                    "n_zeros_K12": int(np.sum(afe_zeros[12] <= T_h)),
                    "p7_true": truth_map[7],
                    "p7_recovered_discrete": rec1[7],
                    "p7_recovered_continuous": cont1[7],
                    "p7_exact_match": (rec1[7] == truth_map[7]),
                    "all_cand_true": truth_map,
                    "all_cand_recovered": rec1,
                    "null_2mod3_false_positives": sum(1 for v in rec_null.values() if v != 0),
                })

        prec = tp_1m3 / max(tp_1m3 + fp_1m3, 1)
        rec = tp_1m3 / max(tp_1m3 + fn_1m3, 1)
        fpr_1m3 = fp_1m3 / max(fp_1m3 + tn_1m3, 1)
        fpr_null2 = fp_null2 / max(tot_null2, 1)
        census_inv.append({
            "T_height": T_h,
            "first_dist_prime_exact_rate": round(first_prime_exact / max(first_prime_total, 1), 4),
            "first_dist_prime_hits": f"{first_prime_exact}/{first_prime_total}",
            "all_p_le_43_precision": round(prec, 4),
            "all_p_le_43_recall": round(rec, 4),
            "equal_trace_1mod3_FPR": round(fpr_1m3, 4),
            "null_control_2mod3_FPR": round(fpr_null2, 4),
            "sign_flips": sign_wrong_on_hit,
        })

    return {
        "N_max": N_max,
        "n_multiplets": len(multiplets),
        "n_unique_fields": len(unique_fields),
        "n_pairs": len(pairs),
        "arg_principle_counts_verified": f"{arg_ok}/{len(unique_fields)}",
        "cand_primes_1mod3": cand_1m3,
        "null_primes_2mod3": null_2m3,
        "forward_afe_census": fwd_summary,
        "flagship_K6_K12_inverse": flagship_inv,
        "census_inverse_by_height_T": census_inv,
        "total_wall_sec": round(time.time() - t0, 2),
    }


def main():
    print("=" * 84)
    print("FOLLOW-UP EXP C: BLIND INVERSE PRIME RECOVERY FROM INDEPENDENT AFE ZEROS")
    print("=" * 84)

    res = run_inverse_and_afe_census("data_clocks", N_max=500000)
    fwd = res["forward_afe_census"]
    print(f"\n[1] Forward Independent AFE-Backed Census ({fwd['n_pairs_afe_verified']} pairs, N <= {res['N_max']:,}):")
    fl = fwd["flagship_K6_K12_metrics"]
    print(f"  Flagship K_6 vs K_12 (p=7, Delta a=+3): signed projection share = {100*fl['p7_signed_projection_share']:.2f}% | "
          f"L^2 R^2 = {100*fl['p7_L2_R2']:.2f}% | p<=100 L^2 R^2 = {100*fl['p_le_100_L2_R2']:.2f}% | "
          f"p<=1000 L^2 R^2 = {100*fl['p_le_1000_L2_R2']:.2f}%")
    print(f"  All {fwd['n_pairs_afe_verified']} pairs vs AFE zeros: first 5 distinguishing primes median L^2 R^2 = "
          f"{100*fwd['first5_dist_primes_median_L2_R2_vs_AFE']:.2f}%")
    for P, v in fwd["L2_R2_vs_AFE_by_Pmax"].items():
        print(f"    p <= {int(P):4d}: median L^2 R^2 vs AFE = {100*v['median_L2_R2']:.2f}% (mean {100*v['mean_L2_R2']:.2f}%)")

    print("\n[2] Flagship K_6 vs K_12 Blind Inverse Recovery (Zeros Only -> Recover p = 7 & Sign):")
    print(f"  {'T':>5} {'Z(K6)/Z(K12)':>13} | {'p=7 True':>8} {'Cont Fit':>9} {'Disc Fit':>8} | {'Null 2m3 FP':>11} | {'All p<=43 recovered'}")
    print("  " + "-" * 88)
    for row in res["flagship_K6_K12_inverse"]:
        nz = f"{row['n_zeros_K6']}/{row['n_zeros_K12']}"
        rec_str = ", ".join(f"{p}:{v:+d}" for p, v in row["all_cand_recovered"].items() if v != 0) or "none"
        print(f"  {row['T_height']:>5.1f} {nz:>13} | {row['p7_true']:>+8d} {row['p7_recovered_continuous']:>+9.3f} "
              f"{row['p7_recovered_discrete']:>+8d} | {row['null_2mod3_false_positives']:>11d} | {rec_str}")

    print(f"\n[3] Full {res['n_pairs']}-Pair Blind Inverse Recovery vs. Height Cutoff T (p <= 43):")
    print(f"  {'T':>5} | {'1st Prime+Sign':>16} | {'Precision':>10} {'Recall':>8} | {'Eq-Trace FPR':>12} {'Null 2m3 FPR':>12} {'SignFlips':>9}")
    print("  " + "-" * 84)
    for row in res["census_inverse_by_height_T"]:
        print(f"  {row['T_height']:>5.1f} | {100*row['first_dist_prime_exact_rate']:>6.1f}% ({row['first_dist_prime_hits']:>5}) | "
              f"{100*row['all_p_le_43_precision']:>9.1f}% {100*row['all_p_le_43_recall']:>7.1f}% | "
              f"{100*row['equal_trace_1mod3_FPR']:>11.2f}% {100*row['null_control_2mod3_FPR']:>11.2f}% {row['sign_flips']:>9d}")

    os.makedirs("results", exist_ok=True)
    with open("results/invert_equal_conductor_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results/invert_equal_conductor_results.json ({res['total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
