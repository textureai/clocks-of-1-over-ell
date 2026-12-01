#!/usr/bin/env python3
"""
tools/crossed_X_U_triage_study.py
=================================
FOLLOW-UP EXPERIMENT B (Priority #2):
  Separating Prime Budget (X) from Spectral Smoothing Width (U)
  on a Fresh Disjoint Field Pool

WHAT IT DOES
------------
In `solver_budget_study.py`, prime cutoff X and Gaussian width U moved together.
This script runs a full CROSSED X x U grid on a FRESH, COMPLETELY DISJOINT pool
of 200 higher-conductor pure cubic fields (cand[250:450], N in [8.94e5, 2.93e6],
zero overlap with the first 250 fields of `solver_budget_study.py`), and for each
U also computes the exact AFE-side oracle central score W_b^{AFE}(0; U) / (pi*rho_b(0))
directly from independent Lavrik AFE zeros.

This cleanly separates two independent ranking losses:
  1. FINITE-PRIME LOSS:
     Prime-side ranking at (X, U) vs. AFE-side oracle ranking at the SAME U.
  2. SMOOTHING-WIDTH (OBSERVABLE) LOSS:
     AFE-side oracle ranking at U vs. true first-zero unfolded coordinate x_1.

Also produces a practical operating-point table mapping a user's solver budget
K in {10, 20, 40, 50} to the optimal (X*, U*) pair!

HOW TO RUN
----------
    python3 tools/crossed_X_U_triage_study.py
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor, weil_baseline_convolved
from tools.lavrik_afe import compute_cubic_afe_zeros, rvm_count_artin
from tools.solver_budget_study import sieve_primes


def score_prime_side_t0(pool, X_cut: int, U: float, primes_all: list):
    """From-scratch prime-side central density W_b(0; U, X) / (pi*rho_b(0)) at t = 0."""
    t0 = time.time()
    ps = [p for p in primes_all if p <= X_cut]
    p1_data = []
    p2_data = []
    for p in ps:
        if p == 3:
            continue
        lp = math.log(float(p))
        if p % 3 == 1:
            wc, wn = 0.0, 0.0
            pk, m = p, 1
            while pk <= X_cut:
                g = math.exp(-((m * lp / U) ** 2))
                wt = lp / math.sqrt(float(pk)) * g
                wc += 2.0 * wt
                wn += (2.0 if (m % 3 == 0) else -1.0) * wt
                pk *= p
                m += 1
            p1_data.append((p, (p - 1) // 3, wc, wn))
        else:
            wi = 0.0
            pk, m = p * p, 2
            while pk <= X_cut:
                wi += 2.0 * lp / math.sqrt(float(pk)) * math.exp(-((m * lp / U) ** 2))
                pk *= (p * p)
                m += 2
            if wi != 0.0:
                p2_data.append((p, wi))

    w_p3_t1 = 0.0
    pk, m, l3 = 3, 1, math.log(3.0)
    while pk <= X_cut:
        w_p3_t1 += (l3 / math.sqrt(float(pk))) * math.exp(-((m * l3 / U) ** 2))
        pk *= 3
        m += 1

    psi0_cv = float(weil_baseline_convolved(np.array([0.0]), 1.0, 1, U)[0]) + math.log(2.0 * math.pi)
    tot_p2 = sum(wi for _, wi in p2_data)

    vals = np.empty(len(pool), dtype=np.float64)
    for idx, (N_b, ftype, b) in enumerate(pool):
        s_prime = tot_p2
        for p, wi in p2_data:
            if b % p == 0:
                s_prime -= wi
        for p, e3, wc, wn in p1_data:
            bm = b % p
            if bm == 0:
                continue
            s_prime += wc if pow(bm, e3, p) == 1 else wn
        if ftype == 1:
            s_prime += w_p3_t1
        base0 = 0.5 * math.log(N_b) - math.log(2.0 * math.pi) + psi0_cv
        vals[idx] = (base0 - s_prime) / base0
    return vals, time.time() - t0


def score_afe_oracle_t0(pool, truth: dict, U: float) -> np.ndarray:
    """Exact AFE-side central density W_b^{AFE}(0; U) / (pi*rho_b(0)) from AFE zeros."""
    H1 = 0.5 * math.sqrt(math.pi) * U
    psi0_cv = float(weil_baseline_convolved(np.array([0.0]), 1.0, 1, U)[0]) + math.log(2.0 * math.pi)
    vals = np.empty(len(pool), dtype=np.float64)
    for idx, (N_b, _, b) in enumerate(pool):
        zs = truth[b]["zeros_arr"]
        W0 = float(np.sum(2.0 * H1 * np.exp(-((zs * U) ** 2) / 4.0)))
        base0 = 0.5 * math.log(N_b) - math.log(2.0 * math.pi) + psi0_cv
        vals[idx] = W0 / base0
    return vals


def run_crossed_study(data_dir: str = "data_clocks", offset: int = 250, pool_size: int = 200):
    t_all = time.time()
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    cand = []
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_b >= 10000:
            cand.append((N_b, ftype, b))
    cand.sort()
    # Completely disjoint fresh pool!
    pool = cand[offset:offset + pool_size]

    # 1. Independent Lavrik AFE ground truth on fresh pool (t_max = 3.0 captures >= 5 zeros/field)
    t_afe0 = time.time()
    truth = {}
    arg_ok = 0
    for N_b, ftype, b in pool:
        res = compute_cubic_afe_zeros(b, t_max=3.0, dt=0.025, verify_count=True)
        arg_ok += int(res["arg_principle_check"]["count_matches_arg_principle"])
        zs = np.asarray(res["zeros"], dtype=np.float64)
        g1 = float(zs[0]) if len(zs) > 0 else 3.0
        x1 = float(rvm_count_artin(g1, 2, float(N_b), 1))
        truth[b] = {"N_b": N_b, "type": ftype, "gamma_1": g1, "x_1": x1, "zeros_arr": zs}
    afe_wall = time.time() - t_afe0
    sec_per_solve = afe_wall / len(pool)

    x1_arr = np.array([truth[b]["x_1"] for _, _, b in pool], dtype=np.float64)
    x1_p10 = float(np.percentile(x1_arr, 10.0))
    outliers_idx = set(np.flatnonzero(x1_arr <= x1_p10).tolist())
    n_out = len(outliers_idx)

    # Crossed X x U grid
    X_list = [30, 100, 300, 1000, 10000, 100000]
    U_list = [1.8, 2.5, 3.2, 4.0, 5.2, 6.8]
    K_list = [10, 20, 40, 50]
    primes_all = sieve_primes(max(X_list))

    # Part A: Smoothing-width (observable) loss — AFE oracle at U vs true -x_1!
    afe_scores = {}
    afe_vs_x1 = {}
    for U in U_list:
        s_afe = score_afe_oracle_t0(pool, truth, U)
        afe_scores[U] = s_afe
        order = np.argsort(-s_afe)
        rho_x1 = float(spearmanr(s_afe, -x1_arr).statistic)
        rec_by_K = {
            f"K={K}": round(len(set(order[:K].tolist()) & outliers_idx) / n_out, 4)
            for K in K_list
        }
        afe_vs_x1[str(U)] = {
            "U": U,
            "spearman_vs_neg_x1": round(rho_x1, 4),
            "recall_by_K": rec_by_K,
        }

    # Part B: Full crossed X x U table (prime-side vs AFE-side at same U, AND vs true x_1!)
    grid_rows = []
    for X in X_list:
        for U in U_list:
            s_pr, t_wall = score_prime_side_t0(pool, X, U, primes_all)
            s_afe = afe_scores[U]
            ord_pr = np.argsort(-s_pr)
            ord_afe = np.argsort(-s_afe)

            rho_vs_afe = float(spearmanr(s_pr, s_afe).statistic)
            rho_vs_x1 = float(spearmanr(s_pr, -x1_arr).statistic)
            k_stats = {}
            for K in K_list:
                top_pr = set(ord_pr[:K].tolist())
                top_afe = set(ord_afe[:K].tolist())
                hits_pr = len(top_pr & outliers_idx)
                hits_afe = len(top_afe & outliers_idx)
                tot_cpu = t_wall + K * sec_per_solve
                k_stats[f"K={K}"] = {
                    "hits": hits_pr,
                    "recall": round(hits_pr / n_out, 4),
                    "afe_oracle_recall_same_U": round(hits_afe / n_out, 4),
                    "finite_prime_recall_loss": round((hits_afe - hits_pr) / n_out, 4),
                    "topK_overlap_with_AFE_oracle": round(len(top_pr & top_afe) / K, 4),
                    "disc_per_cpu_min": round(60.0 * hits_pr / max(tot_cpu, 1e-6), 1),
                }
            grid_rows.append({
                "X": X,
                "U": U,
                "triage_sec": round(t_wall, 4),
                "spearman_prime_vs_AFE_same_U": round(rho_vs_afe, 4),
                "spearman_prime_vs_neg_x1": round(rho_vs_x1, 4),
                "by_K": k_stats,
            })

    # Part C: Optimal operating point (X*, U*) as a function of solver budget K
    best_by_K = {}
    for K in K_list:
        kk = f"K={K}"
        # Maximize (recall, disc_per_cpu_min)
        best_row = max(grid_rows, key=lambda r: (r["by_K"][kk]["recall"], r["by_K"][kk]["disc_per_cpu_min"]))
        best_eff = max(grid_rows, key=lambda r: r["by_K"][kk]["disc_per_cpu_min"])
        best_by_K[kk] = {
            "max_recall_point": {
                "X": best_row["X"], "U": best_row["U"],
                "recall": best_row["by_K"][kk]["recall"],
                "hits": best_row["by_K"][kk]["hits"],
                "disc_per_cpu_min": best_row["by_K"][kk]["disc_per_cpu_min"],
            },
            "max_throughput_point": {
                "X": best_eff["X"], "U": best_eff["U"],
                "recall": best_eff["by_K"][kk]["recall"],
                "hits": best_eff["by_K"][kk]["hits"],
                "disc_per_cpu_min": best_eff["by_K"][kk]["disc_per_cpu_min"],
            },
        }

    return {
        "fresh_pool_offset": offset,
        "pool_size": len(pool),
        "conductor_range": [pool[0][0], pool[-1][0]],
        "arg_principle_counts_verified": f"{arg_ok}/{len(pool)}",
        "afe_sec_per_solve": round(sec_per_solve, 4),
        "n_true_bottom10pct_outliers": n_out,
        "x1_p10_threshold": round(x1_p10, 4),
        "X_list": X_list,
        "U_list": U_list,
        "afe_oracle_vs_x1_by_U": afe_vs_x1,
        "crossed_grid": grid_rows,
        "optimal_operating_points_by_budget": best_by_K,
        "total_wall_sec": round(time.time() - t_all, 2),
    }


def main():
    print("=" * 84)
    print("FOLLOW-UP EXP B: CROSSED X x U DECOMPOSITION ON FRESH DISJOINT FIELD POOL")
    print("=" * 84)

    res = run_crossed_study("data_clocks", offset=250, pool_size=200)
    print(f"\nFresh disjoint pool: {res['pool_size']} fields, N in [{res['conductor_range'][0]:,}, {res['conductor_range'][1]:,}]")
    print(f"  Argument-principle interval counts verified: {res['arg_principle_counts_verified']} | "
          f"AFE solve = {1e3*res['afe_sec_per_solve']:.1f} ms/field | {res['n_true_bottom10pct_outliers']} bottom-10% outliers (x_1 <= {res['x1_p10_threshold']})")

    print("\n[1] SMOOTHING-WIDTH (OBSERVABLE) LOSS: Exact AFE-Side Central Score at U vs. True First Zero x_1:")
    print(f"  {'U':>5} {'Spearman(-x1)':>14} | {'K=10 Rec':>9} {'K=20 Rec':>9} {'K=40 Rec':>9} {'K=50 Rec':>9}")
    print("  " + "-" * 62)
    for U in res["U_list"]:
        row = res["afe_oracle_vs_x1_by_U"][str(U)]
        rk = row["recall_by_K"]
        print(f"  {U:>5.1f} {row['spearman_vs_neg_x1']:>14.4f} | "
              f"{100*rk['K=10']:>8.1f}% {100*rk['K=20']:>8.1f}% {100*rk['K=40']:>8.1f}% {100*rk['K=50']:>8.1f}%")

    by_xu = {(r["X"], r["U"]): r for r in res["crossed_grid"]}
    print("\n[2] FINITE-PRIME LOSS: Spearman(Prime(X,U), AFE(U)) Matrix [rows = X, cols = U]:")
    hdr = "  " + f"{'X \\ U':>9} |" + "".join(f" {U:>7.1f}" for U in res["U_list"])
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for X in res["X_list"]:
        vals = "".join(f" {by_xu[(X, U)]['spearman_prime_vs_AFE_same_U']:>7.4f}" for U in res["U_list"])
        print(f"  {X:>9,d} |{vals}")

    print("\n[3] TOTAL OUTLIER RECALL AT BUDGET K = 20 (Bottom-10%, 20/200 fields) [rows = X, cols = U]:")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for X in res["X_list"]:
        vals = "".join(f" {100*by_xu[(X, U)]['by_K']['K=20']['recall']:>6.0f}%" for U in res["U_list"])
        print(f"  {X:>9,d} |{vals}")
    afe_row = "".join(f" {100*res['afe_oracle_vs_x1_by_U'][str(U)]['recall_by_K']['K=20']:>6.0f}%" for U in res["U_list"])
    print(f"  {'AFE(inf)':>9} |{afe_row}")

    print("\n[4] OPTIMAL OPERATING POINT (X*, U*) BY SOLVER BUDGET K:")
    for kk, v in res["optimal_operating_points_by_budget"].items():
        mr = v["max_recall_point"]
        mt = v["max_throughput_point"]
        print(f"  {kk:<5}: best recall at (X={mr['X']:>6,d}, U={mr['U']:.1f}) -> {100*mr['recall']:5.1f}% ({mr['hits']}/{res['n_true_bottom10pct_outliers']}), {mr['disc_per_cpu_min']:.1f} disc/CPU-min | "
              f"max throughput at (X={mt['X']:>6,d}, U={mt['U']:.1f}) -> {100*mt['recall']:5.1f}%, {mt['disc_per_cpu_min']:.1f} disc/CPU-min")

    os.makedirs("results", exist_ok=True)
    with open("results/crossed_X_U_triage_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results/crossed_X_U_triage_results.json ({res['total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
