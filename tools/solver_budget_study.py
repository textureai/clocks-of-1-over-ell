#!/usr/bin/env python3
"""
tools/solver_budget_study.py
============================
EXPERIMENT 4 (Direction 4): Solver-Budget Triage Study
                            ("I can afford K high-precision solves — which K fields?")

WHAT IT DOES
------------
Directly answers the operational solver-budget question:
  Suppose you have a pool of M = 250 candidate pure cubic fields Q(b^{1/3})
  (conductors N_b in [10^4, 9*10^5]) and a budget of only K = 50 (or K = 25)
  high-precision Lavrik AFE solves. How should you spend that budget to maximize
  independently confirmed low-zero outliers (lowest unfolded zero x_1 in the
  bottom 10% or strictly x_1 < 0.35)?

Protocol:
  1. Compute independent ground-truth lowest zeros gamma_1 and unfolded x_1 = N_b(gamma_1)
     for ALL 250 fields using `tools/lavrik_afe.py`, recording actual AFE wall time per solve.
  2. Sweep prime cutoffs X_triage in {30, 100, 300, 1000, 3000, 10000, 50000, 200000, 1000000}.
     At each cutoff X_triage (with Gaussian taper U matched to log(X_triage)), compute
     the central Weil density W_b(0) / (pi * rho_b(0)) FROM SCRATCH (direct prime-power
     evaluation at t = 0, no FFT required!) so `triage_wall_sec` captures the real CPU
     scaling with pi(X_triage).
  3. Rank all 250 fields by W_b(0) / (pi * rho_b(0)), spend the K-solve budget on the
     top K fields, and compare confirmed discoveries against a conductor-matched random
     sample of K fields (1,000 stratified Monte Carlo draws matched by conductor quartile).
  4. Report confirmed discoveries, recall, enrichment over conductor-matched random,
     and confirmed discoveries per CPU-minute across the full cutoff curve — revealing
     exactly where additional sieving stops paying for itself.

HOW TO RUN
----------
    python3 tools/solver_budget_study.py
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor, weil_baseline_convolved
from tools.lavrik_afe import compute_cubic_afe_zeros, rvm_count_artin


def sieve_primes(limit: int):
    """Simple fast prime sieve up to limit."""
    if limit < 2:
        return []
    is_p = np.ones(limit + 1, dtype=bool)
    is_p[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if is_p[p]:
            is_p[p * p::p] = False
    return [int(p) for p in np.flatnonzero(is_p)]


def score_fields_from_scratch_t0(pool, X_cut: int, U: float, primes_all: list):
    """
    Compute W_b(0) / (pi * rho_b(0)) FROM SCRATCH for all fields in `pool`
    using only prime powers p^m <= X_cut (including ramified p=3 for Type I
    and all higher prime powers m >= 5). No FFT required at t = 0!
    """
    t0 = time.time()
    ps = [p for p in primes_all if p <= X_cut]
    # Precompute prime-power weights at t = 0:
    # For p == 1 mod 3: separate w_cube (b is cube mod p) and w_non (not cube mod p)
    # For p == 2 mod 3: w_inert (sum over even m with p^m <= X_cut)
    p1_data = []  # (p, exp_e, w_cube, w_non)
    p2_data = []  # (p, w_inert)
    for p in ps:
        if p == 3:
            continue
        lp = math.log(float(p))
        if p % 3 == 1:
            wc = 0.0
            wn = 0.0
            pk = p
            m = 1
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
            pk = p * p
            m = 2
            while pk <= X_cut:
                g = math.exp(-((m * lp / U) ** 2))
                wi += 2.0 * lp / math.sqrt(float(pk)) * g
                pk *= (p * p)
                m += 2
            if wi != 0.0:
                p2_data.append((p, wi))

    # Type I ramified p = 3 contribution at t = 0
    w_p3_t1 = 0.0
    pk = 3
    m = 1
    l3 = math.log(3.0)
    while pk <= X_cut:
        w_p3_t1 += (l3 / math.sqrt(float(pk))) * math.exp(-((m * l3 / U) ** 2))
        pk *= 3
        m += 1

    psi0_cv = float(weil_baseline_convolved(np.array([0.0]), 1.0, 1, U)[0]) + math.log(2.0 * math.pi)
    # Total inert weight if no p == 2 mod 3 divides b
    tot_p2 = sum(wi for _, wi in p2_data)

    scores = []
    for N_b, ftype, b in pool:
        s_prime = tot_p2
        for p, wi in p2_data:
            if b % p == 0:
                s_prime -= wi
        for p, e3, wc, wn in p1_data:
            bm = b % p
            if bm == 0:
                continue
            if pow(bm, e3, p) == 1:
                s_prime += wc
            else:
                s_prime += wn
        if ftype == 1:
            s_prime += w_p3_t1

        base0 = 0.5 * math.log(N_b) - math.log(2.0 * math.pi) + psi0_cv
        W0 = base0 - s_prime
        scores.append((W0 / base0, b))

    wall = time.time() - t0
    scores.sort(key=lambda x: -x[0])
    return [b for _, b in scores], wall


def run_solver_budget_study(data_dir: str = "data_clocks", pool_size: int = 250):
    t_total = time.time()
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]

    # Select pool of 250 fields with N_b >= 10,000 (spanning N in [10,092, ~8.8e5])
    cand = []
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_b >= 10000:
            cand.append((N_b, ftype, b))
    cand.sort()
    pool = cand[:pool_size]

    # 1. Independent Lavrik AFE ground truth for all 250 fields
    t_afe0 = time.time()
    truth = {}
    for N_b, ftype, b in pool:
        res = compute_cubic_afe_zeros(b, t_max=3.2, dt=0.025)
        g1 = res["zeros"][0] if res["zeros"] else 3.2
        x1 = float(rvm_count_artin(g1, 2, float(N_b), 1))
        truth[b] = {"N_b": N_b, "type": ftype, "gamma_1": g1, "x_1": x1}
    afe_wall = time.time() - t_afe0
    sec_per_afe_solve = afe_wall / len(pool)

    all_x1 = np.array([truth[b]["x_1"] for _, _, b in pool])
    x1_p10_thresh = float(np.percentile(all_x1, 10.0))
    outliers_p10 = {b for _, _, b in pool if truth[b]["x_1"] <= x1_p10_thresh}
    outliers_035 = {b for _, _, b in pool if truth[b]["x_1"] < 0.35}

    print(f"Computed independent Lavrik AFE ground truth for {len(pool)} fields "
          f"(N in [{pool[0][0]:,}, {pool[-1][0]:,}]) in {afe_wall:.2f}s ({1e3*sec_per_afe_solve:.1f} ms/solve).")
    print(f"  Outlier targets: bottom-10% (x_1 <= {x1_p10_thresh:.4f}): {len(outliers_p10)} fields | "
          f"strict (x_1 < 0.35): {len(outliers_035)} fields.")

    # Conductor quartile stratification for conductor-matched random baseline
    N_pool = np.array([N_b for N_b, _, _ in pool], dtype=np.float64)
    q_edges = np.quantile(N_pool, [0.0, 0.25, 0.50, 0.75, 1.0])
    stratum_of_b = {}
    stratum_members = {q: [] for q in range(4)}
    for N_b, _, b in pool:
        q = min(3, int(np.searchsorted(q_edges, N_b, side="right") - 1))
        stratum_of_b[b] = q
        stratum_members[q].append(b)

    def conductor_matched_random_expected(top_k_bases, target_set, n_mc=1000):
        rng = np.random.default_rng(777)
        q_counts = [0, 0, 0, 0]
        for b in top_k_bases:
            q_counts[stratum_of_b[b]] += 1
        hits = []
        for _ in range(n_mc):
            c = 0
            for q in range(4):
                if q_counts[q] > 0:
                    chosen = rng.choice(stratum_members[q], size=q_counts[q], replace=False)
                    c += sum(1 for x in chosen if int(x) in target_set)
            hits.append(c)
        return float(np.mean(hits)), float(np.std(hits))

    # 2. Sweep very-shallow to deep prime cutoffs FROM SCRATCH!
    # Rule: U = max(1.8, 0.55 * log(X))
    cutoffs = [
        (30,      1.9),
        (100,     2.5),
        (300,     3.1),
        (1000,    3.8),
        (3000,    4.4),
        (10000,   5.0),
        (50000,   5.8),
        (200000,  6.5),
        (1000000, 7.3),
    ]
    primes_all = sieve_primes(cutoffs[-1][0])

    sweep_results = []
    for X_cut, U in cutoffs:
        ranked_bases, triage_sec = score_fields_from_scratch_t0(pool, X_cut, U, primes_all)

        budget_metrics = {}
        for K in (25, 50):
            topK = ranked_bases[:K]
            hits_p10 = sum(1 for b in topK if b in outliers_p10)
            hits_035 = sum(1 for b in topK if b in outliers_035)
            rnd_p10, _ = conductor_matched_random_expected(topK, outliers_p10)
            rnd_035, _ = conductor_matched_random_expected(topK, outliers_035)
            tot_cpu = triage_sec + K * sec_per_afe_solve
            budget_metrics[f"K={K}"] = {
                "hits_bottom10pct": hits_p10,
                "recall_bottom10pct": round(hits_p10 / max(len(outliers_p10), 1), 4),
                "cond_matched_random_bottom10pct": round(rnd_p10, 2),
                "enrichment_bottom10pct": round(hits_p10 / max(rnd_p10, 1e-6), 2),
                "hits_x1_lt_0p35": hits_035,
                "recall_x1_lt_0p35": round(hits_035 / max(len(outliers_035), 1), 4),
                "cond_matched_random_x1_lt_0p35": round(rnd_035, 2),
                "enrichment_x1_lt_0p35": round(hits_035 / max(rnd_035, 1e-6), 2),
                "total_cpu_sec": round(tot_cpu, 3),
                "discoveries_per_cpu_min": round(60.0 * hits_p10 / max(tot_cpu, 1e-6), 1),
            }

        sweep_results.append({
            "X_triage": X_cut,
            "n_primes": sum(1 for p in primes_all if p <= X_cut),
            "U": U,
            "triage_wall_sec": round(triage_sec, 4),
            "budgets": budget_metrics,
        })

    return {
        "pool_size": len(pool),
        "conductor_range": [pool[0][0], pool[-1][0]],
        "afe_sec_per_solve": round(sec_per_afe_solve, 4),
        "n_true_bottom10pct_outliers": len(outliers_p10),
        "x1_bottom10pct_threshold": round(x1_p10_thresh, 4),
        "n_true_x1_lt_0p35_outliers": len(outliers_035),
        "cutoff_sweep": sweep_results,
        "total_wall_sec": round(time.time() - t_total, 2),
    }


def main():
    print("=" * 82)
    print("EXPERIMENT 4 (DIRECTION 4): SOLVER-BUDGET TRIAGE STUDY (FROM-SCRATCH PRIME COST)")
    print("=" * 82)

    res = run_solver_budget_study("data_clocks", pool_size=250)
    print(f"\n[Budget K = 50 Solves out of {res['pool_size']} Fields "
          f"({res['n_true_bottom10pct_outliers']} bottom-10% outliers, x_1 <= {res['x1_bottom10pct_threshold']})]:")
    print(f"  {'X_triage':>9} {'pi(X)':>6} {'U':>4} {'Triage(s)':>9} | {'Found':>7} {'Recall':>7} "
          f"{'CondRnd':>8} {'Enrich':>7} | {'Disc/CPU-min':>12}")
    print("  " + "-" * 84)
    for row in res["cutoff_sweep"]:
        m = row["budgets"]["K=50"]
        print(f"  {row['X_triage']:>9,d} {row['n_primes']:>6d} {row['U']:>4.1f} {row['triage_wall_sec']:>9.4f} | "
              f"{m['hits_bottom10pct']:>4d}/{res['n_true_bottom10pct_outliers']:<2d} {100*m['recall_bottom10pct']:>6.1f}% "
              f"{m['cond_matched_random_bottom10pct']:>8.2f} {m['enrichment_bottom10pct']:>6.2f}x | "
              f"{m['discoveries_per_cpu_min']:>12.1f}")

    print(f"\n[Budget K = 25 Solves out of {res['pool_size']} Fields]:")
    print(f"  {'X_triage':>9} {'pi(X)':>6} {'U':>4} {'Triage(s)':>9} | {'Found':>7} {'Recall':>7} "
          f"{'CondRnd':>8} {'Enrich':>7} | {'Disc/CPU-min':>12}")
    print("  " + "-" * 84)
    for row in res["cutoff_sweep"]:
        m = row["budgets"]["K=25"]
        print(f"  {row['X_triage']:>9,d} {row['n_primes']:>6d} {row['U']:>4.1f} {row['triage_wall_sec']:>9.4f} | "
              f"{m['hits_bottom10pct']:>4d}/{res['n_true_bottom10pct_outliers']:<2d} {100*m['recall_bottom10pct']:>6.1f}% "
              f"{m['cond_matched_random_bottom10pct']:>8.2f} {m['enrichment_bottom10pct']:>6.2f}x | "
              f"{m['discoveries_per_cpu_min']:>12.1f}")

    os.makedirs("results", exist_ok=True)
    with open("results/solver_budget_study_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results/solver_budget_study_results.json ({res['total_wall_sec']:.2f}s)")


if __name__ == "__main__":
    main()
