#!/usr/bin/env python3
"""
tools/two_pass_low_zero_search.py
=================================
FOLLOW-UP EXPERIMENT 3 (Shippable Operating Policy):
  Frozen Two-Pass Low-Zero Cascade on a Brand-New Unseen Conductor Range

FROZEN POLICY (derived directly from the crossed X x U study — ZERO retuning!):
  - Pass 1 (25-prime fast filter):  (X_1 = 100,  U_1 = 3.2) -> shortlist top M = 2*K fields
  - Pass 2 (168-prime rescore):     (X_2 = 1000, U_2 = 5.2) -> rescore ONLY the M shortlisted fields
  - Pass 3 (Lavrik AFE solver):     solve ONLY the top K fields from Pass 2!

EVALUATION ON BRAND-NEW UNSEEN CONDUCTOR RANGE:
  Pool 3 = cand[450:650] (200 brand-new pure cubic fields with N in [2.94e6, 8.56e6],
  completely disjoint from Pool 1 [10k, 878k] and Pool 2 [894k, 2.93M]!).

Compares head-to-head for budget K = 20 (10% of pool, shortlist M = 40):
  1. Frozen Two-Pass Cascade (100, 3.2) -> 40 -> (1000, 5.2) -> 20 -> AFE
  2. Single-Pass Fast        (100, 3.2) -> 20 -> AFE
  3. Single-Pass Deep        (1000, 5.2) -> 20 -> AFE
  4. Conductor-Matched Random (20 solves)
  5. Brute-Force Full AFE     (all 200 fields)

Also inspects EVERY field discarded in Pass 1 that Pass 2 would have rescued,
plus measures shortlist margin M/K in {1.5, 2.0, 2.5, 3.0} to guide large-scale search!

HOW TO RUN
----------
    python3 tools/two_pass_low_zero_search.py
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor
from tools.lavrik_afe import compute_cubic_afe_zeros, rvm_count_artin
from tools.crossed_X_U_triage_study import score_prime_side_t0
from tools.solver_budget_study import sieve_primes


def run_frozen_cascade_test(data_dir: str = "data_clocks", offset: int = 450, pool_size: int = 200,
                            K: int = 20, shortlist_mult: float = 2.0):
    t_all = time.time()
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    cand = []
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_b >= 10000:
            cand.append((N_b, ftype, b))
    cand.sort()
    pool = cand[offset:offset + pool_size]

    # 1. Independent Lavrik AFE ground truth on unseen Pool 3 (t_max = 2.0 captures 4-6 zeros at N ~ 5e6!)
    t_afe0 = time.time()
    truth = {}
    arg_ok = 0
    for N_b, ftype, b in pool:
        res = compute_cubic_afe_zeros(b, t_max=2.0, dt=0.02, verify_count=True)
        arg_ok += int(res["arg_principle_check"]["count_matches_arg_principle"])
        zs = res["zeros"]
        g1 = float(zs[0]) if zs else 2.0
        x1 = float(rvm_count_artin(g1, 2, float(N_b), 1))
        truth[b] = {"N_b": N_b, "type": ftype, "gamma_1": g1, "x_1": x1}
    afe_wall_all = time.time() - t_afe0
    sec_per_afe = afe_wall_all / len(pool)

    x1_arr = np.array([truth[b]["x_1"] for _, _, b in pool], dtype=np.float64)
    x1_p10 = float(np.percentile(x1_arr, 10.0))
    outliers_idx = set(np.flatnonzero(x1_arr <= x1_p10).tolist())
    n_out = len(outliers_idx)

    # Conductor-matched random baseline (4 quartiles, 2000 MC draws)
    N_arr = np.array([N_b for N_b, _, _ in pool], dtype=np.float64)
    q_edges = np.quantile(N_arr, [0.0, 0.25, 0.50, 0.75, 1.0])
    strata = {q: [] for q in range(4)}
    stratum_of = {}
    for idx, N_b in enumerate(N_arr):
        q = min(3, int(np.searchsorted(q_edges, N_b, side="right") - 1))
        strata[q].append(idx)
        stratum_of[idx] = q

    def cond_matched_random(chosen_indices, n_mc=2000):
        rng = np.random.default_rng(2026)
        qc = [0, 0, 0, 0]
        for idx in chosen_indices:
            qc[stratum_of[int(idx)]] += 1
        hits = []
        for _ in range(n_mc):
            c = 0
            for q in range(4):
                if qc[q] > 0:
                    picks = rng.choice(strata[q], size=qc[q], replace=False)
                    c += sum(1 for x in picks if int(x) in outliers_idx)
            hits.append(c)
        return float(np.mean(hits))

    primes_1000 = sieve_primes(1000)

    # =========================================================================
    # FROZEN OPERATING POLICY EVALUATION
    #   Pass 1: (X_1 = 100, U_1 = 3.2) on all 200 fields -> shortlist M = 2*K = 40
    #   Pass 2: (X_2 = 1000, U_2 = 5.2) on shortlisted M fields -> send top K = 20 to AFE
    # =========================================================================
    M_short = int(round(K * shortlist_mult))

    # Pass 1 on all 200 fields
    s_p1, t_p1 = score_prime_side_t0(pool, X_cut=100, U=3.2, primes_all=primes_1000)
    ord_p1 = np.argsort(-s_p1)
    rank_p1 = np.empty(len(pool), dtype=np.int32)
    rank_p1[ord_p1] = np.arange(1, len(pool) + 1)

    shortlist_idx = ord_p1[:M_short].tolist()
    shortlist_pool = [pool[i] for i in shortlist_idx]

    # Pass 2 ONLY on shortlisted M fields
    s_p2_short, t_p2_short = score_prime_side_t0(shortlist_pool, X_cut=1000, U=5.2, primes_all=primes_1000)
    ord_p2_in_short = np.argsort(-s_p2_short)
    cascade_topK = [shortlist_idx[i] for i in ord_p2_in_short[:K]]
    t_cascade_screen = t_p1 + t_p2_short

    # Single-Pass Fast: (100, 3.2) -> top K
    fast_topK = ord_p1[:K].tolist()

    # Single-Pass Deep: (1000, 5.2) on ALL 200 fields -> top K
    s_deep_all, t_deep_all = score_prime_side_t0(pool, X_cut=1000, U=5.2, primes_all=primes_1000)
    ord_deep_all = np.argsort(-s_deep_all)
    rank_deep = np.empty(len(pool), dtype=np.int32)
    rank_deep[ord_deep_all] = np.arange(1, len(pool) + 1)
    deep_topK = ord_deep_all[:K].tolist()

    # Diagnostics: WHICH fields were discarded in Pass 1 (rank_p1 > M_short) that Deep Pass 2 would have rescued (rank_deep <= K)?
    discarded_rescued = []
    for idx in deep_topK:
        if idx not in shortlist_idx:
            N_b, ftype, b = pool[idx]
            discarded_rescued.append({
                "b": b,
                "N_b": N_b,
                "type": ftype,
                "pass1_rank": int(rank_p1[idx]),
                "pass2_full_rank": int(rank_deep[idx]),
                "true_gamma_1": round(truth[b]["gamma_1"], 5),
                "true_x_1": round(truth[b]["x_1"], 4),
                "is_true_bottom10_outlier": bool(idx in outliers_idx),
            })

    # Also evaluate shortlist margin sensitivity M in {25, 30, 40, 50, 60, 80}
    margin_sweep = []
    for M_try in (25, 30, 40, 50, 60, 80):
        sl = ord_p1[:M_try].tolist()
        sl_scores = np.array([s_deep_all[i] for i in sl])
        topK_m = [sl[i] for i in np.argsort(-sl_scores)[:K]]
        hits_m = len(set(topK_m) & outliers_idx)
        n_missed_from_deep = len(set(deep_topK) - set(sl))
        margin_sweep.append({
            "shortlist_M": M_try,
            "margin_M_over_K": round(M_try / K, 2),
            "outliers_found": hits_m,
            "recall": round(hits_m / n_out, 4),
            "deep_topK_discarded_in_pass1": n_missed_from_deep,
        })

    def eval_strategy(name, chosen_idx, screen_sec, n_afe_calls):
        hits = len(set(chosen_idx) & outliers_idx)
        tot_sec = screen_sec + n_afe_calls * sec_per_afe
        rnd_exp = cond_matched_random(chosen_idx) if n_afe_calls < len(pool) else float(n_out)
        return {
            "strategy": name,
            "afe_calls": n_afe_calls,
            "afe_calls_saved_pct": round(100.0 * (1.0 - n_afe_calls / len(pool)), 1),
            "screen_sec": round(screen_sec, 4),
            "end_to_end_sec": round(tot_sec, 2),
            "outliers_found": hits,
            "recall": round(hits / n_out, 4),
            "cond_matched_random_expected": round(rnd_exp, 2),
            "enrichment_vs_random": round(hits / max(rnd_exp, 1e-6), 2),
            "disc_per_cpu_min": round(60.0 * hits / max(tot_sec, 1e-6), 1),
        }

    strategies = [
        eval_strategy(f"Frozen 2-Pass Cascade (100,3.2)->{M_short}->(1000,5.2)->{K}", cascade_topK, t_cascade_screen, K),
        eval_strategy(f"Single-Pass Fast (100,3.2)->{K}", fast_topK, t_p1, K),
        eval_strategy(f"Single-Pass Deep (1000,5.2)->{K}", deep_topK, t_deep_all, K),
        eval_strategy(f"Brute-Force Full AFE (all {len(pool)})", list(range(len(pool))), 0.0, len(pool)),
    ]

    # Also project large-scale screening cost (N_pool = 100,000 fields, K = 50, M = 100 vs 200)
    per_field_p1_ms = 1e3 * t_p1 / len(pool)
    per_field_p2_ms = 1e3 * t_deep_all / len(pool)
    scale_100k = {
        "n_candidates": 100000,
        "pass1_per_field_ms": round(per_field_p1_ms, 4),
        "pass2_per_field_ms": round(per_field_p2_ms, 4),
        "single_pass_deep_100k_screen_sec": round(100000 * t_deep_all / len(pool), 2),
        "two_pass_cascade_100k_screen_sec": round(100000 * t_p1 / len(pool) + 200 * t_deep_all / len(pool), 2),
        "screen_speedup_factor_at_100k": round((100000 * t_deep_all) / max(100000 * t_p1 + 200 * t_deep_all, 1e-9), 2),
    }

    return {
        "unseen_pool_offset": offset,
        "pool_size": len(pool),
        "conductor_range": [pool[0][0], pool[-1][0]],
        "arg_principle_counts_verified": f"{arg_ok}/{len(pool)}",
        "afe_sec_per_solve": round(sec_per_afe, 4),
        "budget_K": K,
        "shortlist_M": M_short,
        "n_true_bottom10pct_outliers": n_out,
        "x1_p10_threshold": round(x1_p10, 4),
        "strategies": strategies,
        "pass1_discarded_but_pass2_rescued": discarded_rescued,
        "shortlist_margin_sweep": margin_sweep,
        "projected_100k_scale": scale_100k,
        "total_wall_sec": round(time.time() - t_all, 2),
    }


def main():
    print("=" * 88)
    print("FOLLOW-UP EXP 3: FROZEN TWO-PASS CASCADE ON BRAND-NEW UNSEEN CONDUCTOR RANGE")
    print("=" * 88)

    res = run_frozen_cascade_test("data_clocks", offset=450, pool_size=200, K=20, shortlist_mult=2.0)
    print(f"\nUnseen Pool 3: {res['pool_size']} fields, N in [{res['conductor_range'][0]:,}, {res['conductor_range'][1]:,}]")
    print(f"  Argument-principle interval counts verified: {res['arg_principle_counts_verified']} | "
          f"AFE solve = {1e3*res['afe_sec_per_solve']:.1f} ms/field | {res['n_true_bottom10pct_outliers']} true bottom-10% outliers (x_1 <= {res['x1_p10_threshold']})")

    print(f"\n[1] HEAD-TO-HEAD STRATEGY COMPARISON (Budget K = {res['budget_K']} AFE Solves out of {res['pool_size']} Fields):")
    print(f"  {'Strategy':<52} {'AFE':>4} {'Saved':>6} {'Tot(s)':>7} | {'Found':>6} {'Recall':>7} {'Enrich':>7} {'Disc/min':>8}")
    print("  " + "-" * 104)
    for s in res["strategies"]:
        print(f"  {s['strategy']:<52} {s['afe_calls']:>4d} {s['afe_calls_saved_pct']:>5.1f}% {s['end_to_end_sec']:>7.2f} | "
              f"{s['outliers_found']:>3d}/{res['n_true_bottom10pct_outliers']:<2d} {100*s['recall']:>6.1f}% "
              f"{s['enrichment_vs_random']:>6.2f}x {s['disc_per_cpu_min']:>8.1f}")

    print(f"\n[2] FIELDS DISCARDED IN PASS 1 (rank > {res['shortlist_M']}) THAT PASS 2 WOULD HAVE RESCUED (rank <= {res['budget_K']}):")
    if not res["pass1_discarded_but_pass2_rescued"]:
        print("  NONE! Every single field in Pass 2's top 20 survived Pass 1's top-40 shortlist.")
    else:
        for d in res["pass1_discarded_but_pass2_rescued"]:
            print(f"  b={d['b']:4d} (N={d['N_b']:,}, T{d['type']}): Pass-1 rank={d['pass1_rank']:3d} | "
                  f"Pass-2 rank={d['pass2_full_rank']:2d} | true gamma_1={d['true_gamma_1']:.4f}, x_1={d['true_x_1']:.4f} | "
                  f"true outlier={d['is_true_bottom10_outlier']}")

    print("\n[3] SHORTLIST MARGIN SENSITIVITY (M / K):")
    for m in res["shortlist_margin_sweep"]:
        print(f"  M={m['shortlist_M']:2d} (M/K={m['margin_M_over_K']:.2f}x): found={m['outliers_found']:2d}/{res['n_true_bottom10pct_outliers']} "
              f"({100*m['recall']:5.1f}%), deep top-20 dropped in Pass 1 = {m['deep_topK_discarded_in_pass1']}")

    sc = res["projected_100k_scale"]
    print(f"\n[4] PROJECTED 100,000-FIELD SCREENING COST (Python single-thread):")
    print(f"  Single-Pass Deep (1000, 5.2): {sc['single_pass_deep_100k_screen_sec']:.2f}s | "
          f"Two-Pass Cascade: {sc['two_pass_cascade_100k_screen_sec']:.2f}s ({sc['screen_speedup_factor_at_100k']:.2f}x faster screening)")

    os.makedirs("results", exist_ok=True)
    with open("results/two_pass_low_zero_search_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results/two_pass_low_zero_search_results.json ({res['total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
