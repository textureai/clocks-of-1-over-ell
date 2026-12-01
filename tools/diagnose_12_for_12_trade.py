#!/usr/bin/env python3
"""
tools/diagnose_12_for_12_trade.py
=================================
Diagnoses the exact 12-for-12 trade in Thread D (tools/elliptic_lattice_inversion.py)
at T = 25 between two competing oracle reconstructions that both hit 185/200 (92.5%):

  - Reconstruction A (reveal_only_a37):     p<=23 = 180/180 (100%), p=29 =  5/20
  - Reconstruction B (reveal_a31_and_a37):  p<=23 = 168/180 (-12),  p=29 = 17/20 (+12)
  - Blind Baseline   (no oracle):           p<=23 = 166/180,        p=29 =  0/20

Uses exact objective losses L(a_true) vs L(a_hat) to classify every single error cleanly
into:
  - MODEL_MISSPEC: L(a_hat) < L(a_true)  (wrong integer vector beats ground truth!)
  - SEARCH_TRAP:   L(a_hat) > L(a_true)  (ground truth scores strictly better; local min!)

Then runs a controlled 2x2 (Model Fix x Search Fix) ablation on A, B, and the 100% BLIND
decoder across T in {12, 16, 20, 25} and higher target primes p <= 31, 37:
  - Model Fix (zero free parameters): Hann window w_hat(u) has exact first analytic zero
    at du_0 = 2*pi/T, so truncating u_grid at
        u_max(P_fit, T) = log(p_next(P_fit)) - 2*pi/T
    places the first unmodeled prime p_next(P_fit) at its exact first null.
  - Search Fix: add non-local harmonic-coupled pairs (p, q) where |log(p^m) - log(q)|
    <= 1.4*(2*pi/T) (specifically capturing 5^2 = 25 sandwiched between p=23 and p=29),
    plus 3-prime sliding/harmonic local block search.
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.elliptic_lattice_inversion as D
from tools.elliptic_utils import CURATED_ELLIPTIC_CURVES, elliptic_ap


CURVE_INDICES = [
    0, 1, 2, 3, 4, 5, 6, 7,        # 8 rank-0 curves (11a1..24a1)
    16, 17, 18, 19, 20, 21, 22,    # 7 rank-1 curves (37a1..65a1)
    34, 35, 36, 37, 38,            # 5 rank-2 curves (389a1..643a1)
]


def _next_prime(n: int) -> int:
    for p in D._sieve_primes(n + 60):
        if int(p) > n:
            return int(p)
    raise RuntimeError(f"No prime found above {n}")


def load_curves_with_full_ap(p_max_true: int = 97):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_path = os.path.join(root, "results", "elliptic20_zeros_T25_cache.json")
    with open(cache_path) as f:
        curves = json.load(f)
    primes_true = [int(p) for p in D._sieve_primes(p_max_true)]
    for cd, idx in zip(curves, CURVE_INDICES):
        lbl, ainvs, N_E, w_E, r = CURATED_ELLIPTIC_CURVES[idx]
        assert cd["label"] == lbl and cd["N_E"] == N_E
        cd["true_ap"] = {p: elliptic_ap(ainvs, p) for p in primes_true}
    return curves


def eval_true_loss(win: D.DualWindowT, u_grid: np.ndarray, N_E: int, rank: int,
                   zeros: list, true_ap: dict, p_max: int):
    Y = win.eval_Y_from_zeros(u_grid, N_E, rank, zeros)
    model = np.zeros_like(u_grid)
    for p_np in D._sieve_primes(p_max):
        p = int(p_np)
        model += D._prime_harmonic_contribution(win, u_grid, p, N_E, true_ap[p], p_max, True)
    res = Y - model
    return float(np.sum(res ** 2)), res, Y


def build_search_neighborhoods(primes_fit: list, T: float,
                               use_harmonic_pairs: bool, use_triples: bool):
    p_fit_max = primes_fit[-1]
    pairs = []
    for k in range(len(primes_fit) - 1):
        p1, p2 = primes_fit[k], primes_fit[k + 1]
        if math.log(p2 / p1) <= 0.75:
            pairs.append((p1, p2))
    if use_harmonic_pairs:
        pair_set = set(pairs)
        du_cut = 1.4 * (2.0 * math.pi / T)
        for p1 in primes_fit:
            if p1 * p1 > p_fit_max:
                continue
            pm = p1 * p1
            while pm <= p_fit_max:
                log_pm = math.log(pm)
                for p2 in primes_fit:
                    if p2 != p1 and abs(log_pm - math.log(p2)) <= du_cut:
                        pair = (min(p1, p2), max(p1, p2))
                        if pair not in pair_set:
                            pair_set.add(pair)
                            pairs.append(pair)
                pm *= p1

    triples = []
    if use_triples:
        triple_set = set()
        for k in range(len(primes_fit) - 2):
            t = (primes_fit[k], primes_fit[k + 1], primes_fit[k + 2])
            if math.log(t[2] / t[0]) <= max(0.45, 1.5 * (2.0 * math.pi / T)):
                triples.append(t)
                triple_set.add(t)
        for p1 in primes_fit:
            if p1 * p1 > p_fit_max:
                continue
            pm = p1 * p1
            while pm <= p_fit_max:
                log_pm = math.log(pm)
                near_qs = [p2 for p2 in primes_fit if p2 != p1 and abs(log_pm - math.log(p2)) <= 0.25]
                for i in range(len(near_qs) - 1):
                    t = tuple(sorted((p1, near_qs[i], near_qs[i + 1])))
                    if t not in triple_set:
                        triple_set.add(t)
                        triples.append(t)
                pm *= p1
    return pairs, triples


def solve_batch(curves: list, T: float, p_target_max: int, p_fit_max: int, u_max: float,
                oracle_ps=(), use_harmonic_pairs: bool = False, use_triples: bool = False,
                triple_radius: int = 4, max_sweeps: int = 12):
    t0 = time.perf_counter()
    win = D.DualWindowT(T)
    primes_target = [int(p) for p in D._sieve_primes(p_target_max)]
    primes_fit = [int(p) for p in D._sieve_primes(p_fit_max)]
    u_grid = np.linspace(0.35, u_max, 420)
    K_mat = np.column_stack([win.kernel_atom(u_grid, p, 1) for p in primes_fit])
    gram = K_mat.T @ K_mat
    reg = 1e-4 * float(np.mean(np.diag(gram)))
    pairs, triples = build_search_neighborhoods(primes_fit, T, use_harmonic_pairs, use_triples)

    per_curve = []
    exact_tot = 0
    exact_le23 = 0
    exact_curves = 0
    st_curves = 0
    mm_curves = 0
    per_p = {p: 0 for p in primes_target}

    for cd in curves:
        N_E, rank, zeros = cd["N_E"], cd["rank"], cd["zeros"]
        Y = win.eval_Y_from_zeros(u_grid, N_E, rank, zeros)
        lookup = D._build_atom_lookup(win, u_grid, np.array(primes_fit), N_E, p_fit_max, True)
        for op in oracle_ps:
            if op in lookup:
                vt = cd["true_ap"][op]
                vec_t = D._prime_harmonic_contribution(win, u_grid, op, N_E, vt, p_fit_max, True)
                lookup[op] = (np.array([vt], dtype=np.int64), np.array([vec_t], dtype=np.float64))

        bg = np.zeros_like(u_grid)
        for p in primes_fit:
            if N_E % p != 0 and p * p <= p_fit_max:
                bg += (-float(p)) * win.kernel_atom(u_grid, p, 2)
        a_init = np.linalg.solve(gram + reg * np.eye(len(primes_fit)), K_mat.T @ (Y - bg))
        cur_idx = {p: int(np.argmin(np.abs(lookup[p][0] - a_init[i]))) for i, p in enumerate(primes_fit)}
        model = sum(lookup[p][1][cur_idx[p]] for p in primes_fit)
        res = Y - model

        for _ in range(max_sweeps):
            changed = False
            for p in primes_fit:
                vals, vecs = lookup[p]
                if len(vals) <= 1:
                    continue
                rw = res + vecs[cur_idx[p]]
                bj = int(np.argmin(np.sum((rw[None, :] - vecs) ** 2, axis=1)))
                if bj != cur_idx[p]:
                    res = rw - vecs[bj]
                    cur_idx[p] = bj
                    changed = True
            for p1, p2 in pairs:
                v1, m1 = lookup[p1]
                v2, m2 = lookup[p2]
                if len(v1) * len(v2) <= 1:
                    continue
                rw = res + m1[cur_idx[p1]] + m2[cur_idx[p2]]
                r1 = m1 @ rw
                r2 = m2 @ rw
                n1 = np.sum(m1 * m1, axis=1)
                n2 = np.sum(m2 * m2, axis=1)
                sse = (n1[:, None] - 2.0 * r1[:, None]) + (n2[None, :] - 2.0 * r2[None, :]) + 2.0 * (m1 @ m2.T)
                j1, j2 = divmod(int(np.argmin(sse)), len(v2))
                if j1 != cur_idx[p1] or j2 != cur_idx[p2]:
                    res = rw - m1[j1] - m2[j2]
                    cur_idx[p1], cur_idx[p2] = j1, j2
                    changed = True
            if use_triples and not changed:
                for p1, p2, p3 in triples:
                    v1, m1 = lookup[p1]
                    v2, m2 = lookup[p2]
                    v3, m3 = lookup[p3]
                    i1 = np.arange(max(0, cur_idx[p1] - triple_radius), min(len(v1), cur_idx[p1] + triple_radius + 1))
                    i2 = np.arange(max(0, cur_idx[p2] - triple_radius), min(len(v2), cur_idx[p2] + triple_radius + 1))
                    i3 = np.arange(max(0, cur_idx[p3] - triple_radius), min(len(v3), cur_idx[p3] + triple_radius + 1))
                    if len(i1) * len(i2) * len(i3) <= 1:
                        continue
                    M1, M2, M3 = m1[i1], m2[i2], m3[i3]
                    rw = res + m1[cur_idx[p1]] + m2[cur_idx[p2]] + m3[cur_idx[p3]]
                    n1 = np.sum(M1 * M1, axis=1) - 2.0 * (M1 @ rw)
                    n2 = np.sum(M2 * M2, axis=1) - 2.0 * (M2 @ rw)
                    n3 = np.sum(M3 * M3, axis=1) - 2.0 * (M3 @ rw)
                    sse3 = (
                        n1[:, None, None] + n2[None, :, None] + n3[None, None, :]
                        + 2.0 * (M1 @ M2.T)[:, :, None]
                        + 2.0 * (M1 @ M3.T)[:, None, :]
                        + 2.0 * (M2 @ M3.T)[None, :, :]
                    )
                    k1, k2, k3 = np.unravel_index(int(np.argmin(sse3)), sse3.shape)
                    j1, j2, j3 = int(i1[k1]), int(i2[k2]), int(i3[k3])
                    if j1 != cur_idx[p1] or j2 != cur_idx[p2] or j3 != cur_idx[p3]:
                        res = rw - m1[j1] - m2[j2] - m3[j3]
                        cur_idx[p1], cur_idx[p2], cur_idx[p3] = j1, j2, j3
                        changed = True
            if not changed:
                break

        pred = {p: int(lookup[p][0][cur_idx[p]]) for p in primes_fit}
        L_pred = float(np.sum(res ** 2))
        mt = sum(D._prime_harmonic_contribution(win, u_grid, p, N_E, cd["true_ap"][p], p_fit_max, True) for p in primes_fit)
        L_true = float(np.sum((Y - mt) ** 2))

        errs = {p: {"pred": pred[p], "true": cd["true_ap"][p]} for p in primes_target if pred[p] != cd["true_ap"][p]}
        for p in primes_target:
            if pred[p] == cd["true_ap"][p]:
                exact_tot += 1
                per_p[p] += 1
                if p <= 23:
                    exact_le23 += 1
        if not errs:
            exact_curves += 1
            diag = "EXACT"
        elif L_pred > L_true + 1e-9:
            st_curves += 1
            diag = "SEARCH_TRAP"
        else:
            mm_curves += 1
            diag = "MODEL_MISSPEC"

        per_curve.append({
            "label": cd["label"],
            "L_true": L_true,
            "L_pred": L_pred,
            "delta_L": L_pred - L_true,
            "diagnosis": diag,
            "pred": pred,
            "errs": errs,
        })

    tot = len(curves) * len(primes_target)
    return {
        "T": T,
        "p_target_max": p_target_max,
        "p_fit_max": p_fit_max,
        "u_max": u_max,
        "oracle_ps": list(oracle_ps),
        "exact": exact_tot,
        "total": tot,
        "exact_pct": 100.0 * exact_tot / tot,
        "exact_le23": exact_le23,
        "exact_curves": exact_curves,
        "search_trap_curves": st_curves,
        "model_misspec_curves": mm_curves,
        "per_p_exact": per_p,
        "elapsed_s": time.perf_counter() - t0,
        "per_curve": per_curve,
    }


def main():
    curves = load_curves_with_full_ap(97)
    primes_target = [int(p) for p in D._sieve_primes(29)]
    u_orig = math.log(37) + 0.15
    u_null_37_25 = math.log(41) - 2.0 * math.pi / 25.0

    print("=" * 108)
    print("DIAGNOSIS OF THE 12-FOR-12 TRADE (MODEL MISSPECIFICATION VS. SEARCH TRAP)")
    print("=" * 108)

    # 1. Exact decomposition of Original Baseline, A (reveal 37), and B (reveal 31+37)
    res_base = solve_batch(curves, 25.0, 29, 37, u_orig, oracle_ps=(), use_harmonic_pairs=False, use_triples=False)
    res_A = solve_batch(curves, 25.0, 29, 37, u_orig, oracle_ps=(37,), use_harmonic_pairs=False, use_triples=False)
    res_B = solve_batch(curves, 25.0, 29, 37, u_orig, oracle_ps=(31, 37), use_harmonic_pairs=False, use_triples=False)

    gained = {p: 0 for p in primes_target}
    lost = {p: 0 for p in primes_target}
    print(f"\n1. EXACT 12-FOR-12 TRADE BREAKDOWN (T=25, P_fit=37, orig u_max=log(37)+0.15={u_orig:.3f})")
    print(f"{'Curve':<7} | {'L(true)':>8} {'L(Base)':>8} {'L(A:37)':>8} {'L(B:31+37)':>10} | {'Diag(Base)':<13} {'Diag(A)':<13} {'Diag(B)':<13} | B errors")
    print("-" * 116)
    for cb, ca, cB in zip(res_base["per_curve"], res_A["per_curve"], res_B["per_curve"]):
        for p in primes_target:
            okA = p not in ca["errs"]
            okB = p not in cB["errs"]
            if okB and not okA:
                gained[p] += 1
            if okA and not okB:
                lost[p] += 1
        b_err_str = ", ".join(f"{p}:{d['pred']}/{d['true']}" for p, d in cB["errs"].items()) or "ALL EXACT"
        print(f"{cb['label']:<7} | {cb['L_true']:8.2f} {cb['L_pred']:8.2f} {ca['L_pred']:8.2f} {cB['L_pred']:10.2f} | "
              f"{cb['diagnosis']:<13} {ca['diagnosis']:<13} {cB['diagnosis']:<13} | {b_err_str}")

    print("\nSummary of original T=25 errors:")
    print(f"  Blind Baseline : {res_base['exact']}/200 | p<=23={res_base['exact_le23']}/180, p=29={res_base['per_p_exact'][29]:2d}/20 | "
          f"MODEL_MISSPEC={res_base['model_misspec_curves']}/20, SEARCH_TRAP={res_base['search_trap_curves']}/20")
    print(f"  A (reveal 37)  : {res_A['exact']}/200 | p<=23={res_A['exact_le23']}/180, p=29={res_A['per_p_exact'][29]:2d}/20 | "
          f"MODEL_MISSPEC={res_A['model_misspec_curves']}/20, SEARCH_TRAP={res_A['search_trap_curves']}/20")
    print(f"  B (reveal 31,37): {res_B['exact']}/200 | p<=23={res_B['exact_le23']}/180, p=29={res_B['per_p_exact'][29]:2d}/20 | "
          f"MODEL_MISSPEC={res_B['model_misspec_curves']}/20, SEARCH_TRAP={res_B['search_trap_curves']}/20")
    print("  12-for-12 trade (B minus A):",
          ", ".join(f"p={p}: +{gained[p]}/-{lost[p]}" for p in primes_target if gained[p] or lost[p]))

    # 2. Quantify right-edge leakage in L(a_true)
    win25 = D.DualWindowT(25.0)
    u_grid_orig = np.linspace(0.35, u_orig, 420)
    right_edge_fracs = []
    l37_vals, l53_vals = [], []
    for cd in curves:
        L37, r37, _ = eval_true_loss(win25, u_grid_orig, cd["N_E"], cd["rank"], cd["zeros"], cd["true_ap"], 37)
        L53, _, _ = eval_true_loss(win25, u_grid_orig, cd["N_E"], cd["rank"], cd["zeros"], cd["true_ap"], 53)
        frac = float(np.sum(r37[u_grid_orig > math.log(37) - 0.10] ** 2)) / max(L37, 1e-12)
        right_edge_fracs.append(frac)
        l37_vals.append(L37)
        l53_vals.append(L53)
    print(f"\n2. RIGHT-EDGE UNMODELED-PRIME LEAKAGE IN L(a_true) ON orig u_grid <= {u_orig:.3f}:")
    print(f"  Median L(p<=37) = {np.median(l37_vals):.2f} -> Median L(p<=53) = {np.median(l53_vals):.4f} "
          f"({np.median(l37_vals)/np.median(l53_vals):.0f}x drop!)")
    print(f"  Fraction of L(p<=37) in right edge u > log(37)-0.10: min={min(right_edge_fracs):.4f}, "
          f"median={np.median(right_edge_fracs):.4f}, max={max(right_edge_fracs):.4f}")

    # 3. 2x2 Ablation Matrix (Model Fix x Search Fix) at T=25
    print(f"\n3. 2x2 ABLATION MATRIX AT T=25 (P_fit=37; Analytic Hann Null u_max = log(41) - 2*pi/25 = {u_null_37_25:.4f})")
    print(f"{'Cell':<46} | {'Mode':<9} | {'Exact':>7} | {'p<=23':>7} | {'p=29':>5} | {'10/10':>5} | {'ST':>2} {'MM':>2}")
    print("-" * 100)
    matrix_results = {}
    cells = [
        ("orig_model_orig_search",   "ORIG model + ORIG search (adj-only)",            u_orig,       False, False),
        ("orig_model_harm_search",   "ORIG model + HARM search (+p^m pairs)",          u_orig,       True,  False),
        ("fixed_model_orig_search",  "FIXED model (null u_max) + ORIG search",         u_null_37_25, False, False),
        ("fixed_model_harm_search",  "FIXED model (null u_max) + HARM search",         u_null_37_25, True,  False),
        ("fixed_model_full_search",  "FIXED model (null u_max) + HARM + 3-prime blk",  u_null_37_25, True,  True),
    ]
    for key, label, um, hp, tr in cells:
        matrix_results[key] = {}
        for mname, orc in [("BLIND", ()), ("A(37)", (37,)), ("B(31+37)", (31, 37))]:
            r = solve_batch(curves, 25.0, 29, 37, um, oracle_ps=orc, use_harmonic_pairs=hp, use_triples=tr)
            matrix_results[key][mname] = {k: r[k] for k in ["exact", "total", "exact_pct", "exact_le23", "exact_curves",
                                                             "search_trap_curves", "model_misspec_curves", "per_p_exact", "elapsed_s"]}
            print(f"{label:<46} | {mname:<9} | {r['exact']:3d}/200 | {r['exact_le23']:3d}/180 | "
                  f"{r['per_p_exact'][29]:2d}/20 | {r['exact_curves']:2d}/20 | {r['search_trap_curves']:2d} {r['model_misspec_curves']:2d}")
        print("-" * 100)

    # 4. Multi-height (T=12, 16, 20, 25) & Higher-prime (p<=31, p<=37) BLIND tests (zero free parameters!)
    print("\n4. ZERO-PARAMETER ANALYTIC RULE ACROSS T in {12, 16, 20, 25} (100% BLIND, NO ORACLE):")
    print(f"{'T':>4} | {'Variant':<42} | {'P_fit':>5} {'u_max':>6} | {'Exact':>8} {'Pct':>6} | {'10/10':>5} | {'ST':>2} {'MM':>2} | {'Time':>5}")
    print("-" * 104)
    multi_T = {}
    for T in [12.0, 16.0, 20.0, 25.0]:
        p_fit_auto = 37
        while math.log(_next_prime(p_fit_auto)) - 2.0 * math.pi / T < math.log(29):
            p_fit_auto = _next_prime(p_fit_auto)
        u_auto = math.log(_next_prime(p_fit_auto)) - 2.0 * math.pi / T
        r0 = solve_batch(curves, T, 29, 37, u_orig, use_harmonic_pairs=False, use_triples=False)
        r1 = solve_batch(curves, T, 29, p_fit_auto, u_auto, use_harmonic_pairs=False, use_triples=False)
        r2 = solve_batch(curves, T, 29, p_fit_auto, u_auto, use_harmonic_pairs=True, use_triples=True)
        multi_T[str(T)] = {
            "orig": {k: r0[k] for k in ["exact", "total", "exact_pct", "exact_curves", "search_trap_curves", "model_misspec_curves"]},
            "model_only": {k: r1[k] for k in ["p_fit_max", "u_max", "exact", "total", "exact_pct", "exact_curves", "search_trap_curves", "model_misspec_curves"]},
            "model_plus_search": {k: r2[k] for k in ["p_fit_max", "u_max", "exact", "total", "exact_pct", "exact_curves", "search_trap_curves", "model_misspec_curves", "elapsed_s"]},
        }
        for vname, r in [("ORIG (u=log37+0.15, adj-only)", r0),
                         ("MODEL FIX ONLY (analytic null u_max)", r1),
                         ("MODEL + SEARCH FIX (+harm +3-prime)", r2)]:
            print(f"{T:4.0f} | {vname:<42} | {r['p_fit_max']:5d} {r['u_max']:6.3f} | "
                  f"{r['exact']:3d}/{r['total']:<4d} {r['exact_pct']:5.1f}% | {r['exact_curves']:2d}/20 | "
                  f"{r['search_trap_curves']:2d} {r['model_misspec_curves']:2d} | {r['elapsed_s']:4.2f}s")
        print("-" * 104)

    print("\n5. HIGHER-PRIME BLIND GENERALIZATION AT T=25 (ZERO ORACLE):")
    higher_primes = {}
    for p_targ, p_fit in [(29, 37), (31, 41), (37, 47), (37, 53)]:
        u_auto = math.log(_next_prime(p_fit)) - 2.0 * math.pi / 25.0
        r = solve_batch(curves, 25.0, p_targ, p_fit, u_auto, use_harmonic_pairs=True, use_triples=True)
        higher_primes[f"p_le_{p_targ}_Pfit_{p_fit}"] = {
            k: r[k] for k in ["p_target_max", "p_fit_max", "u_max", "exact", "total", "exact_pct",
                              "exact_curves", "search_trap_curves", "model_misspec_curves", "per_p_exact", "elapsed_s"]
        }
        tail = " ".join(f"p{p}={r['per_p_exact'][p]}/20" for p in sorted(r["per_p_exact"]) if p >= 23)
        print(f"  p<={p_targ:2d} (P_fit={p_fit:2d}, u_max={u_auto:.3f}): {r['exact']:3d}/{r['total']} ({r['exact_pct']:5.1f}%) | "
              f"exact_curves={r['exact_curves']:2d}/20 | ST={r['search_trap_curves']:2d} MM={r['model_misspec_curves']:2d} | {tail}")

    out = {
        "trade_12_for_12_T25": {
            "gained_B_minus_A": gained,
            "lost_B_minus_A": lost,
            "baseline_no_oracle": {
                "exact": res_base["exact"], "exact_le23": res_base["exact_le23"], "p29": res_base["per_p_exact"][29],
                "model_misspec_curves": res_base["model_misspec_curves"], "search_trap_curves": res_base["search_trap_curves"],
            },
            "A_reveal_only_a37": {
                "exact": res_A["exact"], "exact_le23": res_A["exact_le23"], "p29": res_A["per_p_exact"][29],
                "model_misspec_curves": res_A["model_misspec_curves"], "search_trap_curves": res_A["search_trap_curves"],
            },
            "B_reveal_a31_and_a37": {
                "exact": res_B["exact"], "exact_le23": res_B["exact_le23"], "p29": res_B["per_p_exact"][29],
                "model_misspec_curves": res_B["model_misspec_curves"], "search_trap_curves": res_B["search_trap_curves"],
                "trapped_curves": [
                    {"label": c["label"], "L_true": c["L_true"], "L_pred": c["L_pred"],
                     "delta_L": c["delta_L"], "errs": {str(k): v for k, v in c["errs"].items()}}
                    for c in res_B["per_curve"] if c["diagnosis"] == "SEARCH_TRAP"
                ],
            },
        },
        "right_edge_leakage_T25": {
            "orig_u_max": u_orig,
            "median_L_true_p37": float(np.median(l37_vals)),
            "median_L_true_p53": float(np.median(l53_vals)),
            "min_right_edge_energy_frac": float(min(right_edge_fracs)),
            "median_right_edge_energy_frac": float(np.median(right_edge_fracs)),
        },
        "ablation_matrix_T25": matrix_results,
        "multi_T_blind": multi_T,
        "higher_primes_T25_blind": higher_primes,
    }
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "results", "diagnose_12_for_12_trade.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved full diagnostic results -> {out_path}")


if __name__ == "__main__":
    main()
