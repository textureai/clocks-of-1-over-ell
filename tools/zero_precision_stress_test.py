#!/usr/bin/env python3
"""
tools/zero_precision_stress_test.py
===================================
Quantifies how many decimal places of zero precision are required for reliable blind
recovery of elliptic-curve Frobenius traces a_p at T = 25 across ALL 40 certified curves
(20 development + 20 unseen, spanning ranks 0, 1, 2, 3 and conductors 11..5077).

Tests:
  1. Deterministic decimal rounding round(gamma, d) for d in {full (~11), 6, 5, 4, 3, 2, 1}
     across all three target regimes at T = 25:
       - p <= 29 (P_fit = 37, q_next = 41, u_max = 3.4622)  [400 integer traces]
       - p <= 31 (P_fit = 41, q_next = 43, u_max = 3.5099)  [440 integer traces]
       - p <= 37 (P_fit = 47, q_next = 49, u_max = 3.6405)  [480 integer traces]
  2. Monte Carlo uniform rounding noise gamma + U(-0.5*10^-d, +0.5*10^-d) across
     20 seeds x 40 curves = 800 trials per (regime, d) for d in {5, 4, 3, 2}.
  3. Fragile-curve spotlight on 64a1 (margin +0.0038 at p=37), 61a1, and 19a1.
  4. Blind self-certification: evaluates whether the exact sphere decoder's blind gap
     between the #1 and #2 distinct target vectors (L_2nd / L_1st and L_2nd - L_1st)
     flags rounding-induced flips WITHOUT knowing the true coefficients.
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools.elliptic_lattice_inversion as D
import tools.diagnose_12_for_12_trade as T12
import tools.exact_sphere_audit_and_unseen as ESA


def _babai_upper_bound(ctx: dict, Y: np.ndarray, N_E: int, nl_combos: list,
                       lin_legal: list, lin_legal_sets: list):
    """
    Fast (<0.1ms) valid upper bound from exact QR Babai back-substitution on the top
    3 nonlinear triples, guaranteeing blind exact sphere decoding needs NO external heuristic.
    """
    primes_lin_ord, R = ctx["primes_lin_ord"], ctx["R"]
    n_lin = len(primes_lin_ord)
    best_L = float("inf")
    best_map = None
    for cp, nl_t, z in nl_combos[:3]:
        if cp >= best_L:
            break
        x = [0] * n_lin
        sse = cp
        for k in range(n_lin - 1, -1, -1):
            rhs = z[k]
            for j in range(k + 1, n_lin):
                rhs -= R[k, j] * x[j]
            center = rhs / R[k, k]
            # Nearest legal integer in lin_legal[k]
            arr = lin_legal[k]
            v = int(arr[int(np.argmin(np.abs(arr - center)))])
            x[k] = v
            d = rhs - R[k, k] * v
            sse += d * d
        if sse < best_L:
            best_L = sse
            m = dict(zip(primes_lin_ord, x))
            m[2], m[3], m[5] = nl_t
            best_map = m
    return best_L, best_map


def blind_sphere_top2_distinct_targets(ctx: dict, N_E: int, rank: int, zeros: list,
                                       p_target_max: int, search_mult: float = 4.0,
                                       max_cap: float = 25.0):
    """
    100% BLIND provably exact global sphere decoder returning BOTH:
      - best1 = (L1, map1): global optimum across the entire Hasse box,
      - best2 = (L2, map2): global best vector that differs from map1 on >= 1 prime <= p_target_max!
    This provides both the exact blind prediction AND an exact blind self-certification margin.
    """
    win, u_grid, p_fit_max = ctx["win"], ctx["u_grid"], ctx["p_fit_max"]
    primes_fit, primes_lin_ord, R = ctx["primes_fit"], ctx["primes_lin_ord"], ctx["R"]
    primes_target = [p for p in primes_fit if p <= p_target_max]
    n_lin = len(primes_lin_ord)

    Y = win.eval_Y_from_zeros(u_grid, N_E, rank, zeros)
    nl_combos = ESA._build_nl_combos(ctx, Y, N_E)
    lin_legal = [D._legal_ap_values(p, N_E) for p in primes_lin_ord]
    lin_legal_sets = [set(int(v) for v in arr) for arr in lin_legal]
    lin_lo = [int(arr[0]) for arr in lin_legal]
    lin_hi = [int(arr[-1]) for arr in lin_legal]

    babai_L, babai_map = _babai_upper_bound(ctx, Y, N_E, nl_combos, lin_legal, lin_legal_sets)

    # Pass 1: find provably exact global minimum best1 (fast dynamic pruning)
    best1_L = babai_L + 1e-7
    best1_map = babai_map
    x_cur = [0] * n_lin
    nodes = 0

    def rec1(k, partial_sse, z_vec, nl_t):
        nonlocal best1_L, best1_map, nodes
        nodes += 1
        rhs = z_vec[k]
        for j in range(k + 1, n_lin):
            rhs -= R[k, j] * x_cur[j]
        rkk = R[k, k]
        rem = best1_L - partial_sse
        if rem < 0.0:
            return
        half_w = math.sqrt(rem) / abs(rkk)
        center = rhs / rkk
        lo = max(lin_lo[k], int(math.ceil(center - half_w - 1e-12)))
        hi = min(lin_hi[k], int(math.floor(center + half_w + 1e-12)))
        if lo > hi:
            return
        for v in sorted(range(lo, hi + 1), key=lambda vv: abs(vv - center)):
            if v not in lin_legal_sets[k]:
                continue
            d = rhs - rkk * v
            ns = partial_sse + d * d
            if ns <= best1_L + 1e-12:
                x_cur[k] = v
                if k == 0:
                    if ns < best1_L:
                        best1_L = ns
                        m = dict(zip(primes_lin_ord, x_cur))
                        m[2], m[3], m[5] = nl_t
                        best1_map = m
                else:
                    rec1(k - 1, ns, z_vec, nl_t)

    for cp, nl_t, z in nl_combos:
        if cp > best1_L + 1e-12:
            break
        rec1(n_lin - 1, cp, z, nl_t)

    # Pass 2: find provably exact runner-up distinct on primes_target
    targ1 = tuple(best1_map[p] for p in primes_target)
    bound2 = max(best1_L * search_mult, best1_L + 0.05)
    best2_L = float("inf")
    best2_map = None

    while best2_map is None and bound2 <= max_cap + 1e-9:
        cur_b = bound2

        def rec2(k, partial_sse, z_vec, nl_t):
            nonlocal best2_L, best2_map, cur_b, nodes
            nodes += 1
            rhs = z_vec[k]
            for j in range(k + 1, n_lin):
                rhs -= R[k, j] * x_cur[j]
            rkk = R[k, k]
            rem = cur_b - partial_sse
            if rem < 0.0:
                return
            half_w = math.sqrt(rem) / abs(rkk)
            center = rhs / rkk
            lo = max(lin_lo[k], int(math.ceil(center - half_w - 1e-12)))
            hi = min(lin_hi[k], int(math.floor(center + half_w + 1e-12)))
            if lo > hi:
                return
            for v in sorted(range(lo, hi + 1), key=lambda vv: abs(vv - center)):
                if v not in lin_legal_sets[k]:
                    continue
                d = rhs - rkk * v
                ns = partial_sse + d * d
                if ns <= cur_b + 1e-12:
                    x_cur[k] = v
                    if k == 0:
                        m = dict(zip(primes_lin_ord, x_cur))
                        m[2], m[3], m[5] = nl_t
                        if tuple(m[p] for p in primes_target) != targ1:
                            if ns < best2_L:
                                best2_L = ns
                                best2_map = m
                                if ns + 1e-9 < cur_b:
                                    cur_b = ns + 1e-9
                    else:
                        rec2(k - 1, ns, z_vec, nl_t)

        for cp, nl_t, z in nl_combos:
            if cp > cur_b + 1e-12:
                break
            rec2(n_lin - 1, cp, z, nl_t)
        if best2_map is None:
            if bound2 >= max_cap:
                break
            bound2 = min(max_cap, max(bound2 * 3.0, bound2 + 0.5))

    def exact_sse(ap_map):
        if ap_map is None:
            return float("inf")
        m_vec = sum(D._prime_harmonic_contribution(win, u_grid, p, N_E, ap_map[p], p_fit_max, True)
                    for p in primes_fit)
        return float(np.sum((Y - m_vec) ** 2))

    L1 = exact_sse(best1_map)
    L2 = exact_sse(best2_map)
    return {
        "L1": L1,
        "map1": best1_map,
        "L2": L2,
        "map2": best2_map,
        "blind_gap": L2 - L1,
        "blind_ratio": L2 / max(L1, 1e-12),
        "nodes": nodes,
    }


def main():
    dev_curves = T12.load_curves_with_full_ap(97)
    unseen_curves = ESA.load_or_compute_unseen_curves(25.0)
    for c in dev_curves:
        c["split"] = "dev"
    for c in unseen_curves:
        c["split"] = "unseen"
    all_curves = dev_curves + unseen_curves
    n_curves = len(all_curves)

    regimes = [
        ("p_le_29", 29, 37),
        ("p_le_31", 31, 41),
        ("p_le_37", 37, 47),
    ]
    digits_list = [None, 6, 5, 4, 3, 2, 1]  # None = full ~11-digit AFE zeros

    print("=" * 116)
    print(f"ZERO-PRECISION STRESS TEST ACROSS ALL {n_curves} CERTIFIED ELLIPTIC CURVES (20 DEV + 20 UNSEEN, T = 25)")
    print("=" * 116)

    det_results = {}
    spotlight_labels = ["64a1", "61a1", "19a1"]
    spotlight = {rname: {lbl: {} for lbl in spotlight_labels} for rname, _, _ in regimes}

    # Prebuild QR contexts
    ctxs = {}
    for rname, pt, pf in regimes:
        qn = ESA._next_prime_power(pf)
        um = math.log(qn) - 2.0 * math.pi / 25.0
        ctxs[rname] = ESA._prepare_qr_context(25.0, pf, um)

    # 1. DETERMINISTIC DECIMAL ROUNDING SWEEP
    print("\n1. DETERMINISTIC DECIMAL ROUNDING round(gamma, d) [max |delta_gamma| <= 0.5 * 10^-d]:")
    for rname, pt, pf in regimes:
        ctx = ctxs[rname]
        primes_target = [p for p in ctx["primes_fit"] if p <= pt]
        tot_ap = n_curves * len(primes_target)
        det_results[rname] = {}

        print(f"\n  --- Regime {rname}: p <= {pt} (P_fit={pf}, q_next={ESA._next_prime_power(pf)}, u_max={ctx['u_max']:.4f}, {tot_ap} traces) ---")
        print(f"  {'Digits d':<11} {'Max |dg|':>9} | {'Exact a_p':>11} {'Pct':>6} | {'Curves':>7} | {'Min Gap(ok)':>11} {'Max Gap(err)':>12} | Failed curves (p:pred/true)")
        print("  " + "-" * 108)

        for d in digits_list:
            d_key = "full(~11)" if d is None else f"{d}dp"
            max_err_str = "~1e-11" if d is None else f"{0.5 * (10.0 ** (-d)):.1e}"
            exact_ap = 0
            exact_curves = 0
            ok_gaps = []
            err_gaps = []
            ok_ratios = []
            err_ratios = []
            failed_details = []
            t0 = time.perf_counter()

            for cd in all_curves:
                z_in = cd["zeros"] if d is None else [round(g, d) for g in cd["zeros"]]
                res = blind_sphere_top2_distinct_targets(ctx, cd["N_E"], cd["rank"], z_in, pt)
                pred = res["map1"]
                errs = [(p, pred[p], cd["true_ap"][p]) for p in primes_target if pred[p] != cd["true_ap"][p]]
                exact_ap += len(primes_target) - len(errs)
                if not errs:
                    exact_curves += 1
                    ok_gaps.append(res["blind_gap"])
                    ok_ratios.append(res["blind_ratio"])
                else:
                    err_gaps.append(res["blind_gap"])
                    err_ratios.append(res["blind_ratio"])
                    failed_details.append({
                        "label": cd["label"],
                        "split": cd["split"],
                        "L1": res["L1"],
                        "L2": res["L2"],
                        "blind_gap": res["blind_gap"],
                        "blind_ratio": res["blind_ratio"],
                        "errs": [{"p": p, "pred": pr, "true": tr} for p, pr, tr in errs],
                    })
                if cd["label"] in spotlight_labels:
                    # Signed margin: +blind_gap if winner is true, -blind_gap if winner is wrong
                    # (if wrong, verify whether runner-up is true)
                    runner_is_true = (res["map2"] is not None and
                                      all(res["map2"][p] == cd["true_ap"][p] for p in primes_target))
                    signed_gap = res["blind_gap"] if not errs else (-res["blind_gap"] if runner_is_true else float("nan"))
                    spotlight[rname][cd["label"]][d_key] = {
                        "exact": (not errs),
                        "L1": res["L1"],
                        "L2": res["L2"],
                        "signed_W_minus_T": signed_gap,
                        "errs": [{"p": p, "pred": pr, "true": tr} for p, pr, tr in errs],
                    }

            dt = time.perf_counter() - t0
            min_ok_gap = min(ok_gaps) if ok_gaps else float("nan")
            max_err_gap = max(err_gaps) if err_gaps else float("nan")
            min_ok_str = f"{min_ok_gap:11.4f}" if ok_gaps else "        n/a"
            max_err_str_g = f"{max_err_gap:12.4f}" if err_gaps else "       (0err)"
            fail_brief = ", ".join(
                f"{fd['label']}(" + "/".join(f"{e['p']}:{e['pred']}!={e['true']}" for e in fd["errs"]) + ")"
                for fd in failed_details[:4]
            )
            if len(failed_details) > 4:
                fail_brief += f" +{len(failed_details) - 4} more"
            if not failed_details:
                fail_brief = "NONE (40/40 EXACT)"

            print(f"  {d_key:<11} {max_err_str:>9} | {exact_ap:4d}/{tot_ap:<6d} {100*exact_ap/tot_ap:5.1f}% | "
                  f"{exact_curves:2d}/40   | {min_ok_str} {max_err_str_g} | {fail_brief}")

            det_results[rname][d_key] = {
                "digits": d,
                "exact_ap": exact_ap,
                "total_ap": tot_ap,
                "exact_ap_pct": 100.0 * exact_ap / tot_ap,
                "exact_curves": exact_curves,
                "n_curves": n_curves,
                "exact_curves_pct": 100.0 * exact_curves / n_curves,
                "min_ok_blind_gap": min_ok_gap if ok_gaps else None,
                "max_err_blind_gap": max_err_gap if err_gaps else None,
                "min_ok_blind_ratio": min(ok_ratios) if ok_ratios else None,
                "max_err_blind_ratio": max(err_ratios) if err_ratios else None,
                "failed_curves": failed_details,
                "elapsed_s": dt,
            }

    # 2. FRAGILE-CURVE SPOTLIGHT AT p <= 37
    print("\n2. FRAGILE-CURVE SPOTLIGHT AT p <= 37 (signed margin L*(wrong) - L*(true); negative = FLIPPED):")
    print(f"  {'Curve':<6} | " + " | ".join(f"{('full(~11)' if d is None else f'{d}dp'):>12}" for d in digits_list))
    print("  " + "-" * 108)
    for lbl in spotlight_labels:
        cells = []
        for d in digits_list:
            dk = "full(~11)" if d is None else f"{d}dp"
            s = spotlight["p_le_37"][lbl][dk]
            val = s["signed_W_minus_T"]
            tag = "OK" if s["exact"] else "FLIP"
            cells.append(f"{val:+.4f}({tag:>4s})" if not math.isnan(val) else f"   ({tag:>4s})")
        print(f"  {lbl:<6} | " + " | ".join(f"{c:>12}" for c in cells))

    # 3. MONTE CARLO UNIFORM ROUNDING JITTER (20 seeds x 40 curves = 800 trials per cell!)
    mc_digits = [5, 4, 3, 2]
    n_seeds = 20
    print(f"\n3. MONTE CARLO UNIFORM ROUNDING JITTER gamma + U(-0.5*10^-d, +0.5*10^-d) "
          f"({n_seeds} seeds x {n_curves} curves = {n_seeds*n_curves} trials/cell):")
    print(f"  {'Regime':<9} | {'Digits d':<6} {'Half-w':>8} | {'Exact Curves':>14} {'Curve%':>7} | "
          f"{'Exact a_p%':>10} | {'64a1 exact':>10} | {'Flagged if gap<0.02 (err caught / ok kept)':>42}")
    print("  " + "-" * 116)

    mc_results = {}
    rng = np.random.default_rng(20261130)
    for rname, pt, pf in regimes:
        ctx = ctxs[rname]
        primes_target = [p for p in ctx["primes_fit"] if p <= pt]
        mc_results[rname] = {}
        for d in mc_digits:
            hw = 0.5 * (10.0 ** (-d))
            tot_trials = 0
            ok_trials = 0
            tot_ap = 0
            ok_ap = 0
            c64_ok = 0
            # Track blind margin abstention at gap < 0.02 and ratio < 1.5
            err_total = 0
            err_caught_gap = 0
            ok_kept_gap = 0
            err_caught_rat = 0
            ok_kept_rat = 0

            for _seed in range(n_seeds):
                for cd in all_curves:
                    noise = rng.uniform(-hw, hw, size=len(cd["zeros"]))
                    z_pert = [float(g + dg) for g, dg in zip(cd["zeros"], noise)]
                    res = blind_sphere_top2_distinct_targets(ctx, cd["N_E"], cd["rank"], z_pert, pt)
                    pred = res["map1"]
                    n_wrong = sum(1 for p in primes_target if pred[p] != cd["true_ap"][p])
                    tot_trials += 1
                    tot_ap += len(primes_target)
                    ok_ap += len(primes_target) - n_wrong
                    if n_wrong == 0:
                        ok_trials += 1
                        if cd["label"] == "64a1":
                            c64_ok += 1
                        if res["blind_gap"] >= 0.02:
                            ok_kept_gap += 1
                        if res["blind_ratio"] >= 1.5:
                            ok_kept_rat += 1
                    else:
                        err_total += 1
                        if res["blind_gap"] < 0.02:
                            err_caught_gap += 1
                        if res["blind_ratio"] < 1.5:
                            err_caught_rat += 1

            cert_str = (f"{err_caught_gap}/{err_total} err flagged | {ok_kept_gap}/{ok_trials} ok kept"
                        if err_total > 0 else f"0/0 err | {ok_kept_gap}/{ok_trials} ok kept")
            print(f"  {rname:<9} | {d}dp    {hw:8.1e} | {ok_trials:4d}/{tot_trials:<4d}      {100*ok_trials/tot_trials:6.2f}% | "
                  f"{100*ok_ap/tot_ap:9.3f}% | {c64_ok:2d}/{n_seeds:<2d}      | {cert_str}")

            mc_results[rname][f"{d}dp"] = {
                "digits": d,
                "half_width": hw,
                "n_trials": tot_trials,
                "exact_curves": ok_trials,
                "exact_curves_pct": 100.0 * ok_trials / tot_trials,
                "exact_ap": ok_ap,
                "total_ap": tot_ap,
                "exact_ap_pct": 100.0 * ok_ap / tot_ap,
                "c64a1_exact": c64_ok,
                "c64a1_trials": n_seeds,
                "err_total": err_total,
                "err_caught_gap_lt_0p02": err_caught_gap,
                "ok_kept_gap_ge_0p02": ok_kept_gap,
                "err_caught_ratio_lt_1p5": err_caught_rat,
                "ok_kept_ratio_ge_1p5": ok_kept_rat,
            }

    out = {
        "n_curves": n_curves,
        "T": 25.0,
        "baseline_zero_tolerance": "brentq xtol=rtol=1e-11 (~11 decimal places)",
        "deterministic_rounding": det_results,
        "fragile_spotlight": spotlight,
        "monte_carlo_uniform_jitter": mc_results,
    }
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "results", "zero_precision_stress_test.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved complete zero-precision stress test -> {out_path}")


if __name__ == "__main__":
    main()
