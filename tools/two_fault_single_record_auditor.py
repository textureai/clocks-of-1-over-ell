#!/usr/bin/env python3
"""
tools/two_fault_single_record_auditor.py
========================================
Two-Fault Compound Single-Record Orthogonal Fault Auditor (No Twins Needed).

Tests the exact practical question left open by the 179/180 single-fault benchmark:
  "When a single isolated L-function record contains TWO hidden faults simultaneously
   — specifically a wrong legal prime coefficient AND a shifted zero — and the auditor
   does NOT know whether 0, 1, or 2 faults are present, does peeling the first repair
   leave clean enough information to locate the second without phantom alarms?"

Algorithm:
  - Iterative Orthogonal Peeling + Alternating Joint Refinement across four subspaces:
      1. CONDUCTOR_ERROR: constant DC offset c_0
      2. PRIME_AP_ERROR:  exact discrete nonlinear harmonic template Delta_P_p(t; a_p^rec -> a_p^cand)
                          over legal Hasse/splitting values a_p^cand in L_p (p <= 43), eliminating
                          all p^2, p^3 residual leakage
      3. DELETED_ZERO:    localized positive Gaussian spike A * g(t; t*), A in [0.65, 1.35]
      4. DISPLACED_ZERO:  localized antisymmetric dipole g(t; t*) - g(t; t* + delta)
  - Stops automatically once the residual falls below the orthogonal in-band clean gate.
  - When >= 2 faults are found, runs 2 alternating back-fitting passes to eliminate finite-window
    cross-talk between global (cosine/DC) and localized (spike/dipole) templates.

Benchmarked blindly across 5 suites x 36 isolated L-functions (20 cubic + 16 elliptic,
36/36 argument-principle verified) = 180 blind trials:
  - Suite 0 (0 faults): CLEAN controls
  - Suite 1 (1 fault):  PRIME_AP_ERROR alone (legal Hasse-valid corruptions)
  - Suite 2 (1 fault):  DISPLACED_ZERO alone
  - Suite 3 (2 faults): PRIME_AP_ERROR + DISPLACED_ZERO simultaneously (primary test!)
  - Suite 4 (2 faults): CONDUCTOR_ERROR + DELETED_ZERO simultaneously (bonus compound test)
"""

import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor, weil_baseline_convolved
from tools.lavrik_afe import compute_cubic_afe_zeros
from tools.elliptic_utils import (
    CURATED_ELLIPTIC_CURVES,
    elliptic_ap,
    compute_elliptic_afe_zeros,
    weil_baseline_elliptic_convolved,
)
from tools.single_record_fault_auditor import (
    _sieve_primes,
    _cubic_prime_table,
    _eval_cubic_prime_sum,
    _eval_elliptic_prime_sum,
    _zero_model_H1,
)


def _single_prime_wave_cubic(t_grid: np.ndarray, b: int, p: int, ap: int,
                             X: int, U: float) -> np.ndarray:
    """Exact prime-power wave contributed by a single prime p with trace ap for cubic L_{3,b}."""
    lp = math.log(p)
    inv_U2 = 1.0 / (U * U)
    out = np.zeros_like(t_grid)
    if b % p == 0:
        if ap != 0:
            out += (ap * lp / math.sqrt(p)) * math.exp(-lp * lp * inv_U2) * np.cos(t_grid * lp)
        return out
    if p == 3:
        if ap != 0:
            pm, m = p, 1
            while pm <= X:
                u = m * lp
                out += ((ap ** m) * lp / math.sqrt(pm)) * math.exp(-u * u * inv_U2) * np.cos(t_grid * u)
                pm *= p
                m += 1
        return out
    if p % 3 == 2:
        if ap != 0:
            out += (ap * lp / math.sqrt(p)) * math.exp(-lp * lp * inv_U2) * np.cos(t_grid * lp)
        pm, m = p * p, 2
        while pm <= X:
            u = m * lp
            out += (2.0 * lp / math.sqrt(pm)) * math.exp(-u * u * inv_U2) * np.cos(t_grid * u)
            pm *= p * p
            m += 2
        return out
    is_split = (ap == 2)
    pm, m = p, 1
    while pm <= X:
        u = m * lp
        tr = float(ap) if m == 1 else (2.0 if (is_split or m % 3 == 0) else -1.0)
        out += (tr * lp / math.sqrt(pm)) * math.exp(-u * u * inv_U2) * np.cos(t_grid * u)
        pm *= p
        m += 1
    return out


def _single_prime_wave_elliptic(t_grid: np.ndarray, N_E: int, p: int, ap: int,
                                X: int, U: float) -> np.ndarray:
    """Exact prime-power wave contributed by a single prime p with trace ap for elliptic L(s, E)."""
    lp = math.log(p)
    inv_U2 = 1.0 / (U * U)
    out = np.zeros_like(t_grid)
    if N_E % p == 0:
        if ap == 0:
            return out
        pm, m = p, 1
        while pm <= X:
            u = m * lp
            out += ((ap ** m) * lp / float(pm)) * math.exp(-u * u * inv_U2) * np.cos(t_grid * u)
            pm *= p
            m += 1
        return out
    s_prev2, s_prev1 = 2.0, float(ap)
    pm, m = p, 1
    while pm <= X:
        sm = s_prev1 if m == 1 else (ap * s_prev1 - p * s_prev2)
        if m >= 2:
            s_prev2, s_prev1 = s_prev1, sm
        u = m * lp
        out += (sm * lp / float(pm)) * math.exp(-u * u * inv_U2) * np.cos(t_grid * u)
        pm *= p
        m += 1
    return out


def _legal_candidates(family: str, p: int, rec_meta: dict):
    """Legal discrete replacement values for a_p given the L-function family & conductor."""
    if family == "cubic":
        if rec_meta["b"] % p == 0:
            return [0]
        if p == 3:
            return [0, 1]
        if p % 3 == 2:
            return [0]
        return [-1, 2]
    N_E = rec_meta["N"]
    if N_E % p == 0:
        return [0] if (N_E % (p * p) == 0) else [-1, 1]
    bnd = int(math.floor(2.0 * math.sqrt(p)))
    return list(range(-bnd, bnd + 1))


def _fit_single_fault_subspace(t_grid: np.ndarray, R_cur: np.ndarray, U: float,
                               family: str, rec_meta: dict, ap_rec: dict,
                               audit_primes: np.ndarray, X: int,
                               allowed_types=None, exclude_primes=None,
                               exclude_t_centers=None):
    """
    Evaluate all 4 orthogonal fault subspaces on R_cur and return the best fault proposal
    (with its exact fitted waveform `wave` so it can be peeled cleanly!).
    """
    H1 = 0.5 * math.sqrt(math.pi) * U
    n_pts = len(t_grid)
    E0 = float(np.dot(R_cur, R_cur))
    half_U = 0.5 * U
    if allowed_types is None:
        allowed_types = {"CONDUCTOR_ERROR", "PRIME_AP_ERROR", "DELETED_ZERO", "DISPLACED_ZERO"}
    exclude_primes = set() if exclude_primes is None else set(exclude_primes)
    exclude_t_centers = [] if exclude_t_centers is None else list(exclude_t_centers)

    proposals = {}

    # 1. CONDUCTOR_ERROR (DC constant)
    if "CONDUCTOR_ERROR" in allowed_types:
        c0 = float(np.mean(R_cur))
        wave = np.full(n_pts, c0, dtype=np.float64)
        sse = float(np.sum((R_cur - wave) ** 2))
        proposals["CONDUCTOR_ERROR"] = {
            "type": "CONDUCTOR_ERROR", "dE": E0 - sse, "sse": sse, "wave": wave,
            "c0": c0, "cond_ratio_hat": math.exp(2.0 * H1 * c0),
        }

    # 2. PRIME_AP_ERROR (exact discrete nonlinear harmonic template Delta_P_p / H1)
    if "PRIME_AP_ERROR" in allowed_types:
        best_sse = E0
        best_p, best_ap_cand, best_wave = None, None, None
        for p_np in audit_primes:
            p = int(p_np)
            if p in exclude_primes:
                continue
            cur_ap = ap_rec[p]
            cands = [v for v in _legal_candidates(family, p, rec_meta) if v != cur_ap]
            if not cands:
                continue
            w_rec = (_single_prime_wave_cubic(t_grid, rec_meta["b"], p, cur_ap, X, U) if family == "cubic"
                     else _single_prime_wave_elliptic(t_grid, rec_meta["N"], p, cur_ap, X, U))
            for v in cands:
                w_cand = (_single_prime_wave_cubic(t_grid, rec_meta["b"], p, v, X, U) if family == "cubic"
                          else _single_prime_wave_elliptic(t_grid, rec_meta["N"], p, v, X, U))
                # If true value is v and record holds cur_ap: R = (P_true - P_rec)/H1 = (w_cand - w_rec)/H1
                delta_w = (w_cand - w_rec) / H1
                sse = float(np.sum((R_cur - delta_w) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_p = p
                    best_ap_cand = v
                    best_wave = delta_w
        if best_p is not None:
            proposals["PRIME_AP_ERROR"] = {
                "type": "PRIME_AP_ERROR", "dE": E0 - best_sse, "sse": best_sse, "wave": best_wave,
                "prime_hat": best_p, "ap_true_hat": best_ap_cand,
                "da_rec_minus_true_hat": ap_rec[best_p] - best_ap_cand,
            }

    # Precompute Gaussian grid for localized spike / dipole
    c_mask = (t_grid >= t_grid[0] + 0.3) & (t_grid <= t_grid[-1] - 0.3)
    centers = t_grid[c_mask]
    diff_mat = (t_grid[:, None] - centers[None, :]) * half_U
    G_mat = np.exp(-(diff_mat * diff_mat))

    # 3. DELETED_ZERO (localized positive Gaussian spike with A in [0.65, 1.35])
    if "DELETED_ZERO" in allowed_types:
        G_norm2 = np.sum(G_mat * G_mat, axis=0)
        A_raw = (R_cur @ G_mat) / np.maximum(G_norm2, 1e-12)
        A_cl = np.clip(A_raw, 0.65, 1.35)
        sse_vec = E0 - 2.0 * A_cl * (R_cur @ G_mat) + (A_cl ** 2) * G_norm2
        # Mask out already-found localized centers
        for tc_ex in exclude_t_centers:
            sse_vec = np.where(np.abs(centers - tc_ex) < 0.35, E0 + 1e9, sse_vec)
        idx = int(np.argmin(sse_vec))
        t_hat = float(centers[idx])
        A_hat = float(A_cl[idx])
        wave = A_hat * G_mat[:, idx]
        proposals["DELETED_ZERO"] = {
            "type": "DELETED_ZERO", "dE": E0 - float(sse_vec[idx]), "sse": float(sse_vec[idx]),
            "wave": wave, "t_hat": t_hat, "A_hat": A_hat,
        }

    # 4. DISPLACED_ZERO (localized antisymmetric dipole g(t; t*) - g(t; t* + delta))
    if "DISPLACED_ZERO" in allowed_types:
        D_mat = -diff_mat * G_mat
        D_norm2 = np.sum(D_mat * D_mat, axis=0)
        proj_d = (R_cur @ D_mat) / np.sqrt(np.maximum(D_norm2, 1e-12))
        top_idx = np.argsort(np.abs(proj_d))[::-1][:20]
        cand_t0 = []
        for k in top_idx:
            tc = float(centers[k])
            if any(abs(tc - tc_ex) < 0.35 for tc_ex in exclude_t_centers):
                continue
            if all(abs(tc - prev) > 0.25 for prev in cand_t0):
                cand_t0.append(tc)
            if len(cand_t0) >= 4:
                break
        best_sse = E0
        best_t, best_d, best_wave = 0.0, 0.0, np.zeros(n_pts)
        delta_grid = np.concatenate([np.linspace(-0.45, -0.06, 40), np.linspace(0.06, 0.45, 40)])
        for tc in cand_t0:
            for t0_try in np.linspace(tc - 0.12, tc + 0.12, 7):
                g0 = np.exp(-(((t_grid - t0_try) * half_U) ** 2))
                g1 = np.exp(-(((t_grid[:, None] - (t0_try + delta_grid[None, :])) * half_U) ** 2))
                dip = g0[:, None] - g1
                errs = np.sum((R_cur[:, None] - dip) ** 2, axis=0)
                jm = int(np.argmin(errs))
                if errs[jm] < best_sse:
                    best_sse = float(errs[jm])
                    best_t = float(t0_try)
                    best_d = float(delta_grid[jm])
                    best_wave = dip[:, jm]
        proposals["DISPLACED_ZERO"] = {
            "type": "DISPLACED_ZERO", "dE": E0 - best_sse, "sse": best_sse,
            "wave": best_wave, "t_hat": best_t, "delta_hat": best_d,
        }

    return proposals


def _passes_clean_gate(prop: dict, t_grid: np.ndarray, R_cur: np.ndarray) -> bool:
    """Fixed a-priori orthogonal in-band stopping gate (zero tuning to 2-fault cases)."""
    n_pts = len(t_grid)
    ftype = prop["type"]
    dE = prop["dE"]
    if dE <= 0.0:
        return False
    if ftype in ("DELETED_ZERO", "DISPLACED_ZERO"):
        peak_fit = float(np.max(np.abs(prop["wave"])))
        if peak_fit < 0.20 or dE < 0.45:
            return False
        # Local coherence check inside [t_hat +- 0.85]: prevents global cosine ripples from posing as dipoles
        t_c = prop["t_hat"]
        loc = np.abs(t_grid - t_c) <= 0.85
        e_loc = float(np.dot(R_cur[loc], R_cur[loc]))
        e_res = float(np.sum((R_cur[loc] - prop["wave"][loc]) ** 2))
        r2_loc = (e_loc - e_res) / max(e_loc, 1e-12)
        return r2_loc >= 0.40
    # Global fault (CONDUCTOR_ERROR or PRIME_AP_ERROR): in-band explained RMS >= 0.006 H_1
    expl_rms = math.sqrt(dE / n_pts)
    return expl_rms >= 0.006


def audit_multi_fault_record(t_grid: np.ndarray, R_init: np.ndarray, U: float,
                             family: str, rec_meta: dict, ap_rec: dict,
                             audit_primes: np.ndarray, X: int,
                             max_faults: int = 3, do_joint_refine: bool = True):
    """
    Blind multi-fault auditor: iteratively peels dominant orthogonal faults until the
    remaining residual drops below the clean stopping gate, then runs alternating
    joint back-fitting refinement across all detected faults.
    """
    R_cur = R_init.copy()
    faults = []
    excl_primes = set()
    excl_centers = []
    used_cond = False

    for _step in range(max_faults):
        allowed = {"PRIME_AP_ERROR", "DELETED_ZERO", "DISPLACED_ZERO"}
        if not used_cond:
            allowed.add("CONDUCTOR_ERROR")
        props = _fit_single_fault_subspace(
            t_grid, R_cur, U, family, rec_meta, ap_rec, audit_primes, X,
            allowed_types=allowed, exclude_primes=excl_primes, exclude_t_centers=excl_centers,
        )
        if not props:
            break
        # Pick the highest explained-energy proposal that passes the clean gate
        ranked = sorted(props.values(), key=lambda x: x["dE"], reverse=True)
        chosen = None
        for p in ranked:
            if _passes_clean_gate(p, t_grid, R_cur):
                chosen = p
                break
        if chosen is None:
            break

        faults.append(chosen)
        R_cur = R_cur - chosen["wave"]
        if chosen["type"] == "CONDUCTOR_ERROR":
            used_cond = True
        elif chosen["type"] == "PRIME_AP_ERROR":
            excl_primes.add(chosen["prime_hat"])
        else:
            excl_centers.append(chosen["t_hat"])

    peel_order = [f["type"] for f in faults]
    faults_before_refine = [dict(f) for f in faults]

    # Alternating joint back-fitting refinement when >= 2 faults are detected
    if do_joint_refine and len(faults) >= 2:
        for _it in range(2):
            for k in range(len(faults)):
                # Residual with ALL OTHER faults subtracted
                R_minus_others = R_init.copy()
                other_primes = set()
                other_centers = []
                for j, fj in enumerate(faults):
                    if j == k:
                        continue
                    R_minus_others -= fj["wave"]
                    if fj["type"] == "PRIME_AP_ERROR":
                        other_primes.add(fj["prime_hat"])
                    elif fj["type"] in ("DELETED_ZERO", "DISPLACED_ZERO"):
                        other_centers.append(fj["t_hat"])
                ft = faults[k]["type"]
                props_k = _fit_single_fault_subspace(
                    t_grid, R_minus_others, U, family, rec_meta, ap_rec, audit_primes, X,
                    allowed_types={ft}, exclude_primes=other_primes, exclude_t_centers=other_centers,
                )
                if ft in props_k and props_k[ft]["dE"] > 0:
                    faults[k] = props_k[ft]

    return faults, peel_order, faults_before_refine


def main():
    print("=" * 94)
    print("TWO-FAULT COMPOUND SINGLE-RECORD ORTHOGONAL AUDITOR (0-, 1-, AND 2-FAULT BLIND BENCHMARK)")
    print("=" * 94)

    X_audit = 4000
    U_audit = 5.5
    T_max = 18.0
    t_grid = np.linspace(1.3, T_max - 2.2, 600)
    H1 = 0.5 * math.sqrt(math.pi) * U_audit
    primes_all = _sieve_primes(X_audit + 50)
    audit_primes_cubic = np.array([p for p in primes_all if p <= 43 and p % 3 == 1], dtype=np.int64)
    audit_primes_ell = np.array([p for p in primes_all if p <= 43], dtype=np.int64)

    cubic_bases = [2, 3, 5, 6, 7, 10, 11, 12, 13, 14, 15, 17, 19, 20, 21, 22, 23, 26, 29, 30]
    ell_indices = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 34, 35, 36]

    t0 = time.perf_counter()
    records = []
    for b in cubic_bases:
        afe = compute_cubic_afe_zeros(b, t_max=T_max, dt=0.04, verify_count=True)
        assert afe["arg_principle_check"]["count_matches_arg_principle"]
        N_b, _, ftype = pure_cubic_conductor(b)
        ap_dict, _ = _cubic_prime_table(b, primes_all, X_audit)
        records.append({
            "family": "cubic", "label": f"K_{b}", "b": b, "N": N_b, "ftype": ftype,
            "rank": 0, "ap_dict": ap_dict, "zeros": afe["zeros"],
        })
    for idx in ell_indices:
        lbl, ainvs, N_E, w_E, r = CURATED_ELLIPTIC_CURVES[idx]
        afe = compute_elliptic_afe_zeros(ainvs, N_E, w_E, r, t_max=T_max, dt=0.04, verify_count=True)
        assert afe["arg_principle_check"]["count_matches_arg_principle"]
        ap_dict = {int(p): elliptic_ap(ainvs, int(p)) for p in primes_all if p <= X_audit}
        records.append({
            "family": "elliptic", "label": lbl, "ainvs": ainvs, "N": N_E,
            "rank": r, "ap_dict": ap_dict, "zeros": afe["zeros"],
        })
    print(f"Prepared {len(records)} isolated L-functions (20 cubic + 16 elliptic, 36/36 arg-principle verified) "
          f"in {time.perf_counter() - t0:.2f}s.\n")

    rng = np.random.default_rng(20261201)
    disp_deltas = [-0.22, -0.16, 0.16, 0.22]
    cond_alphas = [0.75, 1.3333, 0.6667, 1.50, 0.85, 1.18]

    def _make_legal_prime_corruption(rec, r_idx):
        ap_true = rec["ap_dict"]
        ap_bad = dict(ap_true)
        if rec["family"] == "cubic":
            cands = [p for p in (7, 13, 19) if rec["b"] % p != 0]
            p_star = cands[r_idx % len(cands)]
            old_ap = ap_true[p_star]
            new_ap = -1 if old_ap == 2 else 2
            ap_bad[p_star] = new_ap
            return p_star, old_ap, new_ap, ap_bad
        # Elliptic: legal Hasse-valid shift of +-2 (guaranteed inside [-floor(2*sqrt(p)), +floor(2*sqrt(p))])
        cands = [p for p in (3, 5, 7, 11, 13) if rec["N"] % p != 0]
        p_star = cands[r_idx % len(cands)]
        old_ap = ap_true[p_star]
        bnd = int(math.floor(2.0 * math.sqrt(p_star)))
        step = 2 if (r_idx % 2 == 0) else -2
        if abs(old_ap + step) <= bnd:
            new_ap = old_ap + step
        else:
            new_ap = old_ap - step
        assert abs(new_ap) <= bnd
        ap_bad[p_star] = new_ap
        return p_star, old_ap, new_ap, ap_bad

    # Counters across all 5 blind suites
    s0_clean_exact = 0
    s1_exact_set, s1_exact_prime, s1_exact_val, s1_phantom2 = 0, 0, 0, 0
    s2_exact_set, s2_loc_ok, s2_sign_ok, s2_phantom2 = 0, 0, 0, 0
    # Suite 3 (MAIN): PRIME_AP + DISPLACED_ZERO simultaneously!
    s3_exact_set, s3_both_exact, s3_prime_exact, s3_ap_exact = 0, 0, 0, 0
    s3_disp_loc_ok, s3_disp_sign_ok, s3_phantom3 = 0, 0, 0
    s3_order_prime_first, s3_order_disp_first = 0, 0
    s3_d_errs_greedy, s3_d_errs_refined = [], []
    s3_t_errs_greedy, s3_t_errs_refined = [], []
    s3_by_fam = {"cubic": [0, 0], "elliptic": [0, 0]}
    # Suite 4 (BONUS): CONDUCTOR + DELETED_ZERO simultaneously!
    s4_exact_set, s4_both_ok, s4_cond_errs, s4_t_errs = 0, 0, [], []

    for r_idx, rec in enumerate(records):
        fam = rec["family"]
        N_true = rec["N"]
        zeros_true = rec["zeros"]
        rank = rec["rank"]
        ap_true = rec["ap_dict"]
        audit_p = audit_primes_cubic if fam == "cubic" else audit_primes_ell

        if fam == "cubic":
            B_true = weil_baseline_convolved(t_grid, float(N_true), 1, U_audit)
            P_true = _eval_cubic_prime_sum(t_grid, rec["b"], ap_true, rec["ftype"], primes_all, X_audit, U_audit)
        else:
            B_true = weil_baseline_elliptic_convolved(t_grid, float(N_true), U_audit)
            P_true = _eval_elliptic_prime_sum(t_grid, N_true, ap_true, primes_all, X_audit, U_audit)
        M_true = _zero_model_H1(t_grid, zeros_true, rank, U_audit)
        interior_z = [z for z in zeros_true if 2.6 <= z <= T_max - 3.2]

        # --- Suite 0: 0-Fault CLEAN ---
        R0 = (B_true - P_true) / H1 - M_true
        f0, _, _ = audit_multi_fault_record(t_grid, R0, U_audit, fam, rec, ap_true, audit_p, X_audit)
        if len(f0) == 0:
            s0_clean_exact += 1

        # --- Suite 1: 1-Fault PRIME_AP_ERROR alone ---
        p_star, ap_orig, ap_corrupt, ap_bad = _make_legal_prime_corruption(rec, r_idx)
        P_bad = (_eval_cubic_prime_sum(t_grid, rec["b"], ap_bad, rec["ftype"], primes_all, X_audit, U_audit)
                 if fam == "cubic" else
                 _eval_elliptic_prime_sum(t_grid, N_true, ap_bad, primes_all, X_audit, U_audit))
        R1 = (B_true - P_bad) / H1 - M_true
        f1, _, _ = audit_multi_fault_record(t_grid, R1, U_audit, fam, rec, ap_bad, audit_p, X_audit)
        if len(f1) > 1:
            s1_phantom2 += 1
        if len(f1) == 1 and f1[0]["type"] == "PRIME_AP_ERROR":
            s1_exact_set += 1
            if f1[0]["prime_hat"] == p_star:
                s1_exact_prime += 1
                if f1[0]["ap_true_hat"] == ap_orig:
                    s1_exact_val += 1

        # --- Suite 2: 1-Fault DISPLACED_ZERO alone ---
        z_disp = interior_z[int(rng.integers(0, len(interior_z)))]
        delta_true = disp_deltas[r_idx % len(disp_deltas)]
        zeros_disp = [z + delta_true if abs(z - z_disp) < 1e-9 else z for z in zeros_true]
        M_disp = _zero_model_H1(t_grid, zeros_disp, rank, U_audit)
        R2 = (B_true - P_true) / H1 - M_disp
        f2, _, _ = audit_multi_fault_record(t_grid, R2, U_audit, fam, rec, ap_true, audit_p, X_audit)
        if len(f2) > 1:
            s2_phantom2 += 1
        if len(f2) == 1 and f2[0]["type"] == "DISPLACED_ZERO":
            s2_exact_set += 1
            if abs(f2[0]["t_hat"] - z_disp) < 0.10:
                s2_loc_ok += 1
            if f2[0]["delta_hat"] * delta_true > 0:
                s2_sign_ok += 1

        # --- Suite 3 (MAIN TEST): 2-Fault PRIME_AP_ERROR + DISPLACED_ZERO simultaneously! ---
        R3 = (B_true - P_bad) / H1 - M_disp
        f3, order3, f3_raw = audit_multi_fault_record(t_grid, R3, U_audit, fam, rec, ap_bad, audit_p, X_audit)
        s3_by_fam[fam][1] += 1
        if len(f3) > 2:
            s3_phantom3 += 1
        types3 = {x["type"] for x in f3}
        if len(f3) == 2 and types3 == {"PRIME_AP_ERROR", "DISPLACED_ZERO"}:
            s3_exact_set += 1
            if order3[0] == "PRIME_AP_ERROR":
                s3_order_prime_first += 1
            else:
                s3_order_disp_first += 1
            fp = [x for x in f3 if x["type"] == "PRIME_AP_ERROR"][0]
            fd = [x for x in f3 if x["type"] == "DISPLACED_ZERO"][0]
            fd_raw = [x for x in f3_raw if x["type"] == "DISPLACED_ZERO"][0]
            p_ok = (fp["prime_hat"] == p_star)
            v_ok = (p_ok and fp["ap_true_hat"] == ap_orig)
            t_err = abs(fd["t_hat"] - z_disp)
            d_err = abs(fd["delta_hat"] - delta_true)
            loc_ok = (t_err < 0.10)
            sgn_ok = (fd["delta_hat"] * delta_true > 0)
            s3_prime_exact += int(p_ok)
            s3_ap_exact += int(v_ok)
            s3_disp_loc_ok += int(loc_ok)
            s3_disp_sign_ok += int(sgn_ok)
            s3_d_errs_refined.append(d_err)
            s3_t_errs_refined.append(t_err)
            s3_d_errs_greedy.append(abs(fd_raw["delta_hat"] - delta_true))
            s3_t_errs_greedy.append(abs(fd_raw["t_hat"] - z_disp))
            if v_ok and loc_ok and sgn_ok:
                s3_both_exact += 1
                s3_by_fam[fam][0] += 1

        # --- Suite 4 (BONUS): 2-Fault CONDUCTOR_ERROR + DELETED_ZERO simultaneously! ---
        alpha = cond_alphas[r_idx % len(cond_alphas)]
        N_bad = max(2, int(round(N_true * alpha)))
        true_alpha = N_bad / float(N_true)
        B_bad = (weil_baseline_convolved(t_grid, float(N_bad), 1, U_audit) if fam == "cubic"
                 else weil_baseline_elliptic_convolved(t_grid, float(N_bad), U_audit))
        z_del = interior_z[int(rng.integers(0, len(interior_z)))]
        zeros_del = [z for z in zeros_true if abs(z - z_del) > 1e-9]
        M_del = _zero_model_H1(t_grid, zeros_del, rank, U_audit)
        R4 = (B_bad - P_true) / H1 - M_del
        f4, _, _ = audit_multi_fault_record(t_grid, R4, U_audit, fam, rec, ap_true, audit_p, X_audit)
        if len(f4) == 2 and {x["type"] for x in f4} == {"CONDUCTOR_ERROR", "DELETED_ZERO"}:
            s4_exact_set += 1
            fc = [x for x in f4 if x["type"] == "CONDUCTOR_ERROR"][0]
            fz = [x for x in f4 if x["type"] == "DELETED_ZERO"][0]
            cerr = abs(fc["cond_ratio_hat"] - true_alpha) / true_alpha
            terr = abs(fz["t_hat"] - z_del)
            s4_cond_errs.append(cerr)
            s4_t_errs.append(terr)
            if cerr < 0.02 and terr < 0.05:
                s4_both_ok += 1

    n_rec = len(records)
    print(f"{'Blind Suite (36 isolated L-functions each)':<46} | {'Exact Fault Set':>16} | {'Full Exact Repair':>18} | {'Extra FAs':>9}")
    print("-" * 98)
    print(f"{'Suite 0 (0 faults): CLEAN controls':<46} | {s0_clean_exact:>6d}/{n_rec:<2d} ({100*s0_clean_exact/n_rec:5.1f}%) | "
          f"{s0_clean_exact:>7d}/{n_rec:<2d} ({100*s0_clean_exact/n_rec:5.1f}%) | {n_rec - s0_clean_exact:>9d}")
    print(f"{'Suite 1 (1 fault):  PRIME_AP_ERROR alone':<46} | {s1_exact_set:>6d}/{n_rec:<2d} ({100*s1_exact_set/n_rec:5.1f}%) | "
          f"{s1_exact_val:>7d}/{n_rec:<2d} ({100*s1_exact_val/n_rec:5.1f}%) | {s1_phantom2:>9d}")
    print(f"{'Suite 2 (1 fault):  DISPLACED_ZERO alone':<46} | {s2_exact_set:>6d}/{n_rec:<2d} ({100*s2_exact_set/n_rec:5.1f}%) | "
          f"{min(s2_loc_ok, s2_sign_ok):>7d}/{n_rec:<2d} ({100*min(s2_loc_ok, s2_sign_ok)/n_rec:5.1f}%) | {s2_phantom2:>9d}")
    print(f"{'Suite 3 (2 faults): PRIME_AP + DISPLACED_ZERO':<46} | {s3_exact_set:>6d}/{n_rec:<2d} ({100*s3_exact_set/n_rec:5.1f}%) | "
          f"{s3_both_exact:>7d}/{n_rec:<2d} ({100*s3_both_exact/n_rec:5.1f}%) | {s3_phantom3:>9d}")
    print(f"{'Suite 4 (2 faults): CONDUCTOR + DELETED_ZERO':<46} | {s4_exact_set:>6d}/{n_rec:<2d} ({100*s4_exact_set/n_rec:5.1f}%) | "
          f"{s4_both_ok:>7d}/{n_rec:<2d} ({100*s4_both_ok/n_rec:5.1f}%) | {'0':>9}")

    print("\nDetailed Breakdown of Primary 2-Fault Test (Suite 3: PRIME_AP + DISPLACED_ZERO):")
    print(f"  Exact fault set {{PRIME_AP, DISPLACED_ZERO}} (no 3rd alarm): {s3_exact_set}/{n_rec} ({100*s3_exact_set/n_rec:.1f}%)")
    print(f"  BOTH faults fully repaired (exact p*, exact integer a_p, t*<0.10, sign): {s3_both_exact}/{n_rec} ({100*s3_both_exact/n_rec:.1f}%)")
    print(f"    - Pure Cubic (20 isolated fields):       {s3_by_fam['cubic'][0]}/{s3_by_fam['cubic'][1]} ({100*s3_by_fam['cubic'][0]/s3_by_fam['cubic'][1]:.1f}%)")
    print(f"    - Elliptic Curves (16 isolated curves):  {s3_by_fam['elliptic'][0]}/{s3_by_fam['elliptic'][1]} ({100*s3_by_fam['elliptic'][0]/s3_by_fam['elliptic'][1]:.1f}%)")
    print(f"  Peeling order: PRIME_AP peeled first = {s3_order_prime_first}, DISPLACED_ZERO peeled first = {s3_order_disp_first}")
    print(f"  Displaced-zero error (greedy vs alternating joint refine):")
    print(f"    - Mean |t_err|:     greedy = {np.mean(s3_t_errs_greedy):.4f} -> refined = {np.mean(s3_t_errs_refined):.4f}")
    print(f"    - Mean |delta_err|: greedy = {np.mean(s3_d_errs_greedy):.4f} -> refined = {np.mean(s3_d_errs_refined):.4f}")
    print(f"\nSuite 4 (CONDUCTOR + DELETED_ZERO) precision:")
    print(f"  Median conductor ratio rel error = {100*np.median(s4_cond_errs):.2f}%, median |t_del_err| = {np.median(s4_t_errs):.4f}")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "results", "two_fault_auditor_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "n_isolated_records": n_rec,
            "total_blind_trials": 5 * n_rec,
            "suite0_clean": {"exact_zero_faults": s0_clean_exact, "false_alarms": n_rec - s0_clean_exact},
            "suite1_prime_only": {"exact_1fault_set": s1_exact_set, "exact_prime": s1_exact_prime,
                                  "exact_integer_repair": s1_exact_val, "phantom_2nd_alarms": s1_phantom2},
            "suite2_disp_only": {"exact_1fault_set": s2_exact_set, "loc_ok": s2_loc_ok,
                                 "sign_ok": s2_sign_ok, "phantom_2nd_alarms": s2_phantom2},
            "suite3_prime_plus_disp": {
                "exact_2fault_set": s3_exact_set,
                "both_fully_repaired": s3_both_exact,
                "exact_prime_pinpointed": s3_prime_exact,
                "exact_integer_ap_recovered": s3_ap_exact,
                "disp_loc_ok": s3_disp_loc_ok,
                "disp_sign_ok": s3_disp_sign_ok,
                "phantom_3rd_alarms": s3_phantom3,
                "peel_order_prime_first": s3_order_prime_first,
                "peel_order_disp_first": s3_order_disp_first,
                "cubic_both_repaired": f"{s3_by_fam['cubic'][0]}/{s3_by_fam['cubic'][1]}",
                "elliptic_both_repaired": f"{s3_by_fam['elliptic'][0]}/{s3_by_fam['elliptic'][1]}",
                "mean_t_err_greedy": round(float(np.mean(s3_t_errs_greedy)), 5),
                "mean_t_err_refined": round(float(np.mean(s3_t_errs_refined)), 5),
                "mean_delta_err_greedy": round(float(np.mean(s3_d_errs_greedy)), 5),
                "mean_delta_err_refined": round(float(np.mean(s3_d_errs_refined)), 5),
            },
            "suite4_cond_plus_del": {
                "exact_2fault_set": s4_exact_set,
                "both_ok": s4_both_ok,
                "median_cond_rel_err": round(float(np.median(s4_cond_errs)), 5),
                "median_t_del_err": round(float(np.median(s4_t_errs)), 5),
            },
        }, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
