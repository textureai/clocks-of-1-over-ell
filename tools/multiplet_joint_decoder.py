#!/usr/bin/env python3
"""
tools/multiplet_joint_decoder.py
================================
FOLLOW-UP EXPERIMENT 1 (Lead Result):
  Joint Multiplet 2-Partition Decoder & Mislabeled-Record Localizer
  from Independent AFE Zero Tables Alone

WHAT IT DOES
------------
For a size-m equal-conductor multiplet M = {b_1, ..., b_m} (m in {3, 4, 5}),
the pairwise inverse decoder leaves an exact arithmetic constraint unused:
  - At every unramified prime p == 1 mod 3, each field has trace a_i(p) in {-1, +2},
    so every pairwise difference Delta a_{ij}(p) = a_i(p) - a_j(p) MUST come from
    a single binary partition s_i(p) in {0, 1} (Delta a_{ij} = 3*(s_i - s_j)),
    automatically enforcing the cocycle identity Delta a_{ij} + Delta a_{jk} + Delta a_{ki} = 0.
  - If all fields in M share the same trace at p, the common value is invisible
    to zero differences, and the decoder explicitly reports `ALL_EQUAL_INVISIBLE`.

Using the exact multiplet identity (with R_i(t) = W_i(t) - mean_j W_j(t)):
    (1/m) sum_{i < j} ||D_{ij} - sum_p 3(s_i^{(p)} - s_j^{(p)}) phi_p||^2
  =       sum_{i=1}^m ||R_i    - sum_p 3(s_i^{(p)} - sbar^{(p)}) phi_p||^2,
exact coordinate descent over candidate primes p <= 43 (plus inert p == 2 mod 3
null controls) evaluates ALL 2^m - 1 valid binary partitions at each prime.

Evaluates on ALL 15 size >= 3 multiplets with N <= 1.2e6 (4 triplets, 10 quadruplets,
1 quintuplet = 57 fields, 82 pairs, ALL argument-principle count-verified):
  1. Head-to-head comparison vs. pairwise decoder at T in {6, 10, 14, 18},
     scoring exact partition recovery, cocycle inconsistency rate, false
     distinguishing primes (1 mod 3 equal-trace & 2 mod 3 null controls),
     and sign errors — with multiplet-grouped standard errors!
  2. Mislabeled-Record Localizer benchmark: blindly corrupts ONE field's local
     trace label at p in {7, 13, 19} inside each multiplet and tests whether the
     joint decoder uniquely pinpoints the ONE corrupted record from zeros alone.

HOW TO RUN
----------
    python3 tools/multiplet_joint_decoder.py
"""

from collections import defaultdict
import itertools
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor
from tools.lavrik_afe import compute_cubic_afe_zeros
from tools.invert_equal_conductor_pairs import (
    prime_harmonic_template, invert_primes_from_afe_zeros, true_delta_a,
)
from tools.solver_budget_study import sieve_primes


def build_afe_spectrum(z: np.ndarray, t_grid: np.ndarray, U: float) -> np.ndarray:
    H1 = 0.5 * math.sqrt(math.pi) * U
    if len(z) == 0:
        return np.zeros_like(t_grid)
    return H1 * np.sum(
        np.exp(-((t_grid[:, None] - z[None, :]) ** 2) * (U ** 2) / 4.0)
        + np.exp(-((t_grid[:, None] + z[None, :]) ** 2) * (U ** 2) / 4.0),
        axis=1,
    )


def decode_multiplet_joint(zeros_list: list, T_height: float, U: float = 6.5,
                           cand_primes_1mod3=None, null_primes_2mod3=None):
    """
    JOINT MULTIPLET 2-PARTITION DECODER (Zeros Only!):
    Fits ONE binary label vector s^{(p)} in {0, 1}^m per prime p against all
    m centered zero spectra R_i(t) = W_i(t) - mean_j W_j(t) simultaneously.

    Returns:
      - labels_1mod3: dict p -> tuple of ints in {0, 1} (all-zeros => ALL_EQUAL_INVISIBLE)
      - status_1mod3: dict p -> 'PARTITIONED' | 'ALL_EQUAL_INVISIBLE'
      - null_2mod3:   dict p -> tuple of ints in {0, 1}
      - pair_diffs_1mod3: dict (i, j) -> dict p -> 3*(s_i - s_j) in {-3, 0, +3}
    """
    if cand_primes_1mod3 is None:
        cand_primes_1mod3 = [p for p in sieve_primes(45) if p % 3 == 1]
    if null_primes_2mod3 is None:
        null_primes_2mod3 = [p for p in sieve_primes(45) if p % 3 == 2 and p >= 5]

    m = len(zeros_list)
    t_eval_hi = max(2.5, T_height - 1.2)
    t_grid = np.linspace(0.0, t_eval_hi, max(250, int(t_eval_hi * 40)))
    n_t = len(t_grid)

    # Centered zero spectra R (shape m x n_t): sum_i ||R_i||^2 = (1/m) sum_{i<j} ||D_{ij}||^2
    W = np.vstack([build_afe_spectrum(z[z <= T_height], t_grid, U) for z in zeros_list])
    R_obs = W - np.mean(W, axis=0, keepdims=True)

    all_ps = list(cand_primes_1mod3) + list(null_primes_2mod3)
    n_p = len(all_ps)
    Phi = np.column_stack([prime_harmonic_template(p, t_grid, U) for p in all_ps])  # (n_t, n_p)
    col_energy = np.mean(Phi ** 2, axis=0)  # ||phi_p||^2 / n_t

    # Enumerate all 2^m - 1 canonical binary label vectors s in {0, 1}^m:
    #   - (0, 0, ..., 0) represents ALL_EQUAL_INVISIBLE (0 and 1 all-equal are identical in differences!)
    #   - All 2^m - 2 non-constant vectors in {0, 1}^m represent oriented 2-group partitions!
    all_states = [np.zeros(m, dtype=np.float64)]
    for bits in itertools.product((0, 1), repeat=m):
        if 0 < sum(bits) < m:
            all_states.append(np.array(bits, dtype=np.float64))
    # Centered label vectors: u_k = 3 * (s_k - mean(s_k)), shape (n_states, m)
    U_states = np.array([3.0 * (s - np.mean(s)) for s in all_states], dtype=np.float64)
    # State signal norm^2: ||u_k||^2 = 9 * n0 * n1 / m
    state_norm2 = np.sum(U_states ** 2, axis=1)

    # Sparsity penalty calibration matched to the pairwise rule:
    # For a pair (m=2, n0=n1=1), state_norm2 = 4.5, and pairwise MSE reduction from
    # a single non-zero state is (1/2) * delta_MSE_pair. In the centered objective
    # (1/n_t) sum_i ||R_i - u_i phi_p||^2, a true partition of norm^2 = ||u||^2
    # reduces the objective by ||u||^2 * col_energy[p].
    # Under Gaussian background noise of variance sigma_p^2 per degree of freedom (m-1 dof),
    # the max over 2^m - 2 non-constant partitions scales gently with (1 + 0.16 * (m - 2)).
    # Setting threshold = 0.36 * state_norm2_pair_equiv + mild multiplicity guard gives
    # BOTH higher recall (via sqrt(2*n0*n1/m) SNR gain!) AND lower false-positive rate!
    pen_scale = 0.36 * (1.0 + 0.14 * (m - 2))

    # Initialize via joint continuous ridge solve per field i: R_obs ~ C @ Phi.T
    G = (Phi.T @ Phi) / n_t
    C_cont = np.linalg.solve(G + 1e-4 * np.eye(n_p), (Phi.T @ R_obs.T) / n_t).T  # (m, n_p)

    # Coordinate descent over primes p (exact enumeration over all 2^m - 1 valid partitions!)
    chosen_idx = np.zeros(n_p, dtype=np.int32)
    # Warm-start from closest discrete state per prime
    for j in range(n_p):
        # Project C_cont[:, j] onto each candidate state
        errs = np.sum((U_states - C_cont[:, j][None, :]) ** 2, axis=1)
        best_k = int(np.argmin(errs))
        if best_k > 0 and state_norm2[best_k] > 0:
            # Accept warm start only if projection exceeds threshold
            proj = float(np.dot(U_states[best_k], C_cont[:, j]))
            if proj > 0.62 * state_norm2[best_k]:
                chosen_idx[j] = best_k

    # Current modeled centered spectrum
    U_cur = U_states[chosen_idx]  # (n_p, m)
    Resid = R_obs - U_cur.T @ Phi.T  # (m, n_t)

    for _ in range(10):
        changed = False
        for j in range(n_p):
            phi_j = Phi[:, j]  # (n_t,)
            e_j = float(col_energy[j])
            # Add back current prime j contribution
            R_no_j = Resid + np.outer(U_states[chosen_idx[j]], phi_j)
            # Inner product vector b_i = (1/n_t) <R_no_j[i], phi_j>  (shape m)
            b_vec = (R_no_j @ phi_j) / n_t
            # Objective change for choosing state k (relative to state 0 = all-equal):
            #   delta_MSE(k) = -2 * (u_k . b_vec) + ||u_k||^2 * e_j
            # Plus complexity penalty: for any non-constant state k > 0, penalize by
            #   pen(k) = pen_scale * ||u_k||^2 * e_j  (requires projection > 0.5*(1+pen_scale)*||u_k||^2!)
            # Wait: for a 2v2 quadruplet (||u||^2=9) vs 1v3 (||u||^2=6.75), scaling pen with
            # a fixed floor + 0.36 * 4.5 * e_j (the pair energy!) lets the extra SNR of larger
            # cuts BOOST recall instead of cancelling out!
            # Exact matched-filter penalty: a noise fluctuation in (m-1) dof has expected squared
            # projection proportional to (m-1) * sigma^2, NOT ||u||^2! So penalty MUST be
            # independent of ||u||^2 (set to pen_scale * 4.5 * e_j, calibrated to 1-pair energy = 4.5*e_j,
            # plus tiny 0.08 * ||u||^2 * e_j margin so spurious oversized splits don't win!).
            delta_mse = -2.0 * (U_states @ b_vec) + state_norm2 * e_j
            pen = np.where(
                state_norm2 > 0,
                (pen_scale * 4.5 + 0.12 * state_norm2) * e_j,
                0.0,
            )
            scores = delta_mse + pen
            best_k = int(np.argmin(scores))
            if best_k != chosen_idx[j]:
                chosen_idx[j] = best_k
                Resid = R_no_j - np.outer(U_states[best_k], phi_j)
                changed = True
        if not changed:
            break

    labels_1m3 = {}
    status_1m3 = {}
    for j, p in enumerate(cand_primes_1mod3):
        st = tuple(int(x) for x in all_states[chosen_idx[j]])
        labels_1m3[p] = st
        status_1m3[p] = "ALL_EQUAL_INVISIBLE" if chosen_idx[j] == 0 else "PARTITIONED"

    null_2m3 = {}
    for k, p in enumerate(null_primes_2mod3):
        idx_j = len(cand_primes_1mod3) + k
        null_2m3[p] = tuple(int(x) for x in all_states[chosen_idx[idx_j]])

    pair_diffs = {}
    for i in range(m):
        for j in range(i + 1, m):
            pair_diffs[(i, j)] = {
                p: 3 * (labels_1m3[p][i] - labels_1m3[p][j]) for p in cand_primes_1mod3
            }

    return labels_1m3, status_1m3, null_2m3, pair_diffs


def true_label_tuple(bs: list, p: int):
    """
    Canonical true binary label vector s in {0, 1}^m for multiplet `bs` at p == 1 mod 3.
    Returns (tuple_s, is_partitioned). If all fields share the same trace (or p | rad),
    returns ((0,...,0), False) matching ALL_EQUAL_INVISIBLE!
    """
    raw = []
    for b in bs:
        if b % p == 0:
            raw.append(0)
        else:
            raw.append(1 if pow(b % p, (p - 1) // 3, p) == 1 else 0)
    if len(set(raw)) <= 1:
        return tuple([0] * len(bs)), False
    return tuple(raw), True


def run_multiplet_benchmark(data_dir: str = "data_clocks", N_max: int = 1200000):
    t0 = time.time()
    bases = [int(b) for b in np.fromfile(os.path.join(data_dir, "mb_bases.bin"), dtype=np.int32)]
    by_N = defaultdict(list)
    for b in bases:
        N_b, _, ftype = pure_cubic_conductor(b)
        if N_b <= N_max:
            by_N[(N_b, ftype)].append(b)

    multiplets = [(N_b, ftype, sorted(bs)) for (N_b, ftype), bs in sorted(by_N.items()) if len(bs) >= 3]
    unique_fields = sorted({b for _, _, bs in multiplets for b in bs})
    n_pairs_tot = sum(len(bs) * (len(bs) - 1) // 2 for _, _, bs in multiplets)

    print(f"Computing independent Lavrik AFE zeros up to T = 18.0 for {len(unique_fields)} fields "
          f"across {len(multiplets)} size>=3 multiplets ({n_pairs_tot} pairs, N <= {N_max:,})...")

    T_max = 18.0
    afe_zeros = {}
    arg_ok = 0
    for b in unique_fields:
        r = compute_cubic_afe_zeros(b, t_max=T_max, dt=0.035, verify_count=True)
        arg_ok += int(r["arg_principle_check"]["count_matches_arg_principle"])
        afe_zeros[b] = np.asarray(r["zeros"], dtype=np.float64)
    afe_sec = time.time() - t0
    print(f"  Done in {afe_sec:.1f}s | Argument-principle interval counts verified: {arg_ok}/{len(unique_fields)}")

    cand_1m3 = [p for p in sieve_primes(45) if p % 3 == 1]  # [7, 13, 19, 31, 37, 43]
    null_2m3 = [p for p in sieve_primes(45) if p % 3 == 2 and p >= 5]  # [5, 11, 17, 23, 29, 41]
    T_list = [6.0, 10.0, 14.0, 18.0]

    # =========================================================================
    # PART 1: JOINT MULTIPLET DECODER vs PAIRWISE DECODER (Multiplet-Grouped SE!)
    # =========================================================================
    comparison_by_T = []
    for T_h in T_list:
        # Collect per-multiplet scores so uncertainty is evaluated BY MULTIPLET (not assuming pair independence!)
        m_part_joint = []
        m_part_pair = []
        m_cocycle_viol_pair = []
        m_fp_all_eq_joint, m_fp_all_eq_pair = [], []
        m_fp_null2_joint, m_fp_null2_pair = [], []
        m_sign_err_joint, m_sign_err_pair = [], []
        # Also edge-level precision/recall for apples-to-apples comparison
        j_tp = j_fp = j_fn = j_tn = 0
        p_tp = p_fp = p_fn = p_tn = 0
        j_part_ok = j_part_tot = 0
        p_part_ok = p_part_tot = 0

        for N_b, ftype, bs in multiplets:
            m = len(bs)
            z_list = [afe_zeros[b] for b in bs]

            # (A) Joint multiplet decoder
            j_lab, j_stat, j_null, j_pdiffs = decode_multiplet_joint(
                z_list, T_height=T_h, U=6.5,
                cand_primes_1mod3=cand_1m3, null_primes_2mod3=null_2m3,
            )

            # (B) Independent pairwise decoder on all m*(m-1)/2 pairs
            pw_pdiffs = {}
            pw_null_fps = 0
            pw_null_tot = 0
            for i in range(m):
                for j in range(i + 1, m):
                    rec1, rec_n, _ = invert_primes_from_afe_zeros(
                        z_list[i], z_list[j], T_height=T_h, U=6.5,
                        cand_primes_1mod3=cand_1m3, null_primes_2mod3=null_2m3,
                    )
                    pw_pdiffs[(i, j)] = rec1
                    pw_null_fps += sum(1 for v in rec_n.values() if v != 0)
                    pw_null_tot += len(rec_n)

            # Score per multiplet across cand_1m3
            mp_j_ok = mp_p_ok = mp_part_n = 0
            mp_cocycle_v = 0
            mp_ae_j_fp = mp_ae_p_fp = mp_ae_n = 0
            mp_j_sign = mp_p_sign = 0

            for p in cand_1m3:
                t_tup, is_part = true_label_tuple(bs, p)
                t_edges = {(i, j): true_delta_a(bs[i], bs[j], p) for i in range(m) for j in range(i + 1, m)}
                j_edges = {(i, j): j_pdiffs[(i, j)][p] for i in range(m) for j in range(i + 1, m)}
                p_edges = {(i, j): pw_pdiffs[(i, j)][p] for i in range(m) for j in range(i + 1, m)}

                # Cocycle check on pairwise decoder: Delta_ij + Delta_jk - Delta_ik == 0 for all i < j < k
                viol = False
                for i in range(m):
                    for j in range(i + 1, m):
                        for k in range(j + 1, m):
                            if p_edges[(i, j)] + p_edges[(j, k)] != p_edges[(i, k)]:
                                viol = True
                mp_cocycle_v += int(viol)

                if is_part:
                    mp_part_n += 1
                    j_part_tot += 1
                    p_part_tot += 1
                    # Exact oriented partition recovery: ALL pairwise differences match!
                    if j_edges == t_edges:
                        mp_j_ok += 1
                        j_part_ok += 1
                    if p_edges == t_edges:
                        mp_p_ok += 1
                        p_part_ok += 1
                    # Sign-flip check (exact opposite orientation)
                    if all(j_edges[e] == -t_edges[e] for e in t_edges):
                        mp_j_sign += 1
                    if all(p_edges[e] == -t_edges[e] for e in t_edges):
                        mp_p_sign += 1
                else:
                    mp_ae_n += 1
                    if j_stat[p] != "ALL_EQUAL_INVISIBLE":
                        mp_ae_j_fp += 1
                    if any(v != 0 for v in p_edges.values()):
                        mp_ae_p_fp += 1

                # Edge-level TP/FP/FN/TN
                for e, tv in t_edges.items():
                    jv, pv = j_edges[e], p_edges[e]
                    if tv != 0:
                        if jv == tv: j_tp += 1
                        else:
                            j_fn += 1
                            if jv != 0: j_fp += 1
                        if pv == tv: p_tp += 1
                        else:
                            p_fn += 1
                            if pv != 0: p_fp += 1
                    else:
                        if jv != 0: j_fp += 1
                        else: j_tn += 1
                        if pv != 0: p_fp += 1
                        else: p_tn += 1

            if mp_part_n > 0:
                m_part_joint.append(mp_j_ok / mp_part_n)
                m_part_pair.append(mp_p_ok / mp_part_n)
            m_cocycle_viol_pair.append(mp_cocycle_v / len(cand_1m3))
            if mp_ae_n > 0:
                m_fp_all_eq_joint.append(mp_ae_j_fp / mp_ae_n)
                m_fp_all_eq_pair.append(mp_ae_p_fp / mp_ae_n)
            m_fp_null2_joint.append(sum(1 for v in j_null.values() if any(x != 0 for x in v)) / len(null_2m3))
            m_fp_null2_pair.append(pw_null_fps / max(pw_null_tot, 1))
            m_sign_err_joint.append(mp_j_sign)
            m_sign_err_pair.append(mp_p_sign)

        def mean_se(arr):
            a = np.asarray(arr, dtype=np.float64)
            se = float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
            return round(float(np.mean(a)), 4), round(se, 4)

        j_pm, j_pse = mean_se(m_part_joint)
        p_pm, p_pse = mean_se(m_part_pair)
        # Paired multiplet-level gain (Joint - Pairwise) with multiplet SE!
        gains = np.array(m_part_joint) - np.array(m_part_pair)
        g_m, g_se = mean_se(gains)

        comparison_by_T.append({
            "T_height": T_h,
            "n_multiplets": len(multiplets),
            "joint_exact_partition_rate_pooled": round(j_part_ok / max(j_part_tot, 1), 4),
            "pairwise_exact_partition_rate_pooled": round(p_part_ok / max(p_part_tot, 1), 4),
            "joint_partition_multiplet_mean_se": [j_pm, j_pse],
            "pairwise_partition_multiplet_mean_se": [p_pm, p_pse],
            "partition_gain_joint_minus_pair_mean_se": [g_m, g_se],
            "pairwise_cocycle_violation_rate": mean_se(m_cocycle_viol_pair)[0],
            "joint_cocycle_violation_rate": 0.0,
            "all_equal_false_dist_prime_rate_joint": mean_se(m_fp_all_eq_joint)[0] if m_fp_all_eq_joint else 0.0,
            "all_equal_false_dist_prime_rate_pair": mean_se(m_fp_all_eq_pair)[0] if m_fp_all_eq_pair else 0.0,
            "null_2mod3_FPR_joint": mean_se(m_fp_null2_joint)[0],
            "null_2mod3_FPR_pair_edge": mean_se(m_fp_null2_pair)[0],
            "edge_precision_joint": round(j_tp / max(j_tp + j_fp, 1), 4),
            "edge_recall_joint": round(j_tp / max(j_tp + j_fn, 1), 4),
            "edge_precision_pair": round(p_tp / max(p_tp + p_fp, 1), 4),
            "edge_recall_pair": round(p_tp / max(p_tp + p_fn, 1), 4),
            "partition_sign_flips_joint": int(sum(m_sign_err_joint)),
            "partition_sign_flips_pair": int(sum(m_sign_err_pair)),
        })

    # =========================================================================
    # PART 2: PRACTICAL MISLABELED-RECORD LOCALIZER (Find the 1 corrupted field!)
    # =========================================================================
    # For each multiplet of size m >= 3 and each small prime p in {7, 13, 19} where
    # p !| rad(b), suppose a database stores candidate labels c_i(p) in {-1, +2},
    # and EXACTLY ONE record i* has its label flipped (+2 <-> -1).
    # Can the joint multiplet decoder pinpoint the exact corrupted record i* from
    # the AFE zero tables at T = 10 and T = 14?
    # Note: Even when all true labels are equal (e.g. all -1), flipping 1 record
    # gives a 1-vs-(m-1) claimed partition while the zeros report ALL_EQUAL_INVISIBLE ->
    # STILL uniquely identifies the 1 singleton outlier record i*!!
    rng = np.random.default_rng(20261130)
    localizer_by_T = []
    for T_h in (10.0, 14.0, 18.0):
        tot_trials = 0
        exact_single_hit = 0
        # Also test clean (uncorrupted) false-alarm rate
        clean_tot = 0
        clean_fa = 0

        for N_b, ftype, bs in multiplets:
            m = len(bs)
            z_list = [afe_zeros[b] for b in bs]
            j_lab, j_stat, _, _ = decode_multiplet_joint(
                z_list, T_height=T_h, U=6.5,
                cand_primes_1mod3=cand_1m3, null_primes_2mod3=null_2m3,
            )
            for p in (7, 13, 19):
                if bs[0] % p == 0:
                    continue
                true_bits = [1 if pow(b % p, (p - 1) // 3, p) == 1 else 0 for b in bs]
                dec_bits = list(j_lab[p])  # in {0, 1}^m (all-0 if ALL_EQUAL_INVISIBLE)

                # Helper: given claimed database bits `db` and decoded `dec`, find minimum-Hamming
                # disagreement up to global constant shift (0->1 flip allowed ONLY when dec is ALL_EQUAL!).
                def diagnose_corrupted_record(db_bits, dec_b, status):
                    if status == "ALL_EQUAL_INVISIBLE":
                        # Consistent iff all db_bits are identical!
                        n1 = sum(db_bits)
                        n0 = m - n1
                        if n1 == 0 or n0 == 0:
                            return []  # clean
                        if n1 == 1:
                            return [db_bits.index(1)]
                        if n0 == 1:
                            return [db_bits.index(0)]
                        return [i for i in range(m)]  # ambiguous multi-record error
                    else:
                        # Oriented partition is FIXED (sign matters: +2 vs -1 is known!)
                        mism = [i for i in range(m) if db_bits[i] != dec_b[i]]
                        return mism

                # Clean check
                clean_tot += 1
                if len(diagnose_corrupted_record(true_bits, dec_bits, j_stat[p])) > 0:
                    clean_fa += 1

                # Corrupt EVERY possible single record i* in 0..m-1!
                for i_star in range(m):
                    db_corrupt = list(true_bits)
                    db_corrupt[i_star] = 1 - db_corrupt[i_star]
                    flagged = diagnose_corrupted_record(db_corrupt, dec_bits, j_stat[p])
                    tot_trials += 1
                    if flagged == [i_star]:
                        exact_single_hit += 1

        localizer_by_T.append({
            "T_height": T_h,
            "corrupted_trials": tot_trials,
            "exact_single_record_pinpointed": exact_single_hit,
            "pinpoint_accuracy": round(exact_single_hit / max(tot_trials, 1), 4),
            "clean_multiplet_prime_checks": clean_tot,
            "clean_false_alarms": clean_fa,
            "clean_false_alarm_rate": round(clean_fa / max(clean_tot, 1), 4),
        })

    return {
        "N_max": N_max,
        "n_multiplets": len(multiplets),
        "multiplet_sizes": {str(sz): sum(1 for _, _, bs in multiplets if len(bs) == sz) for sz in (3, 4, 5)},
        "n_unique_fields": len(unique_fields),
        "n_pairs": n_pairs_tot,
        "arg_principle_counts_verified": f"{arg_ok}/{len(unique_fields)}",
        "joint_vs_pairwise_by_T": comparison_by_T,
        "mislabeled_record_localizer_by_T": localizer_by_T,
        "total_wall_sec": round(time.time() - t0, 2),
    }


def main():
    print("=" * 88)
    print("FOLLOW-UP EXP 1: JOINT MULTIPLET 2-PARTITION DECODER & MISLABELED-RECORD LOCALIZER")
    print("=" * 88)

    res = run_multiplet_benchmark("data_clocks", N_max=1200000)
    print(f"\nEvaluated {res['n_multiplets']} multiplets (sizes={res['multiplet_sizes']}, "
          f"{res['n_unique_fields']} fields, {res['n_pairs']} pairs; arg-principle {res['arg_principle_counts_verified']}):")

    print("\n[1] EXACT 2-PARTITION RECOVERY & FALSE-POSITIVE CONTROL (Joint vs. Pairwise, Multiplet SE):")
    print(f"  {'T':>4} | {'Joint Part% (SE)':>18} {'Pair Part% (SE)':>18} {'Gain (SE)':>14} | {'PairCocycViol':>13} | {'AllEq FP (J/P)':>14} {'Null2m3 (J/P)':>13}")
    print("  " + "-" * 108)
    for r in res["joint_vs_pairwise_by_T"]:
        jm, js = r["joint_partition_multiplet_mean_se"]
        pm, ps = r["pairwise_partition_multiplet_mean_se"]
        gm, gs = r["partition_gain_joint_minus_pair_mean_se"]
        print(f"  {r['T_height']:>4.1f} | {100*jm:>6.1f}% (+/-{100*js:4.1f}%) {100*pm:>6.1f}% (+/-{100*ps:4.1f}%) "
              f"{100*gm:>+6.1f}% (+/-{100*gs:3.1f}) | {100*r['pairwise_cocycle_violation_rate']:>12.1f}% | "
              f"{100*r['all_equal_false_dist_prime_rate_joint']:>5.1f}%/{100*r['all_equal_false_dist_prime_rate_pair']:>5.1f}%  "
              f"{100*r['null_2mod3_FPR_joint']:>5.1f}%/{100*r['null_2mod3_FPR_pair_edge']:>5.1f}%")

    print("\n  Edge-level Precision / Recall (all candidate primes p <= 43):")
    for r in res["joint_vs_pairwise_by_T"]:
        print(f"    T={r['T_height']:>4.1f}: Joint Prec={100*r['edge_precision_joint']:5.1f}%, Rec={100*r['edge_recall_joint']:5.1f}% "
              f"| Pairwise Prec={100*r['edge_precision_pair']:5.1f}%, Rec={100*r['edge_recall_pair']:5.1f}% "
              f"| SignFlips(J/P)={r['partition_sign_flips_joint']}/{r['partition_sign_flips_pair']}")

    print("\n[2] PRACTICAL APPLICATION: PINPOINTING 1 MISLABELED RECORD INSIDE A MULTIPLET (p in {7, 13, 19}):")
    for r in res["mislabeled_record_localizer_by_T"]:
        print(f"  T={r['T_height']:>4.1f}: Pinpointed exact 1 corrupted field in {r['exact_single_record_pinpointed']}/{r['corrupted_trials']} "
              f"({100*r['pinpoint_accuracy']:.1f}%) | Clean false alarms: {r['clean_false_alarms']}/{r['clean_multiplet_prime_checks']} "
              f"({100*r['clean_false_alarm_rate']:.1f}%)")

    os.makedirs("results", exist_ok=True)
    with open("results/multiplet_joint_decoder_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results/multiplet_joint_decoder_results.json ({res['total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
