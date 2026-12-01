#!/usr/bin/env python3
"""
tools/adaptive_afe_zero_finder.py
=================================
Thread A (Algorithmic Application 1): Explicit-Formula-Guided Adaptive AFE Zero-Finder.

Compares four solvers head-to-head on the EXACT same Lavrik AFE Z(t) evaluator,
all required to achieve 100% argument-principle-certified completeness on (0, T]:

  1. Uniform Dense Grid (baseline):
     Fixed dt = 0.04 + local-extremum subdivision (matching tools/lavrik_afe.py)
     + fallback halving if any zero is still missed.

  2. Coarse Grid + Smart Blind Bisection (strong non-EF baseline):
     Starts at coarse step dt_0 = 0.50 / rho_bar (reusing already-evaluated points
     whenever bisecting intervals globally) until N_found == N_arg.

  3. Coarse Grid + Explicit-Formula Residual Radar Repair:
     Starts at the exact same coarse step dt_0 = 0.50 / rho_bar. Whenever
     N_found < N_arg, evaluates the cheap explicit-formula residual
     R(t) = W_U(t) - M_found(t) (primes p <= X_radar) to pinpoint each missed
     close pair t* and runs tiny local micro-grids ONLY on [t* - eps, t* + eps].

  4. Explicit-Formula Valley-Sampling + Residual Radar (information-theoretic bracket):
     Computes W_U(t) upfront once (sub-millisecond) and places initial Z(t) samples
     at the local VALLEYS of W_U(t) (inter-zero gap midpoints) plus extra probes inside
     tall/wide peaks (> 1.35 H_1, predicted close pairs), then repairs any remaining
     argument-principle deficit via Residual Radar.

Every Z(t) evaluation (scan + repair + Brent root refinement) and total wall-clock
time (explicit-formula overhead INCLUDED) are metered identically across all 4 solvers.
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as scipy_gamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.core_spectra import pure_cubic_conductor, rvm_count_artin, weil_baseline_convolved
from tools.lavrik_afe import _prepare_afe_arrays, upper_gammainc_vec, argument_principle_zero_count


def _sieve_primes(limit: int) -> np.ndarray:
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0].astype(np.int64)


def build_cubic_ef_spectrum(b: int, t_grid: np.ndarray, X: int = 1200, U: float = 5.0,
                            primes_cache=None):
    """
    Fast direct evaluation of the Gaussian-tapered explicit-formula zero density
    W_U(t) on t_grid using only primes p <= X (plus p^2, p^3 <= X), normalized so
    each isolated zero contributes H_1 = (sqrt(pi)/2) * U at its center.
    """
    N_b, _, ftype = pure_cubic_conductor(b)
    primes = primes_cache if primes_cache is not None else _sieve_primes(X)
    primes = primes[primes <= X]

    # Build prime-power u_k = m*log(p) and weights w_k = (c_Lambda(p^m) * log(p) / p^{m/2}) * exp(-(u_k/U)^2)
    u_list = []
    w_list = []
    inv_U2 = 1.0 / (U * U)
    for p_np in primes:
        p = int(p_np)
        lp = math.log(p)
        if b % p == 0:
            continue
        elif p == 3:
            if ftype == 1:
                # L_3 = (1 - 3^{-s})^{-1} -> Lambda(3^m) = +1 * log 3
                pm = p
                m = 1
                while pm <= X:
                    u = m * lp
                    w = (lp / math.sqrt(pm)) * math.exp(-u * u * inv_U2)
                    u_list.append(u)
                    w_list.append(w)
                    pm *= p
                    m += 1
        elif p % 3 == 2:
            # L_p = (1 - p^{-2s})^{-1} -> Lambda(p^m) = 2*log(p) for even m, 0 for odd m
            pm = p * p
            m = 2
            while pm <= X:
                u = m * lp
                w = (2.0 * lp / math.sqrt(pm)) * math.exp(-u * u * inv_U2)
                u_list.append(u)
                w_list.append(w)
                pm *= p * p
                m += 2
        else:
            # p == 1 mod 3
            is_cube = (pow(b % p, (p - 1) // 3, p) == 1)
            pm = p
            m = 1
            while pm <= X:
                u = m * lp
                if is_cube:
                    tr = 2.0
                else:
                    # roots are omega, omega^2 -> omega^m + omega^{-m} = 2 if 3|m else -1
                    tr = 2.0 if (m % 3 == 0) else -1.0
                w = (tr * lp / math.sqrt(pm)) * math.exp(-u * u * inv_U2)
                u_list.append(u)
                w_list.append(w)
                pm *= p
                m += 1

    u_arr = np.array(u_list, dtype=np.float64)
    w_arr = np.array(w_list, dtype=np.float64)

    # W_U(t) = (sqrt(pi)/2)*U * sum_gamma [exp(-((t-gamma)*U/2)^2) + exp(-((t+gamma)*U/2)^2)]
    #        = B_U(t) - sum_k w_k * cos(t * u_k)  (wait: check normalization!
    # In core_spectra: B_U(t) = 0.5*log N - log(2pi) + Re psi_U(1/2+it), and
    # sum_gamma (sqrt(pi)*U/2) * exp(-((t-gamma)U/2)^2) = B_U(t) - Re sum_{p^m} (tr log p / p^{m/2}) exp(-(u/U)^2) e^{-i t u}
    # Let's verify: integral of (sqrt(pi)*U/2) exp(-(x U/2)^2) dx = pi, and integral of B_U(t)/pi dt = N_RvM(T). Exact!
    B_U = weil_baseline_convolved(t_grid, float(N_b), 1, U)
    if len(u_arr) > 0:
        prime_sum = np.cos(np.outer(t_grid, u_arr)) @ w_arr
    else:
        prime_sum = np.zeros_like(t_grid)
    return B_U - prime_sum


def model_zeros_gaussian(t_grid: np.ndarray, zeros: list, U: float) -> np.ndarray:
    """Exact Gaussian zero-density model M_found(t) including negative mirror zeros -gamma."""
    H1 = 0.5 * math.sqrt(math.pi) * U
    if not zeros:
        return np.zeros_like(t_grid)
    z = np.asarray(zeros, dtype=np.float64)
    # Include both +gamma and -gamma (mirror symmetry across t = 0)
    z_all = np.concatenate([z, -z])
    diff = (t_grid[:, None] - z_all[None, :]) * (0.5 * U)
    return H1 * np.sum(np.exp(-(diff * diff)), axis=1)


class MeteredAFE:
    """Wraps Lavrik AFE Z(t) with exact evaluation counting and point memoization."""

    def __init__(self, b: int, x_cutoff: float = 34.0):
        self.b = b
        self.prepped = _prepare_afe_arrays(b, x_cutoff=x_cutoff)
        self.N_b, _, self.ftype, self.nz_n, self.nz_c, self.x_arr = self.prepped
        self.evals = 0
        self.cache = {}

    def reset_counter(self):
        self.evals = 0
        self.cache.clear()

    def Z(self, t_f: float) -> float:
        key = round(t_f, 13)
        if key in self.cache:
            return self.cache[key]
        self.evals += 1
        s = 0.5 + 1j * t_f
        g_abs = abs(scipy_gamma(s))
        terms = self.nz_c * (self.x_arr ** (-s)) * upper_gammainc_vec(s, self.x_arr)
        val = float(2.0 * np.sum(terms.real) / g_abs)
        self.cache[key] = val
        return val


def _extract_roots_from_sorted_samples(meter: MeteredAFE, ts: list, vs: list,
                                       t_max: float, existing_zeros: list,
                                       xtol: float = 1e-10) -> list:
    """Refine any sign-change bracket in sorted (ts, vs) not already in existing_zeros."""
    zeros = list(existing_zeros)
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        v0, v1 = vs[i], vs[i + 1]
        if t0 > t_max:
            break
        if v0 == 0.0 and 1e-6 < t0 <= t_max:
            root = t0
        elif v0 * v1 < 0.0:
            # Skip if an already-known root lies strictly inside (t0, t1) AND there's only 1 crossing
            # Actually check if any existing root is already inside (t0, t1)
            already = [z for z in zeros if t0 < z < t1]
            if len(already) == 1:
                continue
            root = brentq(meter.Z, t0, t1, xtol=xtol, rtol=xtol)
        else:
            continue
        if 1e-6 < root <= t_max:
            if not any(abs(root - z) < 1e-6 for z in zeros):
                zeros.append(float(root))
    zeros.sort()
    return zeros


def _merge_samples(ts: list, vs: list, new_t: list, meter: MeteredAFE):
    """Evaluate new_t points and merge into sorted (ts, vs)."""
    pts = dict(zip([round(x, 12) for x in ts], zip(ts, vs)))
    for nt in new_t:
        k = round(float(nt), 12)
        if k not in pts:
            pts[k] = (float(nt), meter.Z(float(nt)))
    items = sorted(pts.values(), key=lambda x: x[0])
    return [x[0] for x in items], [x[1] for x in items]


def _blind_halving_repair(meter: MeteredAFE, ts: list, vs: list, zeros: list,
                          t_max: float, target_n: int, max_rounds: int = 6):
    """Smart blind bisection: halving all intervals while reusing cached evaluations."""
    for _ in range(max_rounds):
        if len(zeros) >= target_n:
            break
        mids = [0.5 * (ts[i] + ts[i + 1]) for i in range(len(ts) - 1)]
        ts, vs = _merge_samples(ts, vs, mids, meter)
        zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, zeros)
    return ts, vs, zeros


def _radar_repair(meter: MeteredAFE, ts: list, vs: list, zeros: list,
                  t_max: float, target_n: int, t_ef: np.ndarray, W_ef: np.ndarray,
                  U: float, max_rounds: int = 6):
    """
    Explicit-formula residual radar repair:
      1. Compute R(t) = W_U(t) - M_found(t) in single-zero units H_1.
      2. Locate the highest residual peak t* in (0, t_max).
      3. Probe a targeted local micro-grid ONLY around [t* - half_w, t* + half_w],
         escalating resolution only on that tiny window if needed.
      4. Recompute residual and repeat until len(zeros) == target_n.
    """
    H1 = 0.5 * math.sqrt(math.pi) * U
    visited_windows = {}

    for rnd in range(max_rounds):
        deficit = target_n - len(zeros)
        if deficit <= 0:
            break
        M_found = model_zeros_gaussian(t_ef, zeros, U)
        res_H1 = (W_ef - M_found) / H1

        # Find local maxima of res_H1 inside [0.02, t_max - 0.01]
        mask = (t_ef >= 0.02) & (t_ef <= t_max - 0.01)
        idx_m = np.nonzero(mask)[0]
        r_sub = res_H1[idx_m]
        t_sub = t_ef[idx_m]

        # Collect top well-separated residual peaks (min separation 0.25)
        order = np.argsort(r_sub)[::-1]
        peaks = []
        for oi in order:
            tp = float(t_sub[oi])
            rp = float(r_sub[oi])
            if rp < 0.35 and len(peaks) >= max(1, (deficit + 1) // 2):
                break
            if all(abs(tp - p0) > 0.28 for p0, _ in peaks):
                peaks.append((tp, rp))
            if len(peaks) >= max(2, deficit):
                break

        found_any_this_round = False
        for tp, _ in peaks:
            if len(zeros) >= target_n:
                break
            win_key = round(tp * 4.0)  # 0.25-width bucket
            attempt = visited_windows.get(win_key, 0)
            visited_windows[win_key] = attempt + 1

            if attempt == 0:
                half_w, n_pts = 0.24, 9
            elif attempt == 1:
                half_w, n_pts = 0.30, 19
            elif attempt == 2:
                half_w, n_pts = 0.16, 25
            else:
                half_w, n_pts = 0.12, 45

            lo = max(0.0, tp - half_w)
            hi = min(t_max, tp + half_w)
            probe = list(np.linspace(lo, hi, n_pts))
            n_before = len(zeros)
            ts, vs = _merge_samples(ts, vs, probe, meter)
            zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, zeros)
            if len(zeros) > n_before:
                found_any_this_round = True

        if not found_any_this_round and rnd >= 2:
            # Safety fallback: check any unvisited local dip in existing samples first
            dip_pts = []
            for i in range(1, len(ts) - 1):
                if vs[i - 1] * vs[i] > 0 and vs[i] * vs[i + 1] > 0:
                    if abs(vs[i]) < abs(vs[i - 1]) and abs(vs[i]) < abs(vs[i + 1]):
                        dip_pts.extend(np.linspace(ts[i - 1], ts[i + 1], 9)[1:-1])
            if dip_pts:
                ts, vs = _merge_samples(ts, vs, dip_pts, meter)
                zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, zeros)

    # Final guaranteed-completeness safety net (counted honestly in evals!)
    if len(zeros) < target_n:
        ts, vs, zeros = _blind_halving_repair(meter, ts, vs, zeros, t_max, target_n)
    return ts, vs, zeros


def solve_uniform_dense(meter: MeteredAFE, t_max: float, target_n: int, dt: float = 0.04):
    """Baseline 1: Uniform dense grid (dt=0.04) + local-extremum subdivision + fallback."""
    meter.reset_counter()
    t0 = time.perf_counter()
    grid = list(np.arange(0.0, t_max + 0.5 * dt, dt))
    if grid[-1] < t_max:
        grid.append(t_max)
    else:
        grid[-1] = t_max
    ts, vs = _merge_samples([], [], grid, meter)
    # Local-extremum dip probes (exact same logic as tools/lavrik_afe.py)
    dip_pts = []
    for i in range(1, len(ts) - 1):
        if vs[i - 1] * vs[i] > 0 and vs[i] * vs[i + 1] > 0:
            if abs(vs[i]) < abs(vs[i - 1]) and abs(vs[i]) < abs(vs[i + 1]):
                dip_pts.extend(np.linspace(ts[i - 1], ts[i + 1], 13)[1:-1])
    if dip_pts:
        ts, vs = _merge_samples(ts, vs, dip_pts, meter)
    zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, [])
    if len(zeros) < target_n:
        ts, vs, zeros = _blind_halving_repair(meter, ts, vs, zeros, t_max, target_n)
    dt_wall = time.perf_counter() - t0
    return {"zeros": zeros, "evals": meter.evals, "wall_s": dt_wall,
            "complete": len(zeros) == target_n}


def solve_coarse_blind_bisect(meter: MeteredAFE, t_max: float, target_n: int, rho_bar: float):
    """Baseline 2: Coarse grid (0.50/rho_bar) + smart blind halving (reuses points)."""
    meter.reset_counter()
    t0 = time.perf_counter()
    dt0 = min(0.35, max(0.14, 0.50 / max(rho_bar, 0.5)))
    n_steps = max(12, int(math.ceil(t_max / dt0)))
    grid = list(np.linspace(0.0, t_max, n_steps + 1))
    ts, vs = _merge_samples([], [], grid, meter)
    zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, [])
    if len(zeros) < target_n:
        ts, vs, zeros = _blind_halving_repair(meter, ts, vs, zeros, t_max, target_n)
    dt_wall = time.perf_counter() - t0
    return {"zeros": zeros, "evals": meter.evals, "wall_s": dt_wall,
            "complete": len(zeros) == target_n}


def solve_coarse_ef_radar(meter: MeteredAFE, t_max: float, target_n: int, rho_bar: float,
                          primes_cache, X_radar: int = 1200, U_radar: float = 5.0):
    """Method 3: Same coarse grid + Explicit-Formula Residual Radar repair (only computes EF if deficit > 0)."""
    meter.reset_counter()
    t0 = time.perf_counter()
    dt0 = min(0.35, max(0.14, 0.50 / max(rho_bar, 0.5)))
    n_steps = max(12, int(math.ceil(t_max / dt0)))
    grid = list(np.linspace(0.0, t_max, n_steps + 1))
    ts, vs = _merge_samples([], [], grid, meter)
    zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, [])
    scan_evals = meter.evals
    ef_triggered = False
    if len(zeros) < target_n:
        ef_triggered = True
        t_ef = np.linspace(0.0, t_max, int(t_max * 40) + 1)
        W_ef = build_cubic_ef_spectrum(meter.b, t_ef, X=X_radar, U=U_radar, primes_cache=primes_cache)
        ts, vs, zeros = _radar_repair(meter, ts, vs, zeros, t_max, target_n, t_ef, W_ef, U_radar)
    dt_wall = time.perf_counter() - t0
    return {"zeros": zeros, "evals": meter.evals, "scan_evals": scan_evals,
            "ef_triggered": ef_triggered, "wall_s": dt_wall,
            "complete": len(zeros) == target_n}


def solve_valley_ef_radar(meter: MeteredAFE, t_max: float, target_n: int,
                          primes_cache, X_radar: int = 1200, U_radar: float = 5.0):
    """
    Method 4: Information-Theoretic Explicit-Formula Valley-Sampling + Residual Radar.
      1. Compute W_U(t) upfront once (primes p <= X_radar, ~0.4 ms).
      2. Place Z(t) sample nodes strictly at the local VALLEYS of W_U(t) (inter-zero
         midpoints) + endpoints {0, t_max}, plus a bisecting probe at the center of
         any tall/merged peak (> 1.35 H_1, indicating a predicted close pair).
      3. Repair any remaining deficit via Residual Radar.
    """
    meter.reset_counter()
    t0 = time.perf_counter()
    t_ef = np.linspace(0.0, t_max, int(t_max * 40) + 1)
    W_ef = build_cubic_ef_spectrum(meter.b, t_ef, X=X_radar, U=U_radar, primes_cache=primes_cache)
    H1 = 0.5 * math.sqrt(math.pi) * U_radar

    # Find local minima (valleys) and tall local maxima (predicted close pairs)
    valleys = [0.0, t_max]
    for i in range(1, len(W_ef) - 1):
        if W_ef[i] <= W_ef[i - 1] and W_ef[i] < W_ef[i + 1]:
            valleys.append(float(t_ef[i]))
        elif W_ef[i] > W_ef[i - 1] and W_ef[i] >= W_ef[i + 1] and W_ef[i] > 1.35 * H1:
            # Predicted close pair -> probe its center to separate the two zeros immediately
            valleys.append(float(t_ef[i]))

    # Deduplicate points closer than 0.04 and ensure no huge unprobed span > 1.2
    valleys = sorted(set(valleys))
    pruned = [valleys[0]]
    for v in valleys[1:]:
        if v - pruned[-1] >= 0.04:
            if v - pruned[-1] > 1.2:
                n_fill = int(math.ceil((v - pruned[-1]) / 0.9))
                for f in np.linspace(pruned[-1], v, n_fill + 1)[1:-1]:
                    pruned.append(float(f))
            pruned.append(v)
    if pruned[-1] < t_max:
        pruned.append(t_max)

    ts, vs = _merge_samples([], [], pruned, meter)
    scan_evals = meter.evals
    zeros = _extract_roots_from_sorted_samples(meter, ts, vs, t_max, [])
    if len(zeros) < target_n:
        ts, vs, zeros = _radar_repair(meter, ts, vs, zeros, t_max, target_n, t_ef, W_ef, U_radar)
    dt_wall = time.perf_counter() - t0
    return {"zeros": zeros, "evals": meter.evals, "scan_evals": scan_evals,
            "wall_s": dt_wall, "complete": len(zeros) == target_n}


def _cube_free_bases(limit_count: int = 60):
    """Select 60 diverse cube-free bases spanning N in [108, ~1.5M] across Type I & II."""
    def is_cube_free(n):
        d = 2
        while d * d * d <= n:
            if n % (d * d * d) == 0:
                return False
            d += 1
        return True

    # Mix low, medium, and higher conductors (avoiding b=a^3 or equivalent k^3*b duplicates)
    seen_fields = set()
    candidates = []
    # Low-to-medium (b = 2..120) + higher (b = 121..600 stepped)
    raw = list(range(2, 95)) + list(range(101, 450, 7))
    for b in raw:
        if not is_cube_free(b):
            continue
        # Canonicalize b vs b^2 mod cubes: factor b = r * s^2 -> dual is s * r^2
        n = b
        r, s = 1, 1
        d = 2
        while d * d <= n:
            e = 0
            while n % d == 0:
                n //= d
                e += 1
            if e == 1:
                r *= d
            elif e == 2:
                s *= d
            d += 1
        if n > 1:
            r *= n
        key = min(r * s * s, s * r * r)
        if key in seen_fields:
            continue
        seen_fields.add(key)
        N_b, _, ftype = pure_cubic_conductor(b)
        candidates.append((b, N_b, ftype))
        if len(candidates) >= limit_count:
            break
    return candidates


def main():
    print("=" * 88)
    print("THREAD A: EXPLICIT-FORMULA-GUIDED ADAPTIVE AFE ZERO-FINDER BENCHMARK")
    print("=" * 88)

    fields = _cube_free_bases(60)
    primes_cache = _sieve_primes(2000)
    T_base = 15.0

    rows = []
    totals = {k: {"evals": 0, "wall_s": 0.0, "complete": 0}
              for k in ("uniform", "blind_bisect", "coarse_radar", "valley_radar")}
    tight_pair_fields = 0
    radar_triggered_count = 0

    for idx, (b, N_b, ftype) in enumerate(fields):
        meter = MeteredAFE(b, x_cutoff=34.0)
        # First certify safe T_chk via argument principle (offset slightly if near a zero)
        T_chk = T_base
        ap = argument_principle_zero_count(b, T_chk, prepped=meter.prepped)
        if ap["dist_to_int"] > 0.15:
            T_chk = T_base - 0.13
            ap = argument_principle_zero_count(b, T_chk, prepped=meter.prepped)
        assert ap["dist_to_int"] < 0.15, f"Unsafe contour T={T_chk} for b={b}: {ap}"
        target_n = ap["N_arg_int"]
        rho_bar = rvm_count_artin(T_chk, 2, float(N_b), 1) / T_chk

        r_unif = solve_uniform_dense(meter, T_chk, target_n, dt=0.04)
        r_blind = solve_coarse_blind_bisect(meter, T_chk, target_n, rho_bar)
        r_crad = solve_coarse_ef_radar(meter, T_chk, target_n, rho_bar, primes_cache)
        r_vrad = solve_valley_ef_radar(meter, T_chk, target_n, primes_cache)

        # Verify exact root agreement across all 4 solvers (to 1e-7)
        ref_z = np.array(r_unif["zeros"])
        for name, res in (("uniform", r_unif), ("blind_bisect", r_blind),
                          ("coarse_radar", r_crad), ("valley_radar", r_vrad)):
            assert res["complete"], f"{name} incomplete on b={b}: {len(res['zeros'])} vs {target_n}"
            err = float(np.max(np.abs(np.array(res["zeros"]) - ref_z))) if len(ref_z) > 0 else 0.0
            assert err < 1e-7, f"Root mismatch for {name} on b={b}: max err={err}"
            totals[name]["evals"] += res["evals"]
            totals[name]["wall_s"] += res["wall_s"]
            totals[name]["complete"] += int(res["complete"])

        min_gap = float(np.min(np.diff(ref_z))) if len(ref_z) >= 2 else 99.0
        if min_gap < 0.15:
            tight_pair_fields += 1
        if r_crad["ef_triggered"]:
            radar_triggered_count += 1

        rows.append({
            "b": b, "N_b": N_b, "type": ftype, "T": T_chk, "N_arg": target_n,
            "min_gap": round(min_gap, 5),
            "evals_uniform": r_unif["evals"],
            "evals_blind": r_blind["evals"],
            "evals_coarse_radar": r_crad["evals"],
            "evals_valley_radar": r_vrad["evals"],
            "scan_valley": r_vrad["scan_evals"],
            "wall_uniform_ms": round(1e3 * r_unif["wall_s"], 2),
            "wall_blind_ms": round(1e3 * r_blind["wall_s"], 2),
            "wall_coarse_radar_ms": round(1e3 * r_crad["wall_s"], 2),
            "wall_valley_radar_ms": round(1e3 * r_vrad["wall_s"], 2),
        })

    n_fields = len(rows)
    total_zeros = sum(r["N_arg"] for r in rows)

    print(f"Benchmark pool: {n_fields} pure cubic fields | N in [{min(r['N_b'] for r in rows):,}, "
          f"{max(r['N_b'] for r in rows):,}] | T ~ {T_base}")
    print(f"Total certified zeros: {total_zeros} | Tight-pair fields (min gap < 0.15): {tight_pair_fields}/{n_fields}")
    print(f"Coarse-grid deficit rate (radar triggered): {radar_triggered_count}/{n_fields} fields\n")

    print(f"{'Solver':<34} {'Cert':>7} {'Total Evals':>12} {'Evals/Zero':>11} {'Wall (s)':>10} {'vs Unif':>9} {'vs Blind':>9}")
    print("-" * 96)
    u_ev = totals["uniform"]["evals"]
    b_ev = totals["blind_bisect"]["evals"]
    u_w = totals["uniform"]["wall_s"]
    b_w = totals["blind_bisect"]["wall_s"]

    labels = [
        ("uniform", "1. Uniform Dense Grid (dt=0.04)"),
        ("blind_bisect", "2. Coarse + Smart Blind Bisect"),
        ("coarse_radar", "3. Coarse + EF Residual Radar"),
        ("valley_radar", "4. EF Valley-Sample + Radar"),
    ]
    for k, lbl in labels:
        t = totals[k]
        ev_per_z = t["evals"] / total_zeros
        sp_u = u_w / t["wall_s"]
        sp_b = b_w / t["wall_s"]
        print(f"{lbl:<34} {t['complete']:>3d}/{n_fields:<3d} {t['evals']:>12,d} "
              f"{ev_per_z:>11.2f} {t['wall_s']:>10.2f} {sp_u:>8.2f}x {sp_b:>8.2f}x")

    # Separate breakdown on the tight-pair subset (where blind halving hurts most!)
    tight = [r for r in rows if r["min_gap"] < 0.15]
    if tight:
        tu = sum(r["evals_uniform"] for r in tight)
        tb = sum(r["evals_blind"] for r in tight)
        tc = sum(r["evals_coarse_radar"] for r in tight)
        tv = sum(r["evals_valley_radar"] for r in tight)
        print(f"\nTight-pair subset ({len(tight)} fields, min_gap in "
              f"[{min(r['min_gap'] for r in tight):.4f}, {max(r['min_gap'] for r in tight):.4f}]):")
        print(f"  Uniform={tu:,d} | Blind Bisect={tb:,d} | Coarse+Radar={tc:,d} ({tb/tc:.2f}x vs Blind) "
              f"| Valley+Radar={tv:,d} ({tu/tv:.2f}x vs Unif, {tb/tv:.2f}x vs Blind)")

    # Show top 5 hardest tight-pair fields
    print("\nHardest tight-pair fields:")
    print(f"  {'b':>4} {'N_b':>9} {'N_arg':>5} {'min_gap':>8} {'Unif':>6} {'Blind':>6} {'C+Rad':>6} {'V+Rad':>6}")
    for r in sorted(rows, key=lambda x: x["min_gap"])[:6]:
        print(f"  {r['b']:>4d} {r['N_b']:>9,d} {r['N_arg']:>5d} {r['min_gap']:>8.4f} "
              f"{r['evals_uniform']:>6d} {r['evals_blind']:>6d} "
              f"{r['evals_coarse_radar']:>6d} {r['evals_valley_radar']:>6d}")

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "results", "adaptive_afe_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    summary = {
        "n_fields": n_fields,
        "total_zeros": total_zeros,
        "tight_pair_fields": tight_pair_fields,
        "radar_triggered_count": radar_triggered_count,
        "totals": totals,
        "speedups": {
            "coarse_radar_vs_uniform_evals": round(u_ev / totals["coarse_radar"]["evals"], 3),
            "coarse_radar_vs_blind_evals": round(b_ev / totals["coarse_radar"]["evals"], 3),
            "valley_radar_vs_uniform_evals": round(u_ev / totals["valley_radar"]["evals"], 3),
            "valley_radar_vs_blind_evals": round(b_ev / totals["valley_radar"]["evals"], 3),
            "valley_radar_vs_uniform_wall": round(u_w / totals["valley_radar"]["wall_s"], 3),
            "valley_radar_vs_blind_wall": round(b_w / totals["valley_radar"]["wall_s"], 3),
        },
        "tight_subset": {
            "count": len(tight),
            "evals_uniform": sum(r["evals_uniform"] for r in tight),
            "evals_blind": sum(r["evals_blind"] for r in tight),
            "evals_coarse_radar": sum(r["evals_coarse_radar"] for r in tight),
            "evals_valley_radar": sum(r["evals_valley_radar"] for r in tight),
        },
        "rows": rows,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
