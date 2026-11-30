#!/usr/bin/env python3
"""
tests/test_suite.py
===================
Automated end-to-end verification suite checking every quantitative claim across
all 5 application tools in `results/`.
"""

import json
import os
import sys


def load_json(path):
    assert os.path.exists(path), f"Missing result file: {path} (run `make run-all` first)"
    with open(path) as f:
        return json.load(f)


def test_tool1_faddeeva_superres():
    d = load_json("results/faddeeva_superres_results.json")
    sd = d["spectroscopy_demo"]
    assert sd["rms_reduction_pct"] > 80.0, f"Expected >80% RMS drop on sub-Rayleigh doublet, got {sd['rms_reduction_pct']}"
    assert abs(sd["recovered"][0]["omega"] - 12.00) < 0.05
    assert abs(sd["recovered"][1]["omega"] - 12.30) < 0.08
    assert abs(sd["recovered"][2]["omega"] - 13.60) < 0.02

    ab = d["artin_benchmarks"]
    assert ab["L5"]["n_zeros"] == 12
    assert abs(ab["L5"]["mean_beta"] - 0.5) < 0.01
    assert ab["L5"]["max_dev_from_half"] < 0.025
    assert ab["L7"]["n_zeros"] == 10
    assert abs(ab["L7"]["mean_beta"] - 0.5) < 0.01
    assert ab["L7"]["doublet_rms_reduction_pct"] > 30.0
    for p in ab["planted_controls_L5"]:
        assert abs(p["err_beta"]) < 0.015, f"Planted control error too large: {p}"
    print("[PASS] Tool 1: Multi-sigma Faddeeva/Voigt super-resolution (spectroscopy + Artin L_5, L_7 + planted controls)")


def test_tool2_blackbox_conductor_rank():
    d = load_json("results/blackbox_conductor_rank_results.json")
    rec = {r["name"]: r for r in d["conductor_degree_recovery"]}
    for name in ("L_3", "L_4^new", "L_6^new", "L_5"):
        assert rec[name]["blind_degree"] == rec[name]["true_degree"], f"Blind degree mismatch on {name}"
    for name in ("L_3", "L_4^new", "L_6^new", "L_5", "L_7", "L_9^new", "L_11"):
        assert abs(rec[name]["known_deg_rel_err_pct"]) < 8.0, f"Conductor error too large on {name}: {rec[name]}"
    assert abs(rec["L_11"]["known_deg_rel_err_pct"]) < 3.0, "Expected <3% error on log(N) for L_11 (N=2.92e14)"

    hp = d["hidden_pole_audit"]
    assert hp["clean_L5"]["pole_detected"] is False
    assert hp["injected_pole_L5"]["pole_detected"] is True

    rk = d["analytic_rank_audit"]
    assert rk["rank0"]["estimated_rank"] == 0 and rk["rank0"]["near_zero_impostor_flag"] is False
    assert rk["planted_rank2"]["estimated_rank"] == 2 and rk["planted_rank2"]["near_zero_impostor_flag"] is False
    assert rk["near_zero_impostor"]["near_zero_impostor_flag"] is True
    print("[PASS] Tool 2: Black-box conductor (to N=2.92e14), hidden-pole detector & analytic-rank vs impostor")


def test_tool3_missed_zero_radar():
    d = load_json("results/missed_zero_radar_results.json")
    assert d["L3_clean"]["clean_audit"] is True
    assert len(d["L3_deleted_zero"]["audit"]["missing_flags"]) == 1
    assert abs(d["L3_deleted_zero"]["audit"]["missing_flags"][0]["t_flagged"] - d["L3_deleted_zero"]["deleted"]) < 0.05
    assert len(d["L3_spurious_zero"]["audit"]["spurious_flags"]) == 1
    assert abs(d["L3_spurious_zero"]["audit"]["spurious_flags"][0]["t_flagged"] - 6.50) < 0.05

    assert d["L7_clean"]["clean_audit"] is True
    assert len(d["L7_missed_doublet"]["missing_flags"]) == 1
    assert d["L7_missed_doublet"]["missing_flags"][0]["estimated_missing_count"] == 2
    assert len(d["L7_merged_doublet"]["missing_flags"]) == 1
    assert d["L7_merged_doublet"]["missing_flags"][0]["estimated_missing_count"] == 1
    print("[PASS] Tool 3: Weil-baseline missed-zero & close Lehmer-pair radar (L_3 + L_7 doublet)")


def test_tool4_family_triage():
    d = load_json("results/family_triage_results.json")
    assert d["n_fields_total"] >= 200
    assert abs(d["zero_count_audit"]["mean_ratio"] - 1.0) < 0.03
    ks = d["katz_sarnak_1level"]
    assert ks["z_score_rejecting_SOeven"] > 30.0
    assert ks["W_emp_0"] < 0.65
    assert len(d["top_low_zero_anomalies"]) >= 10
    print(f"[PASS] Tool 4: Family Katz-Sarnak 1-level density & triage ({d['n_fields_total']} cubic fields, "
          f"SO(even) rejected at {ks['z_score_rejecting_SOeven']:.1f} sigma)")


def test_tool5_hooley_races_crypto():
    d = load_json("results/hooley_races_crypto_results.json")
    h = d["hooley"]
    assert h["full_reconstruction_corr"] > 0.60
    assert h["L6new_ols_weight"] < -0.05
    assert abs(h["obs_N2_over_pi_minus_A_at_1e8"] - h["pred_bias_at_1e8"]) < 5e-6

    races = d["chebotarev_races"]
    for p_key in ("p=3", "p=5", "p=7"):
        r = races[p_key]
        assert r["mean_D_split"] < r["mean_D_inert1"] < r["mean_D_non1"]
        assert r["clock_zero_corr"] > 0.85

    cyc = d["cyclic_and_crypto"]
    assert abs(cyc["qr_density_obs"] - cyc["qr_density_theory_3_4_A"]) < 5e-4
    assert abs(cyc["safe_prime_base2_gen_frac"] - 0.5) < 0.01

    wief = {w["p"]: w for w in d["wieferich_verification"]}
    assert wief[1093]["wieferich"] is True and wief[3511]["wieferich"] is True
    print("[PASS] Tool 5: Hooley decomposition, Chebotarev 3-way races, binary cyclic/QR codes, safe primes & Wieferich")


def main():
    print("=" * 78)
    print("RUNNING END-TO-END VERIFICATION SUITE FOR CLOCKS OF 1/l")
    print("=" * 78)
    test_tool1_faddeeva_superres()
    test_tool2_blackbox_conductor_rank()
    test_tool3_missed_zero_radar()
    test_tool4_family_triage()
    test_tool5_hooley_races_crypto()
    print("=" * 78)
    print("ALL 5 APPLICATION SUITES PASSED!")
    print("=" * 78)


if __name__ == "__main__":
    main()
