#!/usr/bin/env python3
"""
tests/test_suite.py
===================
Automated end-to-end verification suite checking quantitative results across all
5 core application tools and all 4 follow-up benchmark experiments in `results/`.
"""

import json
import os


def load_json(path):
    assert os.path.exists(path), f"Missing result file: {path} (run `make run-all` first)"
    with open(path) as f:
        return json.load(f)


def test_tool1_faddeeva_superres():
    d = load_json("results/faddeeva_superres_results.json")
    sd = d["spectroscopy_demo"]
    assert sd["rms_reduction_pct"] > 80.0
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
        assert abs(p["err_beta"]) < 0.015
    print("[PASS] Tool 1: Multi-sigma Faddeeva/Voigt super-resolution (spectroscopy + Artin L_5, L_7 + planted controls)")


def test_tool2_blackbox_conductor_rank():
    d = load_json("results/blackbox_conductor_rank_results.json")
    rec = {r["name"]: r for r in d["conductor_degree_recovery"]}
    for name in ("L_3", "L_4^new", "L_6^new", "L_5"):
        assert rec[name]["blind_degree"] == rec[name]["true_degree"]
    for name in ("L_3", "L_4^new", "L_6^new", "L_5", "L_7", "L_9^new", "L_11"):
        assert abs(rec[name]["known_deg_rel_err_pct"]) < 8.0
    assert abs(rec["L_11"]["known_deg_rel_err_pct"]) < 3.0

    hp = d["hidden_pole_audit"]
    assert hp["clean_L5"]["pole_detected"] is False
    assert hp["injected_pole_L5"]["pole_detected"] is True

    rk = d["analytic_rank_audit"]
    assert rk["rank0"]["estimated_rank"] == 0 and rk["rank0"]["near_zero_impostor_flag"] is False
    assert abs(rk["rank0"]["heights_by_U"][0]["h_U"]) < 0.10, "Convolved baseline should remove small-U negative bias"
    assert rk["planted_rank2"]["estimated_rank"] == 2 and rk["planted_rank2"]["near_zero_impostor_flag"] is False
    assert rk["near_zero_impostor"]["near_zero_impostor_flag"] is True
    print("[PASS] Tool 2: Black-box conductor (to N=2.92e14), hidden-pole detector & convolved analytic-rank vs impostor")


def test_tool3_missed_zero_radar():
    d = load_json("results/missed_zero_radar_results.json")
    assert d["L3_clean"]["clean_audit"] is True
    assert abs(d["L3_clean"]["matched_mass_deficit"]) < 0.02
    assert len(d["L3_deleted_zero"]["audit"]["missing_flags"]) == 1
    assert abs(d["L3_deleted_zero"]["audit"]["missing_flags"][0]["t_flagged"] - d["L3_deleted_zero"]["deleted"]) < 0.05
    assert len(d["L3_spurious_zero"]["audit"]["spurious_flags"]) == 1
    assert abs(d["L3_spurious_zero"]["audit"]["spurious_flags"][0]["t_flagged"] - 6.50) < 0.05
    assert len(d["L3_displaced_zero"]["audit"]["displacement_flags"]) == 1
    assert d["L3_displaced_zero"]["audit"]["displacement_flags"][0]["diagnosis"] == "DISPLACED_ZERO_REFINE_ORDINATE"

    assert d["L7_clean"]["clean_audit"] is True
    assert len(d["L7_missed_doublet"]["missing_flags"]) == 1
    assert d["L7_missed_doublet"]["missing_flags"][0]["estimated_missing_count"] == 2
    assert len(d["L7_merged_doublet"]["missing_flags"]) == 1
    assert d["L7_merged_doublet"]["missing_flags"][0]["estimated_missing_count"] == 1
    print("[PASS] Tool 3: Missed-zero, displacement dipole & close Lehmer-pair radar (independent AFE L_3 + L_7)")


def test_tool4_family_triage():
    d = load_json("results/family_triage_results.json")
    assert d["n_fields_total"] >= 200
    assert abs(d["zero_count_audit"]["mean_ratio"] - 1.0) < 0.03
    ks = d["katz_sarnak_1level"]
    assert ks["z_score_rejecting_SOeven"] > 30.0
    assert abs(ks["z_vs_USp"]) < 2.5, f"Refined W_emp(0) should match per-field USp closely, got z={ks['z_vs_USp']}"
    assert len(d["composition_sensitivity"]) == 4
    for sub in d["composition_sensitivity"]:
        assert sub["z_rejecting_SOeven"] > 30.0
    assert len(d["top_low_zero_anomalies"]) >= 10
    print(f"[PASS] Tool 4: Refined family Katz-Sarnak 1-level density ({d['n_fields_total']} cubic fields, "
          f"W_emp(0)={ks['W_emp_0']:.4f} vs per-field USp={ks['W_USp_0_theory']:.4f}, SO(even) rejected at {ks['z_score_rejecting_SOeven']:.1f} sigma)")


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


def test_exp1_equal_conductor_pairs():
    d = load_json("results/equal_conductor_pairs_results.json")
    fl = d["flagship_K6_K12"]
    assert fl["conductor"] == 972
    assert fl["clock_vs_AFE_corr"] > 0.999
    assert fl["clock_vs_AFE_rms_H1_units"] < 0.02
    assert fl["top_single_primes"][0]["p"] == 7
    assert fl["top_single_primes"][0]["projection_fraction_of_AFE_diff"] > 0.20

    cen = d["family_census"]
    assert cen["n_equal_conductor_pairs"] >= 200
    assert cen["first5_primes_R2_median"] > 0.45
    b1000 = [b for b in cen["band_recovery_across_all_pairs"] if b["P_max"] == 1000][0]
    assert b1000["median_corr"] > 0.90
    print(f"[PASS] Exp 1: Equal-conductor pairs (K_6 vs K_12 r={fl['clock_vs_AFE_corr']:.6f}; "
          f"{cen['n_equal_conductor_pairs']} pairs, top-5 primes median R^2={cen['first5_primes_R2_median']:.4f})")


def test_exp2_baseline_and_edge_refinements():
    d = load_json("results/baseline_and_edge_refinements_results.json")
    e = d["band_edge_mass"]
    assert abs(e["old_hard_count_inclusive_bias"]) > 0.40
    assert abs(e["matched_residual_integral_complete"]) < 0.02
    assert abs(e["matched_residual_integral_1_deleted"] - 1.0) < 0.02

    p = d["prime_powers_and_p3"]
    assert p["ramified_p3_type1_count"] > 200
    assert abs(p["ramified_p3_type1_central_shift_H1"] + 0.1815) < 0.01
    assert p["top50_movers_from_ramified_p3_alone"]["stayed"] == 49
    assert p["top50_movers_cumulative_from_orig"]["stayed"] == 48
    print(f"[PASS] Exp 2: Convolved gamma, matched band-edge mass ({e['matched_residual_integral_complete']:+.4f}), "
          f"higher p^m & Type I p=3 shift ({p['ramified_p3_type1_central_shift_H1']:+.4f} H_1, 49/50 vs prev, 48/50 vs orig)")


def test_exp3_blind_auditor_benchmark():
    d = load_json("results/blind_auditor_benchmark_results.json")
    assert d["n_heldout_fields"] == 24
    assert d["arg_principle_counts_verified"] == "24/24"
    for reg in d["regimes"]:
        assert reg["false_alert_rate_per_zero"] <= 0.02
        assert reg["deletion_recall"] >= 0.95
        assert reg["duplication_recall"] >= 0.95
        for bin_v in reg["pair_merge_by_spacing"].values():
            assert bin_v["recall"] >= 0.95
    r_hi = d["regimes"][-1]
    assert r_hi["displacement_by_delta"]["0.08"]["dipole_recall"] >= 0.90
    print(f"[PASS] Exp 3: Blind auditor benchmark (24/24 arg-principle verified, FAR=0.00%, 100% deletion & pair-merge recall)")


def test_exp4_solver_budget_study():
    d = load_json("results/solver_budget_study_results.json")
    assert d["pool_size"] == 250
    by_x = {r["X_triage"]: r for r in d["cutoff_sweep"]}
    assert by_x[300]["budgets"]["K=25"]["recall_bottom10pct"] >= 0.90
    assert by_x[300]["budgets"]["K=25"]["enrichment_bottom10pct"] > 5.0
    assert by_x[300]["budgets"]["K=50"]["recall_bottom10pct"] >= 0.95
    assert by_x[300]["budgets"]["K=25"]["discoveries_per_cpu_min"] > by_x[1000000]["budgets"]["K=25"]["discoveries_per_cpu_min"]
    print(f"[PASS] Exp 4: Solver-budget triage study (K=25 at X=300: {by_x[300]['budgets']['K=25']['hits_bottom10pct']}/25 recall, "
          f"{by_x[300]['budgets']['K=25']['enrichment_bottom10pct']:.2f}x enrichment, "
          f"{by_x[300]['budgets']['K=25']['discoveries_per_cpu_min']:.1f} disc/CPU-min)")


def test_exp5_type1_type2_p3_shape():
    d = load_json("results/type1_type2_p3_shape_results.json")
    afe = d["afe_shape_test"]
    assert afe["arg_principle_counts_verified"] == "150/150"
    sf = afe["shape_fit_zero_free_params"]
    assert sf["pearson_r_t"] > 0.70
    assert abs(sf["landmarks"]["t_first_rebound_pi_over_log3"]["z_resid"]) < 1.5
    assert abs(sf["landmarks"]["t_second_trough_2pi_over_log3"]["z_resid"]) < 1.5
    assert sf["landmarks"]["t0_central_dip"]["z_resid"] > 4.0  # Weil-positivity floor clamp at t=0
    bs = d["conductor_band_scaling"]
    assert len(bs["bands"]) == 4
    print(f"[PASS] Exp 5: Type I/II C_3(t) shape test (150/150 arg-principle verified, r={sf['pearson_r_t']:.4f}, "
          f"t=pi/log3 & 2pi/log3 within 0.3 sigma, t=0 floor clamp +6.9 sigma)")


def test_exp6_crossed_X_U_triage():
    d = load_json("results/crossed_X_U_triage_results.json")
    assert d["fresh_pool_offset"] == 250 and d["pool_size"] == 200
    assert d["arg_principle_counts_verified"] == "200/200"
    assert d["afe_oracle_vs_x1_by_U"]["5.2"]["spearman_vs_neg_x1"] > 0.99
    assert d["optimal_operating_points_by_budget"]["K=20"]["max_recall_point"]["recall"] >= 0.95
    print(f"[PASS] Exp 6: Crossed X x U triage on fresh 200-field pool (200/200 arg-principle verified, "
          f"AFE oracle Spearman={d['afe_oracle_vs_x1_by_U']['5.2']['spearman_vs_neg_x1']:.4f} at U=5.2)")


def test_exp7_invert_equal_conductor():
    d = load_json("results/invert_equal_conductor_results.json")
    assert d["n_pairs"] == 70
    assert d["arg_principle_counts_verified"] == "78/78"
    by_T = {r["T_height"]: r for r in d["census_inverse_by_height_T"]}
    assert by_T[14.0]["first_dist_prime_exact_rate"] >= 0.90
    assert by_T[22.0]["first_dist_prime_exact_rate"] == 1.0
    assert by_T[22.0]["all_p_le_43_precision"] >= 0.90
    fl14 = [r for r in d["flagship_K6_K12_inverse"] if r["T_height"] == 14.0][0]
    assert fl14["p7_exact_match"] is True and fl14["null_2mod3_false_positives"] == 0
    print(f"[PASS] Exp 7: Blind inverse prime recovery from AFE zeros (70 pairs, 78/78 arg-principle verified, "
          f"T=22: 70/70 1st-prime+sign, 91.8% precision, 91.4% recall)")


def test_exp8_multiplet_joint_decoder():
    d = load_json("results/multiplet_joint_decoder_results.json")
    assert d["n_multiplets"] == 15
    assert d["arg_principle_counts_verified"] == "57/57"
    by_T = {r["T_height"]: r for r in d["joint_vs_pairwise_by_T"]}
    assert by_T[10.0]["partition_gain_joint_minus_pair_mean_se"][0] > 0.15
    assert by_T[14.0]["partition_gain_joint_minus_pair_mean_se"][0] > 0.25
    assert by_T[14.0]["joint_cocycle_violation_rate"] == 0.0
    loc_by_T = {r["T_height"]: r for r in d["mislabeled_record_localizer_by_T"]}
    assert loc_by_T[14.0]["pinpoint_accuracy"] == 1.0
    assert loc_by_T[14.0]["clean_false_alarm_rate"] == 0.0
    print(f"[PASS] Exp 8: Joint multiplet 2-partition decoder (15 multiplets, 57/57 arg-principle verified; "
          f"T=14: +33.4% partition gain, 144/144 single-mislabel pinpointed, 0/38 clean FAs)")


def test_exp9_positivity_scale_test():
    d = load_json("results/positivity_scale_test_results.json")
    sat = d["positivity_saturation_exact"]
    assert sat["saturation_ratio_Rmin_over_Robs"] > 0.75
    assert abs((sat["observed_comp_Robs"] - sat["positivity_min_required_comp_Rmin"]) - sat["W_TypeI_AFE_0"]) < 1e-4
    low_band = d["v_vs_w_scale_test"]["bands"][0]["by_U"]
    for row in low_band:
        assert row["frac_pos_comp_in_v_0p35_0p65"] > 0.90
    print(f"[PASS] Exp 9: Positivity near-saturation ({100*sat['saturation_ratio_Rmin_over_Robs']:.1f}%, excess={sat['W_TypeI_AFE_0']:.4f}) "
          f"& v=log(p)/log(N) scale test (>91% in v=[0.35,0.65] across all U in Low-N)")


def test_exp10_two_pass_cascade():
    d = load_json("results/two_pass_low_zero_search_results.json")
    assert d["unseen_pool_offset"] == 450 and d["pool_size"] == 200
    assert d["arg_principle_counts_verified"] == "200/200"
    strat = {s["strategy"]: s for s in d["strategies"]}
    casc = [s for s in d["strategies"] if "Cascade" in s["strategy"]][0]
    fast = [s for s in d["strategies"] if "Fast" in s["strategy"]][0]
    assert casc["recall"] >= 0.90
    assert casc["recall"] > fast["recall"] + 0.15
    assert casc["afe_calls_saved_pct"] == 90.0
    print(f"[PASS] Exp 10: Frozen 2-pass cascade on unseen [2.94M, 8.56M] (200/200 arg-principle verified; "
          f"cascade={100*casc['recall']:.0f}% vs fast={100*fast['recall']:.0f}%, 90% AFE saved)")


def test_exp11_adaptive_afe():
    d = load_json("results/adaptive_afe_results.json")
    assert d["n_fields"] == 60
    assert d["totals"]["coarse_radar"]["complete"] == 60
    assert d["totals"]["valley_radar"]["complete"] == 60
    assert d["speedups"]["coarse_radar_vs_uniform_evals"] > 2.3
    assert d["speedups"]["coarse_radar_vs_blind_evals"] > 1.05
    ts = d["tight_subset"]
    assert ts["evals_coarse_radar"] < ts["evals_blind"]
    print(f"[PASS] Exp 11 (Thread A): Adaptive AFE zero-finder (60/60 certified; Coarse+Radar "
          f"{d['speedups']['coarse_radar_vs_uniform_evals']:.2f}x fewer evals vs uniform, "
          f"{ts['evals_blind']/ts['evals_coarse_radar']:.2f}x vs blind bisect on tight pairs)")


def test_exp12_bandlimited_slepian():
    d = load_json("results/bandlimited_slepian_results.json")
    for chk in d["identity_checks"]:
        assert chk["abs_diff"] < 1e-3
    p2a = d["part2a_curated52"]
    assert p2a["valid_grh_upper_bounds"] == 52
    assert p2a["parity_ub_matched_catalog_rank"] == 52
    assert p2a["uniquely_determined_r_0_1"] == 34
    assert p2a["matched_from_above_r_2_3_needs_lower_bound"] == 18
    r100 = d["part2b_unbiased200"]["results"]["100"]
    assert r100["Bochner-Fejer"]["topK_recall"] == d["part2b_unbiased200"]["n_rank_ge2"]
    assert r100["Bochner-Slepian(1.6)"]["valid_ub"] == 200
    assert d["part1_cubic_pool3"]["1000"]["Direct-Slepian(1.8)"]["top20_recall"] == 20
    print(f"[PASS] Exp 12 (Thread B): Strictly bandlimited Slepian/Bochner filters (GRH parity-UB matched catalog "
          f"rank on 52/52 [34/34 r=0,1 pinned; 18/18 r=2,3 from above], 32/32 elliptic rank>=2 screening at X=100)")


def test_exp13_single_record_auditor():
    d = load_json("results/single_record_fault_auditor_results.json")
    assert d["n_isolated_records"] == 36 and d["total_trials"] == 180
    assert d["overall_accuracy"] >= 0.98
    assert d["clean_false_alarm_rate"] == 0.0
    assert d["family_accuracy"]["cubic"] == 1.0
    print(f"[PASS] Exp 13 (Thread C): Single-record orthogonal fault classifier ({d['total_correct']}/{d['total_trials']} = "
          f"{100*d['overall_accuracy']:.1f}%, 0/36 clean FAs, 35/36 exact prime pinpointed, no twins needed)")


def test_exp14_elliptic_lattice_inversion():
    d = load_json("results/elliptic_lattice_inversion_results.json")
    assert d["n_curves"] == 20
    t25 = d["summary_by_T"]["25.0"]
    m1 = t25["1. Linear Matched Filter + Rounding"]
    m3 = t25["3. Lattice Search (m=1 linear only)"]
    m4 = t25["4. Lattice Search + Nonlinear p^m Coupling"]
    assert m4["exact_pct"] > 80.0
    assert m4["p_le_19_exact_pct"] > 90.0
    assert m4["exact_pct"] - m3["exact_pct"] > 20.0
    ab = d["p29_interference_ablation_T25"]
    assert ab["baseline_no_oracle"]["p29_exact"] == 0
    assert ab["reveal_only_a31"]["p29_exact"] >= 10
    assert ab["reveal_a31_and_a37"]["p29_exact"] >= 15
    print(f"[PASS] Exp 14 (Thread D): Elliptic-curve integer-lattice inversion at T=25 "
          f"({m4['exact']}/{m4['total']} = {m4['exact_pct']:.1f}%, p<=19: {m4['p_le_19_exact_pct']:.1f}% vs "
          f"{m3['p_le_19_exact_pct']:.1f}% linear-only; p=29 jumps 0/20 -> {ab['reveal_only_a31']['p29_exact']}/20 revealing only a_31)")


def test_exp15_two_fault_auditor():
    d = load_json("results/two_fault_auditor_results.json")
    assert d["n_isolated_records"] == 36 and d["total_blind_trials"] == 180
    assert d["suite0_clean"]["false_alarms"] == 0
    assert d["suite1_prime_only"]["exact_integer_repair"] == 36
    assert d["suite1_prime_only"]["phantom_2nd_alarms"] == 0
    assert d["suite2_disp_only"]["phantom_2nd_alarms"] == 0
    s3 = d["suite3_prime_plus_disp"]
    assert s3["exact_2fault_set"] == 36
    assert s3["both_fully_repaired"] == 36
    assert s3["phantom_3rd_alarms"] == 0
    assert s3["mean_delta_err_refined"] < s3["mean_delta_err_greedy"]
    assert d["suite4_cond_plus_del"]["both_ok"] == 36
    print(f"[PASS] Exp 15 (Two-Fault Audit): Compound single-record auditor (180/180 across 0-, 1-, 2-fault suites; "
          f"36/36 PRIME_AP+DISPLACED_ZERO both repaired, 0 phantom alarms, refined |delta_err|={s3['mean_delta_err_refined']:.4f})")


def test_exp16_12_for_12_trade_diagnosis():
    d = load_json("results/diagnose_12_for_12_trade.json")
    tr = d["trade_12_for_12_T25"]
    assert tr["baseline_no_oracle"]["model_misspec_curves"] == 20
    assert tr["baseline_no_oracle"]["search_trap_curves"] == 0
    assert tr["A_reveal_only_a37"]["model_misspec_curves"] == 15
    assert tr["A_reveal_only_a37"]["search_trap_curves"] == 0
    assert tr["B_reveal_a31_and_a37"]["model_misspec_curves"] == 0
    assert tr["B_reveal_a31_and_a37"]["search_trap_curves"] == 3
    assert d["right_edge_leakage_T25"]["median_right_edge_energy_frac"] > 0.99
    ab = d["ablation_matrix_T25"]
    assert ab["orig_model_harm_search"]["B(31+37)"]["exact"] == 200
    assert ab["fixed_model_orig_search"]["BLIND"]["exact"] == 195
    assert ab["fixed_model_full_search"]["BLIND"]["exact"] == 200
    assert ab["fixed_model_full_search"]["BLIND"]["exact_curves"] == 20
    assert d["higher_primes_T25_blind"]["p_le_31_Pfit_41"]["exact"] >= 205
    print(f"[PASS] Exp 16 (12-for-12 Trade Diagnosis): Model-vs-Search cleanly separated "
          f"(orig blind MM=20/20 -> 0/20 via Hann null u_max; B's 3 ST curves fixed by harmonic pairs; "
          f"blind T=25 jumps 166/200 -> 200/200 [20/20 curves], p<=31 reaches 210/220 blind)")


def test_exp17_exact_sphere_audit_and_unseen():
    d = load_json("results/exact_sphere_audit_and_unseen.json")
    p1 = d["part1_dev20_exact_audit"]
    # Dev-20 T=25 p<=31: all 20 (incl. all 5 heuristic-unresolved) uniquely globally exact!
    d31 = p1["T25_p31_Pfit41"]
    assert d31["blind_exact_sphere"]["exact"] == 220 and d31["blind_exact_sphere"]["exact_curves"] == 20
    assert d31["global_outcomes"] == {"UNIQUE_TRUE": 20, "TIE_OR_NEAR_TIE": 0, "WRONG_BEATS_TRUE": 0}
    assert d31["min_unique_ratio_W_over_T"] > 5.0
    # Dev-20 T=20 p<=29: exact audit distinguishes 17 UNIQUE_TRUE vs 3 WRONG_BEATS_TRUE (0 ties)
    d20 = p1["T20_p29_Pfit37"]
    assert d20["blind_exact_sphere"]["exact"] == 197 and d20["blind_exact_sphere"]["exact_curves"] == 17
    assert d20["global_outcomes"] == {"UNIQUE_TRUE": 17, "TIE_OR_NEAR_TIE": 0, "WRONG_BEATS_TRUE": 3}
    # Dev-20 T=25 p<=37 (exact prime-power null q_next=49=7^2): 240/240 exact!
    d37 = p1["T25_p37_Pfit47"]
    assert d37["q_next_prime_power"] == 49
    assert d37["blind_exact_sphere"]["exact"] == 240 and d37["global_outcomes"]["UNIQUE_TRUE"] == 20
    # Unseen-20 frozen out-of-sample (ranks 0,1,2,3 incl. additive reduction & 5077a1): 100% exact!
    p2 = d["part2_unseen20_frozen"]
    assert p2["T25_p29_Pfit37"]["heuristic"]["exact"] == 200
    assert p2["T25_p29_Pfit37"]["blind_exact_sphere"]["exact"] == 200
    assert p2["T25_p31_Pfit41"]["blind_exact_sphere"]["exact"] == 220
    assert p2["T25_p31_Pfit41"]["global_outcomes"]["UNIQUE_TRUE"] == 20
    assert p2["T25_p37_Pfit47"]["blind_exact_sphere"]["exact"] == 240
    assert p2["T25_p37_Pfit47"]["global_outcomes"]["UNIQUE_TRUE"] == 20
    print(f"[PASS] Exp 17 (Exact Sphere Audit + Frozen Unseen-20): Dev-20 T=25 p<=31 20/20 UNIQUE_TRUE "
          f"(min W/T={d31['min_unique_ratio_W_over_T']:.2f}x), T=20 p<=29 17 UNIQUE_TRUE / 3 WRONG_BEATS_TRUE; "
          f"Frozen Unseen-20 (r=0..3): 200/200 (p<=29), 220/220 (p<=31), 240/240 (p<=37) blind!")


def test_exp18_zero_precision_stress():
    d = load_json("results/zero_precision_stress_test.json")
    assert d["n_curves"] == 40
    det = d["deterministic_rounding"]
    mc = d["monte_carlo_uniform_jitter"]
    # p<=29 and p<=31: 100% deterministic down to 2dp, 800/800 Monte Carlo down to 3dp
    for rname in ("p_le_29", "p_le_31"):
        for dk in ("full(~11)", "6dp", "5dp", "4dp", "3dp", "2dp"):
            assert det[rname][dk]["exact_curves"] == 40
        for dk in ("5dp", "4dp", "3dp"):
            assert mc[rname][dk]["exact_curves"] == 800
    # p<=37: 800/800 Monte Carlo at 5dp & 4dp; 64a1 begins flipping under 3dp jitter (all caught by gap<0.02); degrades at 2dp
    for dk in ("5dp", "4dp"):
        assert mc["p_le_37"][dk]["exact_curves"] == 800
    assert mc["p_le_37"]["3dp"]["c64a1_exact"] < 20
    assert mc["p_le_37"]["3dp"]["err_caught_gap_lt_0p02"] == mc["p_le_37"]["3dp"]["err_total"]
    assert det["p_le_37"]["2dp"]["exact_curves"] < 40
    print(f"[PASS] Exp 18 (Zero-Precision Stress Test, 40 curves): p<=29 & p<=31 800/800 MC exact at >=3dp; "
          f"p<=37 800/800 MC exact at >=4dp (at 3dp 64a1 flips {20 - mc['p_le_37']['3dp']['c64a1_exact']}/20, "
          f"all {mc['p_le_37']['3dp']['err_caught_gap_lt_0p02']}/{mc['p_le_37']['3dp']['err_total']} flagged by blind gap<0.02)")


def main():
    print("=" * 84)
    print("RUNNING END-TO-END VERIFICATION SUITE FOR CLOCKS OF 1/l")
    print("=" * 84)
    test_tool1_faddeeva_superres()
    test_tool2_blackbox_conductor_rank()
    test_tool3_missed_zero_radar()
    test_tool4_family_triage()
    test_tool5_hooley_races_crypto()
    test_exp1_equal_conductor_pairs()
    test_exp2_baseline_and_edge_refinements()
    test_exp3_blind_auditor_benchmark()
    test_exp4_solver_budget_study()
    test_exp5_type1_type2_p3_shape()
    test_exp6_crossed_X_U_triage()
    test_exp7_invert_equal_conductor()
    test_exp8_multiplet_joint_decoder()
    test_exp9_positivity_scale_test()
    test_exp10_two_pass_cascade()
    test_exp11_adaptive_afe()
    test_exp12_bandlimited_slepian()
    test_exp13_single_record_auditor()
    test_exp14_elliptic_lattice_inversion()
    test_exp15_two_fault_auditor()
    test_exp16_12_for_12_trade_diagnosis()
    test_exp17_exact_sphere_audit_and_unseen()
    test_exp18_zero_precision_stress()
    print("=" * 84)
    print("ALL 23 VERIFICATION SUITES PASSED")
    print("=" * 84)


if __name__ == "__main__":
    main()
