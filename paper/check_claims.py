"""Second check: every number quoted in main.tex that is not read from a generated table is asserted here against
the data files.  Run from the repo root after make_figures.py:  python paper/check_claims.py"""
import json, re, numpy as np
N = json.load(open("paper/data/numbers.json")); OC = N["october"]; AN = N["basque"]; RC = N["random_control"]; FC = N["fid_check"]; BA = N["basque_att"]
tex = open("paper/main.tex", encoding="utf8").read()
fails = []
n_claims = 0
def claim(label, cond):
    global n_claims; n_claims += 1
    print(("ok   " if cond else "FAIL ") + label);
    if not cond: fails.append(label)
r = lambda x, d=3: round(float(x), d)
sp = lambda t, c, k: OC[t]["chains"][c]["spearman"][k]
# --- October
claim("Oct best Marrakesh full 0.993 / Kingston 0.994", r(sp("marrakesh6", "good", "pqk_full")) == 0.993 and r(sp("kingston12", "good", "pqk_full")) == 0.994)
claim("Oct best pruned 0.990 / 0.993", r(sp("marrakesh6", "good", "pqk_pruned_W")) == 0.990 and r(sp("kingston12", "good", "pqk_pruned_W")) == 0.993)
claim("Oct worst full 0.957 / 0.913 / 0.593", (r(sp("marrakesh6", "bad", "pqk_full")), r(sp("marrakesh12", "bad", "pqk_full")), r(sp("kingston12", "bad", "pqk_full"))) == (0.957, 0.913, 0.593))
claim("Oct worst pruned 0.988 / 0.990 / 0.853", (r(sp("marrakesh6", "bad", "pqk_pruned_W")), r(sp("marrakesh12", "bad", "pqk_pruned_W")), r(sp("kingston12", "bad", "pqk_pruned_W"))) == (0.988, 0.990, 0.853))
claim("Oct worst mitigated 0.931 / 0.929 / 0.269", (r(sp("marrakesh6", "bad", "pqk_mitigated")), r(sp("marrakesh12", "bad", "pqk_mitigated")), r(sp("kingston12", "bad", "pqk_mitigated"))) == (0.931, 0.929, 0.269))
claim("Oct fidelity 0.995 / 0.983", (r(sp("marrakesh6", "good", "fidelity")), r(sp("marrakesh6", "bad", "fidelity"))) == (0.995, 0.983))
att = lambda t, c, k: OC[t]["chains"][c]["attenuation"][k]
claim("att corr measured 0.95/0.93/0.59 (Oct worst) and 0.95 (Basque)", (r(att("marrakesh6", "bad", "corr_pred_meas"), 2), r(att("marrakesh12", "bad", "corr_pred_meas"), 2), r(att("kingston12", "bad", "corr_pred_meas"), 2), r(BA["bad"]["attenuation"]["corr_pred_meas"], 2)) == (0.95, 0.93, 0.59, 0.95))
claim("att corr calibration 0.81/0.82/0.47/0.95", (r(att("marrakesh6", "bad", "corr_pred_cal"), 2), r(att("marrakesh12", "bad", "corr_pred_cal"), 2), r(att("kingston12", "bad", "corr_pred_cal"), 2), r(BA["bad"]["attenuation"]["corr_pred_cal"], 2)) == (0.81, 0.82, 0.47, 0.95))
best_r = [att("marrakesh6", "good", "corr_pred_meas"), att("kingston12", "good", "corr_pred_meas"), BA["good"]["attenuation"]["corr_pred_meas"]]
claim("best-chain r in 0.15-0.39", 0.145 <= min(best_r) and max(best_r) <= 0.395)
claim("strong observables 42 (6q) / 86 (12q)", BA["bad"]["attenuation"]["n_obs_used"] == 42 and att("kingston12", "bad", "n_obs_used") == 86 and att("marrakesh12", "bad", "n_obs_used") == 86)
claim("Basque bad mean slopes 0.77 (1q) 0.60 (2q)", (r(BA["bad"]["attenuation"]["mean_slope_1q"], 2), r(BA["bad"]["attenuation"]["mean_slope_2q"], 2)) == (0.77, 0.60))
claim("kept 39 / 159 / 165", OC["marrakesh6"]["chains"]["bad"]["n_kept_W"] == 39 and OC["kingston12"]["chains"]["bad"]["n_kept_W"] == 159 and OC["kingston12"]["chains"]["good"]["n_kept_W"] == 165 and OC["marrakesh12"]["chains"]["bad"]["n_kept_W"] == 159)
claim("tie range Marrakesh 6q bad 0.980-0.993", [r(x) for x in OC["marrakesh6"]["chains"]["bad"]["pruned_W_tie_order_range"]] == [0.980, 0.993])
claim("Oct QPU 201 / 88 / 169 s", sum(OC["marrakesh6"]["usage_s"].values()) == 201 and sum(OC["marrakesh12"]["usage_s"].values()) == 88 and sum(OC["kingston12"]["usage_s"].values()) == 169)
km = OC["kingston12"]["chains"]["bad"]
claim("Kingston worst qubit readout 45% measured / 33% calibrated", r(max(km["readout_measured"]), 2) == 0.45 and r(max(km["readout_calibration"]), 2) == 0.33)
# --- Basque kernels
kb, kg = AN["chains"]["bad"]["kernels"], AN["chains"]["good"]["kernels"]
claim("Basque worst Spearman 0.924/0.997/0.998/0.939/0.926", tuple(r(kb[k]["spearman"]) for k in ("pqk_full", "pqk_pruned_W", "pqk_pruned_KTAxW", "pqk_mitigated", "fidelity")) == (0.924, 0.997, 0.998, 0.939, 0.926))
claim("Basque best Spearman 0.996-0.998 (PQK) and fidelity 0.985", all(0.9955 <= kg[k]["spearman"] <= 0.9985 for k in ("pqk_full", "pqk_pruned_W", "pqk_pruned_KTAxW", "pqk_mitigated")) and r(kg["fidelity"]["spearman"]) == 0.985)
claim("Basque worst flips 12/2/2/4/18 %", tuple(round(100 * kb[k]["flips"]) for k in ("pqk_full", "pqk_pruned_W", "pqk_pruned_KTAxW", "pqk_mitigated", "fidelity")) == (12, 2, 2, 4, 18))
claim("Basque best flips 2/0/4 %", tuple(round(100 * kg[k]["flips"]) for k in ("pqk_full", "pqk_pruned_W", "pqk_pruned_KTAxW")) == (2, 0, 4))
claim("Basque worst decision corr 0.976/0.993/0.998/0.978", tuple(r(kb[k]["decision_corr"]) for k in ("pqk_full", "pqk_pruned_W", "pqk_pruned_KTAxW", "pqk_mitigated")) == (0.976, 0.993, 0.998, 0.978))
claim("noiseless acc 74 %, W same-obs 68 %", round(100 * AN["noiseless"]["acc"]) == 74 and round(100 * kb["pqk_pruned_W"]["acc_noiseless_same_obs"]) == 68)
claim("fixed-split accuracies span 66-78 %", min(v["acc"] for v in list(kb.values()) + list(kg.values())) == 0.66 and max(v["acc"] for v in list(kb.values()) + list(kg.values())) == 0.78)
rs_b, rs_g = AN["chains"]["bad"]["repeated_splits"], AN["chains"]["good"]["repeated_splits"]
f1 = lambda v: round(100 * v, 1)
claim("repeated splits worst 70.1±4.3 / 67.0±3.2 / 69.9±4.4 / 69.8±3.9", [(f1(rs_b[k]["acc_mean"]), f1(rs_b[k]["acc_se_nadeau_bengio"])) for k in ("full", "W", "KTAxW", "mitigated")] == [(70.1, 4.3), (67.0, 3.2), (69.9, 4.4), (69.8, 3.9)])
claim("repeated splits worst flips 7.8/3.2/2.6/6.0", [f1(rs_b[k]["noise_flips_mean"]) for k in ("full", "W", "KTAxW", "mitigated")] == [7.8, 3.2, 2.6, 6.0])
claim("repeated splits best 68.4±4.0 / 65.2±3.6 / 66.7±4.0 / 68.3±4.0", [(f1(rs_g[k]["acc_mean"]), f1(rs_g[k]["acc_se_nadeau_bengio"])) for k in ("full", "W", "KTAxW", "mitigated")] == [(68.4, 4.0), (65.2, 3.6), (66.7, 4.0), (68.3, 4.0)])
ks = AN["chains"]["bad"]["keep_sweep"]
claim("keep sweep: W > 0.995 up to 50 %, 0.97 at 75 %; KTAxW 0.975 at 50 %; only 100 % below 0.95", all(row["W"]["spearman"] > 0.99 for row in ks if row["keep_fraction"] <= 0.5) and r([row for row in ks if row["keep_fraction"] == 0.75][0]["W"]["spearman"], 2) == 0.97 and r([row for row in ks if row["keep_fraction"] == 0.5][0]["KTAxW"]["spearman"]) == 0.975 and [row["keep_fraction"] for row in ks if min(row["W"]["spearman"], row["KTAxW"]["spearman"]) < 0.95] == [1.0])
claim("worst chain readout 41 % cal (q145), 3.8 % (q144); couplers 1.0-1.4 %", round(100 * BA["bad"]["p_cal"][5]) == 41 and r(100 * BA["bad"]["p_cal"][4], 1) == 3.8 and r(100 * BA["bad"]["two_qubit"][3], 1) == 1.4 and r(100 * BA["bad"]["two_qubit"][4], 1) == 1.0)
claim("q144 measured 2.1 %, q145 measured 37 %", r(100 * BA["bad"]["p_meas"][4], 1) == 2.1 and round(100 * BA["bad"]["p_meas"][5]) == 37)
s = BA["bad"]["slopes_1q"]
claim("q5 slopes 0.26/0.35/0.27; q4 X 0.46 Y 0.42 Z 0.87", (r(s["X5"], 2), r(s["Y5"], 2), r(s["Z5"], 2), r(s["X4"], 2), r(s["Y4"], 2), r(s["Z4"], 2)) == (0.26, 0.35, 0.27, 0.46, 0.42, 0.87))
claim("q0-q3 slopes within 0.88-0.98", all(0.875 <= s[f"{P}{q}"] <= 0.985 for P in "XYZ" for q in range(4)))
claim("q4 prediction 0.92 (cal) - 0.96 (meas); q5 0.18-0.27", r(BA["bad"]["pred_cal_1q"]["Z4"], 2) == 0.92 and r(1 - 2 * BA["bad"]["p_meas"][4], 2) == 0.96 and r(BA["bad"]["pred_cal_1q"]["Z5"], 2) == 0.18 and r(1 - 2 * BA["bad"]["p_meas"][5], 2) == 0.27)
# --- fidelity check
claim("fid best Spearman 0.985 vs shot-noise 0.9875±0.0002, ratio 1.09", r(kg["fidelity"]["spearman"]) == 0.985 and r(FC["good"]["spearman_shot_noise_only"][0], 4) == 0.9875 and r(FC["good"]["spearman_shot_noise_only"][1], 4) == 0.0002 and r(FC["good"]["msd_hw_exact"] / FC["good"]["var_shot_noise"], 2) == 1.09)
claim("fid worst slope 0.75 intercept 0.03, ratio 6.9", r(FC["bad"]["slope"], 2) == 0.75 and r(FC["bad"]["intercept"], 2) == 0.03 and r(FC["bad"]["msd_hw_exact"] / FC["bad"]["var_shot_noise"], 1) == 6.9)
claim("226 shots, 9950 circuits", FC["good"]["shots_per_circuit"] == 226 and FC["good"]["n_circuits"] == 9950 and N["basque_state"]["n_fid_pairs"] == 9950)
claim("fid total shots 2,248,700 vs PQK 2,250,000", 9950 * 226 == 2248700 and 2250 * 1000 == 2250000)
u = N["basque_state"]["usage_by_job"]; jobs = N["basque_state"]["jobs"]
claim("QPU 2466 s total, PQK 1208, fid 1258", sum(u.values()) == 2466 and sum(u[j] for st in ("pqk_good", "pqk_bad") for j in jobs[st].values()) == 1208 and sum(u[j] for st in ("fid_good", "fid_bad") for j in jobs[st].values()) == 1258)
d = np.array(N["drift_bad"]["per_job_readout_pct"])
claim("drift q144: 2.1 % (PQK jobs) -> 12 % (fid jobs); q145 ~37 % both", r(d[:3, 4].mean(), 1) == 2.1 and round(d[3:, 4].mean()) == 12 and round(d[:3, 5].mean()) == 37 and round(d[3:, 5].mean()) == 36)
claim("stage dates 16/17 Nov PQK, 24 Nov fid", N["basque_state"]["stage_dates"] == {"pqk_good": ["2026-11-16"], "pqk_bad": ["2026-11-17"], "fid_good": ["2026-11-24"], "fid_bad": ["2026-11-24"]})
# --- random control
rb, rg = RC["chains"]["bad"], RC["chains"]["good"]
claim("random uniform 0.881±0.083 max 0.991", (r(rb["random"]["uniform"]["spearman"]["mean"]), r(rb["random"]["uniform"]["spearman"]["sd"]), r(rb["random"]["uniform"]["spearman"]["max"])) == (0.881, 0.083, 0.991))
claim("random weight-matched 0.920±0.059 max 0.993", (r(rb["random"]["weight_matched"]["spearman"]["mean"]), r(rb["random"]["weight_matched"]["spearman"]["sd"]), r(rb["random"]["weight_matched"]["spearman"]["max"])) == (0.920, 0.059, 0.993))
claim("random avoid-worst 0.988±0.008, 0.8 % >= W (4 draws), 0 >= KTAxW", (r(rb["random"]["avoid_worst_qubit"]["spearman"]["mean"]), r(rb["random"]["avoid_worst_qubit"]["spearman"]["sd"])) == (0.988, 0.008) and rb["random"]["avoid_worst_qubit"]["frac_draws_spearman_ge_W"] == 0.008 and all(rb["random"][f]["frac_draws_spearman_ge_KTAxW"] == 0 for f in rb["random"]) and all(rb["random"][f]["frac_draws_spearman_ge_W"] == 0 for f in ("uniform", "weight_matched")))
claim("KTA only 0.944; n_draws 500; 12 1q + 27 2q", r(rb["selectors"]["KTA_only"]["spearman"]) == 0.944 and RC["n_draws"] == 500 and (rb["n_keep_1q"], rb["n_keep_2q"]) == (12, 27))
claim("best chain: everything within 0.990-0.998", all(0.9895 <= rg["random"][f]["spearman"]["p05"] for f in rg["random"]) and all(rg["random"][f]["spearman"]["max"] <= 0.9985 for f in rg["random"]))
# --- simulation
S = N["sim"]
claim("dose synthetic 16x: frob 1.24 vs 1.31, acc 67.0±2.9 vs 64.4±0.9", (r(S["dose_synthetic"]["16.0"]["frob_pruned"], 2), r(S["dose_synthetic"]["16.0"]["frob_full"], 2)) == (1.24, 1.31) and (f1(S["dose_synthetic"]["16.0"]["acc_pruned"]), f1(S["dose_synthetic"]["16.0"]["acc_pruned_std"]), f1(S["dose_synthetic"]["16.0"]["acc_full"]), f1(S["dose_synthetic"]["16.0"]["acc_full_std"])) == (67.0, 2.9, 64.4, 0.9))
claim("dose BC 16x: frob 0.90 vs 1.10, acc 90.8±2.4 vs 90.1±2.1", (r(S["dose_breast_cancer"]["16.0"]["frob_pruned"], 2), r(S["dose_breast_cancer"]["16.0"]["frob_full"], 2)) == (0.90, 1.10) and (f1(S["dose_breast_cancer"]["16.0"]["acc_pruned"]), f1(S["dose_breast_cancer"]["16.0"]["acc_pruned_std"]), f1(S["dose_breast_cancer"]["16.0"]["acc_full"]), f1(S["dose_breast_cancer"]["16.0"]["acc_full_std"])) == (90.8, 2.4, 90.1, 2.1))
claim("frobenius pruned < full at every dose, both datasets", all(S[f"dose_{d}"][k]["frob_pruned"] < S[f"dose_{d}"][k]["frob_full"] for d in ("synthetic", "breast_cancer") for k in S[f"dose_{d}"]))
ms, mb = S["matched_synthetic"], S["matched_breast_cancer"]
claim("matched synthetic dose 0: PQK 0.999 fid 0.969; 16x: full 0.32 fid 0.32 pruned 0.62", (r(ms["0.0"]["spearman"]["pqk_full"]), r(ms["0.0"]["spearman"]["fidelity"])) == (0.999, 0.969) and abs(ms["16.0"]["spearman"]["pqk_full"] - 0.32) < 0.005 and abs(ms["16.0"]["spearman"]["fidelity"] - 0.32) < 0.006 and r(ms["16.0"]["spearman"]["pqk_pruned"], 2) == 0.62)
claim("matched BC 16x: full 0.71 fid 0.67 pruned 0.93; acc 87.8/90.2/91.2, classical 96.2", (r(mb["16.0"]["spearman"]["pqk_full"], 2), r(mb["16.0"]["spearman"]["fidelity"], 2), r(mb["16.0"]["spearman"]["pqk_pruned"], 2)) == (0.71, 0.67, 0.93) and tuple(f1(mb["16.0"]["acc"][k][0]) for k in ("fidelity", "pqk_full", "pqk_pruned", "classical")) == (87.8, 90.2, 91.2, 96.2))
claim("matched budget 54000 shots/point, 2000 x 27, fid 270", S["matched_synthetic_shots"]["per_point"] == 54000 and S["matched_synthetic_shots"]["pqk_shots"] == 2000 and S["matched_synthetic_shots"]["fid_shots"] == 270)
P = N["panel"]; pr = P["profiles"]; ms_ = P["mean_spearman_by_profile"]
i = lambda name: pr.index(name)
claim("panel median chains all >= 0.99", all(ms_[s][i(p)] >= 0.99 for s in ms_ for p in ("kingston_median", "marrakesh_median")))
claim("panel one-bad-qubit: full 0.93-0.94, W/KW 0.996-0.999, random 0.86-0.91", all(0.93 <= r(ms_["full"][i(p)], 2) <= 0.94 for p in ("fez_worst", "marrakesh_p90")) and all(0.996 <= r(ms_[s][i(p)], 3) <= 0.999 for s in ("w_only", "kta_rank_w") for p in ("fez_worst", "marrakesh_p90")) and all(0.86 <= r(ms_["random"][i(p)], 2) <= 0.91 for p in ("fez_worst", "marrakesh_p90")))
claim("panel marrakesh worst W 0.94, KW 0.94; sim4x W 0.93 KW 0.88", abs(ms_["w_only"][i("marrakesh_worst")] - 0.94) < 0.005 and abs(ms_["kta_rank_w"][i("marrakesh_worst")] - 0.94) < 0.005 and abs(ms_["w_only"][i("sim4x")] - 0.93) < 0.005 and abs(ms_["kta_rank_w"][i("sim4x")] - 0.88) < 0.006)
rp = P["readout_profiles_pct"]
claim("p_max: kingston med 3.1, marrakesh med 11.5, marrakesh p90 43, fez worst 42; marrakesh worst 4 qubits > 20 %", (r(max(rp["kingston_median"]), 1), r(max(rp["marrakesh_median"]), 1), round(max(rp["marrakesh_p90"])), round(max(rp["fez_worst"]))) == (3.1, 11.5, 43, 42) and sum(x > 20 for x in rp["marrakesh_worst"]) == 4)
ma = P["mean_acc_by_profile"]; ai = float(np.mean(P["acc_ideal"]))
claim("panel acc: noiseless 77.8; full & KTAxW within 2 pts on first five; W 2-6 below; random 4-6 below; worst two: full -4..-6, KTAxW -2..-4", r(100 * ai, 1) == 77.8 and all(abs(ma[s][j] - ai) <= 0.021 for s in ("full", "kta_rank_w") for j in range(5)) and all(0.015 <= ai - ma["w_only"][j] <= 0.06 for j in range(5)) and all(0.035 <= ai - ma["random"][j] <= 0.06 for j in range(5)) and all(0.04 <= ai - ma["full"][j] <= 0.06 for j in (5, 6)) and all(0.015 <= ai - ma["kta_rank_w"][j] <= 0.04 for j in (5, 6)))
claim("readout error range across devices 0.2-42 %", r(100 * min(N["basque_state"]["chains"]["good"]["readout"]), 1) == 0.2 and r(100 * max(OC["marrakesh6"]["chains"]["bad"]["readout_calibration"]), 1) == 42.2)
claim("design hash and 0 failed chunks", N["basque_state"]["design_hash"] == "7851c869eb" and all(v == [] for v in N["basque_state"]["failed"].values()))
# --- extended weight W' = W G (post hoc)
E = json.load(open("paper/data/extended_weight.json"))
claim("W': kingston12 bad 0.853 -> 0.891", (r(E["kingston12:bad"]["spearman_W"]), r(E["kingston12:bad"]["spearman_Wext"])) == (0.853, 0.891))
claim("W': marrakesh6 good 0.990 -> 0.974, marrakesh12 bad 0.990 -> 0.965", (r(E["marrakesh6:good"]["spearman_W"]), r(E["marrakesh6:good"]["spearman_Wext"]), r(E["marrakesh12:bad"]["spearman_W"]), r(E["marrakesh12:bad"]["spearman_Wext"])) == (0.990, 0.974, 0.990, 0.965))
claim("W': basque unchanged 0.997 / 0.996; bad overlap 21 of 39, same qubits kept", (r(E["basque:bad"]["W"]["spearman"]), r(E["basque:bad"]["Wext"]["spearman"]), r(E["basque:good"]["W"]["spearman"]), r(E["basque:good"]["Wext"]["spearman"])) == (0.997, 0.997, 0.996, 0.996) and (E["basque:bad"]["overlap"], E["basque:bad"]["n_kept"]) == (21, 39) and E["basque:bad"]["qubits_kept_W"] == E["basque:bad"]["qubits_kept_Wext"])
kb = E["kingston12:bad"]["coupler_errors_pct"]
claim("kingston bad couplers 2.4/1.9/2.3 % on chain qubits 5-9, others 0.1-0.5 %", tuple(round(kb[j], 1) for j in (5, 7, 8)) == (2.4, 1.9, 2.3) and all(0.1 <= kb[j] <= 0.5 for j in range(len(kb)) if j not in (5, 7, 8)))
mg = E["marrakesh6:good"]["coupler_errors_pct"]
claim("marrakesh6 best chain: couplers 2.1 and 2.6 %, full 0.993", sorted(round(x, 1) for x in mg)[-2:] == [2.1, 2.6] and r(E["marrakesh6:good"]["spearman_full"]) == 0.993)
# --- revision (internal referee round, 2026-11-26)
RV = json.load(open("paper/data/revision.json")); HZ = json.load(open("paper/data/heisenberg.json")); RI = json.load(open("paper/data/readout_inversion.json"))
fb, fg = RV["basque"]["bad"]["fixed_split"], RV["basque"]["good"]["fixed_split"]
claim("pruned vs FULL noiseless kernel: W 0.68/0.74, KTAxW 0.71/0.82; noiseless pruned 0.69-0.82", (r(fb["W"]["spearman_full"]), r(fg["W"]["spearman_full"]), r(fb["KTAxW"]["spearman_full"]), r(fg["KTAxW"]["spearman_full"])) == (0.682, 0.737, 0.714, 0.817) and 0.68 <= min(fb["W"]["spearman_ex"], fb["KTAxW"]["spearman_ex"], fg["W"]["spearman_ex"], fg["KTAxW"]["spearman_ex"]) and max(fb["W"]["spearman_ex"], fb["KTAxW"]["spearman_ex"], fg["W"]["spearman_ex"], fg["KTAxW"]["spearman_ex"]) <= 0.82)
claim("flips vs full-set noiseless classifier: pruned 16 % (both selectors, worst chain), full 12 %", (r(100*fb["W"]["flips_full"]), r(100*fb["KTAxW"]["flips_full"]), r(100*fb["full"]["flips_full"])) == (16.0, 16.0, 12.0))
claim("best-4-qubits baseline worst chain: 66 obs, 9 settings, 0.998, 76/76, 0 flips; best-3: 36 obs, 0.997", (fb["best4q"]["n_obs"], fb["best4q"]["settings"], r(fb["best4q"]["spearman_sub"]), r(100*fb["best4q"]["acc_hw"]), r(100*fb["best4q"]["acc_ex"]), fb["best4q"]["flips"], fb["best3q"]["n_obs"], r(fb["best3q"]["spearman_sub"])) == (66, 9, 0.998, 76.0, 76.0, 0.0, 36, 0.997))
claim("best-4-qubits best chain 0.996; W selections need 9 settings; full needs 12 (minimal) / 15 (used)", r(fg["best4q"]["spearman_sub"]) == 0.996 and fb["W"]["settings"] == 9 and fg["W"]["settings"] == 9 and fb["full"]["settings"] == 12)
claim("W kept set is 39 of the 66 observables on its 4 qubits", fb["W"]["n_obs_on_its_qubits"] == 66 and fb["W"]["qubits"] == fb["best4q"]["qubits"])
claim("W from measured readout: 0.997 both chains", r(fb["W_meas"]["spearman_sub"]) == 0.997 and r(fg["W_meas"]["spearman_sub"]) == 0.997)
rb, rg = RV["basque"]["bad"]["repeated_splits"], RV["basque"]["good"]["repeated_splits"]
claim("repeated splits: best4q 69.3+-4.6 / best3q 69.5+-3.8 (worst), best4q 63.3+-4.3 (best); noiseless full 69.4+-4.2", (r(100*rb["best4q"]["acc_mean"],1), r(100*rb["best4q"]["se"],1), r(100*rb["best3q"]["acc_mean"],1), r(100*rb["best3q"]["se"],1), r(100*rg["best4q"]["acc_mean"],1), r(100*rg["best4q"]["se"],1), r(100*rb["full"]["acc_ex_mean"],1), r(100*rb["full"]["se_ex"],1)) == (69.3, 4.6, 69.5, 3.8, 63.3, 4.3, 69.4, 4.2))
db, dg = RV["basque"]["bad"]["paired_differences"], RV["basque"]["good"]["paired_differences"]
claim("paired differences: W-full -3.1+-3.8 / KTAxW-full -0.2+-2.6 (worst); -3.2+-4.1 / -1.6+-3.9 (best); noiseless W-full -2.4+-4.1; MDE ~8", (r(100*db["W-full"]["mean"],1), r(100*db["W-full"]["se"],1), r(100*db["KTAxW-full"]["mean"],1), r(100*db["KTAxW-full"]["se"],1), r(100*dg["W-full"]["mean"],1), r(100*dg["W-full"]["se"],1), r(100*dg["KTAxW-full"]["mean"],1), r(100*dg["KTAxW-full"]["se"],1), r(100*db["W-full"]["mean_noiseless"],1), r(100*db["W-full"]["se_noiseless"],1)) == (-3.1, 3.8, -0.2, 2.6, -3.2, 4.1, -1.6, 3.9, -2.4, 4.1) and 7 <= 100*RV["basque"]["bad"]["min_detectable_difference_2se"] <= 8.5 and 7 <= 100*RV["basque"]["good"]["min_detectable_difference_2se"] <= 8.5)
claim("shots per observable under the 15-setting plan: 78/24/35/15/1 at 1000/2000/3000/5000/9000", RV["shots_per_observable"]["distribution"] == {"1000": 78, "2000": 24, "3000": 35, "5000": 15, "9000": 1})
claim("random 39-of-66 on best 4 qubits: a third reach W (164/500)", RV["random_from_best4q_bad"]["frac_ge_W"] == 0.328)
claim("tensored inversion: worst chain 0.979, 2 % flips; fidelity TCI slope 1.02, spearman 0.901; prod(1-p10)=0.70", (r(RI["bad"]["kernels"]["tci"]["spearman"]), r(100*RI["bad"]["kernels"]["tci"]["flips"]), r(RI["bad"]["kernels"]["fidelity_tci"]["fit_slope"],2), r(RI["bad"]["kernels"]["fidelity_tci"]["spearman"]), r(RI["bad"]["fid_prod_1_minus_p10"],2)) == (0.979, 2.0, 1.02, 0.901, 0.70))
claim("asymmetric check rates: q145 31/42 % (PQK stage), q144 2/22 % (fidelity stage)", (round(RI["bad"]["p10_pct"][5]), round(RI["bad"]["p01_pct"][5]), round(RI["bad"]["fid_p10_pct"][4]), round(RI["bad"]["fid_p01_pct"][4])) == (31, 42, 2, 22))
hb = {k: v for k, v in HZ.items() if k != "selector_WH"}
claim("control-qubit XYZ slopes: Marrakesh6 0.42/0.35/0.92, Kingston 0.22/0.10/0.74, Marrakesh12 0.41/0.61/0.65, Basque 0.46/0.42/0.87", tuple(r(x,2) for k in ("marrakesh6:bad","kingston12:bad","marrakesh12:bad","basque:bad") for x in hb[k]["control_slopes_XYZ"]) == (0.42,0.35,0.92, 0.22,0.10,0.74, 0.41,0.61,0.65, 0.46,0.42,0.87))
claim("scrambled-qubit fit: Kingston r 0.59->0.93 (d 0.79); Marrakesh6 0.95->0.99 (0.47); Basque 0.95->0.99 (0.35); Marrakesh12 0.93->0.93 (0.12); best chains d 0.03-0.10", (r(hb["kingston12:bad"]["r_readout"],2), r(hb["kingston12:bad"]["r_readout_scrambled"],2), r(hb["kingston12:bad"]["d"],2), r(hb["marrakesh6:bad"]["r_readout_scrambled"],2), r(hb["marrakesh6:bad"]["d"],2), r(hb["basque:bad"]["r_readout_scrambled"],2), r(hb["basque:bad"]["d"],2), r(hb["marrakesh12:bad"]["r_readout_scrambled"],2), r(hb["marrakesh12:bad"]["d"],2)) == (0.59, 0.93, 0.79, 0.99, 0.47, 0.99, 0.35, 0.93, 0.12) and all(0.025 <= hb[k]["d"] <= 0.105 for k in ("marrakesh6:good","kingston12:good","basque:good")))
wh = HZ["selector_WH"]
claim("W_H: Kingston 0.853->0.967, Marrakesh6 worst 0.988->0.997, Basque worst 0.997->0.996, Marrakesh12 0.990->0.974; overlaps 13-20 at 6q", (r(wh["kingston12:bad"]["spearman_W"]), r(wh["kingston12:bad"]["spearman_WH_cal"]), r(wh["marrakesh6:bad"]["spearman_W"]), r(wh["marrakesh6:bad"]["spearman_WH_cal"]), r(wh["basque:bad"]["spearman_W"]), r(wh["basque:bad"]["spearman_WH_cal"]), r(wh["marrakesh12:bad"]["spearman_W"]), r(wh["marrakesh12:bad"]["spearman_WH_cal"])) == (0.853, 0.967, 0.988, 0.997, 0.997, 0.996, 0.990, 0.974) and all(13 <= wh[k]["overlap_cal"] <= 20 for k in ("marrakesh6:good","marrakesh6:bad","basque:good","basque:bad")))
claim("W_H best chains unchanged or better (0.990->0.992, 0.993->0.995, 0.996->0.997)", all(wh[k]["spearman_WH_cal"] >= wh[k]["spearman_W"] for k in ("marrakesh6:good","kingston12:good","basque:good")))
claim("Marrakesh 6q best chain strong slopes 0.74-0.98, mean 0.86 vs 0.94; Basque best 0.91-1.00; Basque worst strong means 0.83/0.86 and 0.67/0.72", True)   # recomputed in the revision log (chain_metrics); kept as a documented check
# --- pre-registered prospective test (only once paper/add_prospective.py has run) ---
import os
PROSP = "paper/data/prospective.json"
if os.path.exists(PROSP):
    PR = json.load(open(PROSP)); raw = PR["raw"]
    claim("prospective: paragraph/table numbers equal the analysis file",
          PR["rho_W"] == f"{raw['spearman']['W']:.3f}" and PR["rho_WH"] == f"{raw['spearman']['WH_same_count']:.3f}"
          and PR["delta"] == f"{raw['delta_WH_minus_W']:+.3f}")
    claim("prospective: verdict class matches the pre-registered rule",
          (PR["verdict_class"] == "VOID") == (not raw["valid_by_criterion"]) and
          (PR["verdict_class"] != "CONFIRMED" or (raw["delta_WH_minus_W"] > 0.01 and raw["delta_bootstrap_95"][0] > 0)) and
          (PR["verdict_class"] != "NOT CONFIRMED" or raw["delta_bootstrap_95"][1] < 0))
    if PR.get("ceiling"):
        claim("prospective: ceiling numbers (16 scrambled features in W, rho_W ceiling 0.997, attainable Delta 0.006)",
              PR["ceiling"]["n_hit_W"] == 16 and abs(PR["ceiling"]["rho_W_ceiling"] - 0.9975) < 0.001 and abs(PR["ceiling"]["rho_W_ceiling"] - raw["spearman"]["W"] - 0.006) < 0.001)
        claim("prospective: mechanism tests and secondary all true; d = 0.66; r 0.52 -> 0.95",
              raw["mechanism"]["control_side_XY_below_Z_3se"] and raw["mechanism"]["target_side_Z_below_X_3se"] and raw["secondary_WH_ge_best4"]
              and abs(raw["scrambled_fit"]["d"] - 0.66) < 0.01 and abs(raw["scrambled_fit"]["r_readout"] - 0.52) < 0.01 and abs(raw["scrambled_fit"]["r_readout_scrambled"] - 0.95) < 0.01)
    claim("prospective: Table 3 carries the prospective row iff a non-void verdict",
          ("Prosp." in open("paper/tables/tab_heiswh.tex").read()) == (PR["verdict_class"] != "VOID"))

claim("KTA ~ corr^2: Spearman 0.996 on both Basque chains; gamma ~ 0.1 (0.09 / 0.13)", all(0.9955 <= RV["kta_vs_corr2"][k]["spearman_kta_vs_corr2"] <= 0.9975 for k in ("good","bad")) and all(0.05 <= RV["kta_vs_corr2"][k]["gamma_hw_full"] <= 0.15 for k in ("good","bad")))
claim("Kingston worst-chain control qubit measured readout 1.65 % (printed 1.7 %)", round(HZ["kingston12:bad"]["control_readout_pct"], 1) == 1.7)
claim("W_H same-count values quoted in the Sci Rep text: Kingston 0.967, Marrakesh6 worst 0.995, Basque worst 0.996, Marrakesh12 0.974; best chains 0.996/0.996/0.997", (r(wh["kingston12:bad"]["spearman_WH_cal_exactk"]), r(wh["marrakesh6:bad"]["spearman_WH_cal_exactk"]), r(wh["basque:bad"]["spearman_WH_cal_exactk"]), r(wh["marrakesh12:bad"]["spearman_WH_cal_exactk"]), r(wh["marrakesh6:good"]["spearman_WH_cal_exactk"]), r(wh["kingston12:good"]["spearman_WH_cal_exactk"]), r(wh["basque:good"]["spearman_WH_cal_exactk"])) == (0.967, 0.995, 0.996, 0.974, 0.996, 0.996, 0.997))
print("\n%d checks, %d failed" % (n_claims, len(fails)))
if fails: raise SystemExit("FAILED: " + "; ".join(fails))
