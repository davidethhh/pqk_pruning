"""Recompute the October 2026 hardware runs (Marrakesh 6q, Marrakesh 12q, Kingston 12q; 16 Sonar points, 1000 shots)
with the SAME analysis code as the Basque run (basque_experiment.chain_metrics: whole-tie-group pruning), and keep the
October values next to them.  Writes paper/data/october_hardware.json.  Run from the repo root."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import basque_experiment as B

runs = {"marrakesh6": ("results/hw_live.json", "results/hw_live_analysis.json"),
        "marrakesh12": ("results/hw_marrakesh12.json", "results/hw_marrakesh12_analysis.json"),
        "kingston12": ("results/hw_kingston12.json", "results/hw_kingston12_analysis.json")}
out = {}
for tag, (path, ref) in runs.items():
    st, old = json.load(open(path)), json.load(open(ref))
    n = len(st["X"][0]); obs = B.build_observables(n)
    settings, _ = B.measurement_plan(n, obs)
    assert list(st["settings"]) == list(settings), tag
    X = np.array(st["X"]); F_ex = B.exact_features(X, obs)
    names = [k[4:] for k in st["counts"] if k.startswith("pqk_")]
    ro = st["counts"]["readout"]
    r = {"backend": st["backend"], "pulled_at": st["pulled_at"], "n_qubits": n, "n_points": len(X), "shots": st["shots"],
         "n_observables": len(obs), "n_settings": len(settings), "usage_s": st["usage_s"], "chains": {}}
    for ci, name in enumerate(names):
        # readout-check circuits: two per chain, in the order the chains were run
        idx = 2 * ci if len(ro) == 2 * len(names) else (2 if name == "bad" and len(ro) == 4 else 0)
        p_meas = B.readout_from_counts(ro[idx:idx + 2], n)
        F_hw = B.features_from_counts(st["counts"][f"pqk_{name}"], st["settings"], n, obs, len(X))
        p_cal = np.array(st["chains"][name]["readout"])
        m = B.chain_metrics(F_hw, F_ex, p_cal, p_meas, obs, 0.25)
        vals, n_tied, need = B.tie_order_values(F_hw, F_ex, m["pred_cal"], obs, 0.25, len(X))
        o = old["chains"][name]
        w1 = np.array([ob.weight == 1 for ob in obs])
        r["chains"][name] = {
            "chain": st["chains"][name]["chain"], "dose_eq": st["chains"][name].get("dose_eq", o.get("dose_eq")),
            "readout_calibration": p_cal.tolist(), "readout_measured": p_meas.tolist(),
            "attenuation": m["attenuation"], "attenuation_october": o["attenuation"],
            "spearman": {"pqk_full": m["spearman"]["pqk_full"], "pqk_pruned_W": m["spearman"]["pqk_pruned_W"],
                         "pqk_mitigated": m["spearman"]["pqk_mitigated"], "fidelity": o["spearman"].get("fidelity")},
            "spearman_october": o["spearman"], "n_kept_W": int(len(m["keep_W"])),
            "pruned_W_tie_order_range": [float(min(vals)), float(max(vals))], "tie_group": [int(need), int(n_tied)],
            "slopes_1q": {f"{'XYZ'[k % 3]}{k // 3}": float(m["slope"][k]) for k in range(3 * n)},
            "pred_cal_1q": {f"{'XYZ'[k % 3]}{k // 3}": float(m["pred_cal"][k]) for k in range(3 * n)},
            "n_obs_strong": int(m["strong"].sum())}
        # checks: everything deterministic must match October to 1e-6
        a = m["attenuation"]; chk = [abs(a["corr_pred_cal"] - o["attenuation"]["corr_pred_cal_vs_measured"]) < 1e-6,
                                      abs(a["corr_pred_meas"] - o["attenuation"]["corr_pred_meas_vs_measured"]) < 1e-6,
                                      abs(m["spearman"]["pqk_full"] - o["spearman"]["pqk_full"]) < 1e-6,
                                      abs(m["spearman"]["pqk_mitigated"] - o["spearman"]["pqk_mitigated"]) < 1e-6,
                                      min(abs(v - o["spearman"]["pqk_pruned_W"]) for v in vals) < 1e-6]
        r["chains"][name]["october_reproduced"] = all(chk)
        print(f"{tag:12s} {name:4s} chain {st['chains'][name]['chain']}  att corr cal {a['corr_pred_cal']:.3f} meas {a['corr_pred_meas']:.3f}  "
              f"spearman full {m['spearman']['pqk_full']:.4f} prunedW {m['spearman']['pqk_pruned_W']:.4f} (oct {o['spearman']['pqk_pruned_W']:.4f}, tie range {min(vals):.4f}-{max(vals):.4f}) "
              f"mit {m['spearman']['pqk_mitigated']:.4f} fid {o['spearman'].get('fidelity')}  kept {len(m['keep_W'])}  reproduced={all(chk)}")
    out[tag] = r
json.dump(out, open("paper/data/october_hardware.json", "w"), indent=1)
print("wrote paper/data/october_hardware.json")
