"""Post-hoc test of an extended calibration weight that adds the two-qubit-gate errors of the chain to the readout product:
    W'_m = W_m * G_m,   G_m = prod over couplers (q,q') of the chain that touch a qubit of O_m of (1 - eps_{qq'})
No fitted parameter.  Evaluated exactly like W (same number of kept observables, Spearman of the hardware kernel against the
noiseless kernel on the same observables) on the five October chain runs and the two Basque chains.  T2 is NOT included:
same-day T2 was not recorded for ibm_basquecountry and the gate times are not in the result files.
Writes paper/data/extended_weight.json and paper/tables/tab_wext.tex.  Run from the repo root."""
import json, ast, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import basque_experiment as B
from kernel import gaussian_kernel, median_gamma

def sp(F_hw, F_ex, idx):
    iu = np.triu_indices(len(F_ex), k=1); g = median_gamma(F_ex[:, idx])
    return float(spearmanr(gaussian_kernel(F_hw[:, idx], F_hw[:, idx], g)[iu], gaussian_kernel(F_ex[:, idx], F_ex[:, idx], g)[iu]).correlation)

def gate_factor(obs, chain, eps_pairs):
    """eps_pairs: list of errors of couplers (chain[i], chain[i+1]) in chain order."""
    G = np.ones(len(obs))
    for m, o in enumerate(obs):
        for i, e in enumerate(eps_pairs):
            if i in o.qubits or i + 1 in o.qubits: G[m] *= (1 - e)
    return G

out = {}
# ---------------- October
cals = {"marrakesh": json.load(open("results/calibration_ibm_marrakesh.json")), "kingston": json.load(open("results/calibration_ibm_kingston.json"))}
for tag, path, dev in (("marrakesh6", "results/hw_live.json", "marrakesh"), ("marrakesh12", "results/hw_marrakesh12.json", "marrakesh"), ("kingston12", "results/hw_kingston12.json", "kingston")):
    st = json.load(open(path)); n = len(st["X"][0]); obs = B.build_observables(n); X = np.array(st["X"]); F_ex = B.exact_features(X, obs)
    names = [k[4:] for k in st["counts"] if k.startswith("pqk_")]; ro = st["counts"]["readout"]
    for ci, name in enumerate(names):
        idx = 2 * ci if len(ro) == 2 * len(names) else (2 if name == "bad" and len(ro) == 4 else 0)
        p_meas = B.readout_from_counts(ro[idx:idx + 2], n); F_hw = B.features_from_counts(st["counts"][f"pqk_{name}"], st["settings"], n, obs, len(X))
        chain = st["chains"][name]["chain"]; p_cal = np.array(st["chains"][name]["readout"])
        m = B.chain_metrics(F_hw, F_ex, p_cal, p_meas, obs, 0.25); keep_W = m["keep_W"]
        # coupler errors from the run file's calibration (same day) when present, else the device dump
        tq = st.get("calibration", {}).get("two_qubit_error") or cals[dev]["two_qubit_error"]
        eps = [tq.get(f"{a}-{b}", tq.get(f"{b}-{a}")) for a, b in zip(chain[:-1], chain[1:])]
        G = gate_factor(obs, chain, eps); Wext = m["pred_cal"] * G
        keep_E = B.prune(Wext, top_k=len(keep_W)); allidx = np.arange(len(obs))
        kept_q = lambda ks: sorted({q for k in ks for q in obs[k].qubits})
        out[f"{tag}:{name}"] = {"chain": chain, "coupler_errors_pct": [100 * e for e in eps], "n_kept": int(len(keep_W)),
                               "spearman_full": sp(F_hw, F_ex, allidx), "spearman_W": sp(F_hw, F_ex, keep_W), "spearman_Wext": sp(F_hw, F_ex, keep_E),
                               "qubits_kept_W": kept_q(keep_W), "qubits_kept_Wext": kept_q(keep_E), "overlap": int(len(set(keep_W) & set(keep_E)))}
        print(f"{tag:12s} {name:4s} full {out[f'{tag}:{name}']['spearman_full']:.3f}  W {out[f'{tag}:{name}']['spearman_W']:.3f}  W*G {out[f'{tag}:{name}']['spearman_Wext']:.3f}  kept {len(keep_W)} overlap {out[f'{tag}:{name}']['overlap']}  qubits W {kept_q(keep_W)} W*G {kept_q(keep_E)}  eps% {[round(100*e,2) for e in eps]}")
# ---------------- Basque (with accuracy and flips too)
st = json.load(open("results/basque_basque.json")); n = 6; obs = B.build_observables(n)
Xtr, ytr, Xte, yte = (np.array(st[k]) for k in ("X_train", "y_train", "X_test", "y_test")); ntr = len(Xtr)
F_ex_tr, F_ex_te = B.exact_features(Xtr, obs), B.exact_features(Xte, obs); F_ex = np.vstack([F_ex_tr, F_ex_te])
for name in ("good", "bad"):
    stage = f"pqk_{name}"; snaps = [v for v in st["stage_cal"][stage].values() if v.get("profile")]
    prof = [ast.literal_eval(v["profile"]) if isinstance(v["profile"], str) else v["profile"] for v in snaps]
    p_cal = np.mean([p["readout"] for p in prof], axis=0); eps = list(np.mean([p["two_qubit"] for p in prof], axis=0))
    ro = st["readout_counts"][stage]; p_meas = np.mean([B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)], axis=0)
    F_hw = B.features_from_counts(st["counts"][stage], st["settings"], n, obs, len(F_ex)); F_tr, F_te = F_hw[:ntr], F_hw[ntr:]
    m = B.chain_metrics(F_hw, F_ex, p_cal, p_meas, obs, 0.25); keep_W = m["keep_W"]; chain = st["chains"][name]["chain"]
    G = gate_factor(obs, chain, eps); Wext = m["pred_cal"] * G; keep_E = B.prune(Wext, top_k=len(keep_W))
    kta = B.per_observable_kta(F_tr, ytr, median_gamma(F_tr)); keep_KE = B.prune(B.rank01(kta) * B.rank01(Wext), top_k=len(keep_W))
    def ev(idx):
        K_tr, K_te = B.kernels(F_tr, F_te, idx); g = median_gamma(F_ex_tr[:, idx]); R_tr, R_te = B.kernels(F_ex_tr, F_ex_te, idx, g)
        rs = B.svm_eval(R_tr, R_te, ytr, yte); e = B.svm_eval(K_tr, K_te, ytr, yte, rs["_dec"], rs["_pred"])
        iu = np.triu_indices(ntr, k=1)   # training block, as in analyze()
        return {"spearman": float(spearmanr(K_tr[iu], R_tr[iu]).correlation), "acc_hw": e["acc"], "acc_exact": rs["acc"], "flips": e["flips"]}
    kept_q = lambda ks: sorted({q for k in ks for q in obs[k].qubits})
    out[f"basque:{name}"] = {"chain": chain, "coupler_errors_pct": [100 * e for e in eps], "n_kept": int(len(keep_W)),
                             "W": ev(keep_W), "Wext": ev(keep_E), "KTAxWext": ev(keep_KE), "full": ev(np.arange(len(obs))),
                             "qubits_kept_W": kept_q(keep_W), "qubits_kept_Wext": kept_q(keep_E), "overlap": int(len(set(keep_W) & set(keep_E)))}
    r = out[f"basque:{name}"]
    print(f"basque       {name:4s} full {r['full']['spearman']:.3f}  W {r['W']['spearman']:.3f} (acc {r['W']['acc_hw']:.2f})  W*G {r['Wext']['spearman']:.3f} (acc {r['Wext']['acc_hw']:.2f})  KTAxW*G {r['KTAxWext']['spearman']:.3f} (acc {r['KTAxWext']['acc_hw']:.2f})  overlap {r['overlap']}  qubits W {kept_q(keep_W)} W*G {kept_q(keep_E)}  eps% {[round(100*e,2) for e in eps]}")
json.dump(out, open("paper/data/extended_weight.json", "w"), indent=1)
# table
rows = []
lab = {"marrakesh6:good": "Marrakesh 6q, best", "marrakesh6:bad": "Marrakesh 6q, worst", "marrakesh12:bad": "Marrakesh 12q, worst", "kingston12:good": "Kingston 12q, best", "kingston12:bad": "Kingston 12q, worst", "basque:good": "Basquecountry 6q, best", "basque:bad": "Basquecountry 6q, worst"}
for k, l in lab.items():
    r = out[k]; eps = r["coupler_errors_pct"]
    if k.startswith("basque"): f, w, e = r["full"]["spearman"], r["W"]["spearman"], r["Wext"]["spearman"]
    else: f, w, e = r["spearman_full"], r["spearman_W"], r["spearman_Wext"]
    rows.append(f"{l} & {min(eps):.2f}--{max(eps):.2f} & {r['n_kept']} & {f:.3f} & {w:.3f} & {e:.3f} & {r['overlap']} \\\\")
open("paper/tables/tab_wext.tex", "w").write(r"""\begin{table}[t]
\caption{Post-hoc test of the extended weight $W'_m = W_m\,G_m$, where $G_m$ multiplies $(1-\epsilon_{qq'})$ over the couplers of the chain that touch a qubit of $O_m$ ($\epsilon_{qq'}$: calibrated two-qubit gate error). Same number of kept observables as $W$; Spearman of the hardware kernel against the noiseless kernel on the same observables; ``overlap'': observables common to the $W$ and the $W'$ selections. No parameter was fitted; $T_2$ is not included because same-day values were not recorded for \ibm{basquecountry}.}\label{tab:wext}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
Chain & coupler errors (\%) & kept & full & $W$ & $W' = W\,G$ & overlap \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
""")
print("wrote paper/data/extended_weight.json, paper/tables/tab_wext.tex")
