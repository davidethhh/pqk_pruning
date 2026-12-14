"""Numbers added in the revision after the internal referee round (2026-11-26).  Run from the repo root.
Writes paper/data/revision.json and paper/tables/tab_baselines.tex.

For each Basque chain and each selector it reports, on the frozen split:
  spearman_sub   Spearman(K_hw on kept obs, K_noiseless on the SAME kept obs)          (the diagnostic of the first draft)
  spearman_full  Spearman(K_hw on kept obs, K_noiseless on ALL 153 obs)                 (fidelity to the intended PQK)
  spearman_ex    Spearman(K_noiseless on kept obs, K_noiseless on all 153)              (what pruning alone changes)
  acc_hw / acc_ex / flips (vs same-subset noiseless classifier) / flips_full (vs the 153-observable noiseless classifier)
  settings       greedy set cover of the kept observables inside the frozen 15-setting plan
Selectors: full, W (calibration), W_meas (W built from the readout-check circuits of the same jobs), KTAxW (rank product),
           best-3 / best-4 qubits (all observables on the k best-readout qubits by calibration), KTA-only.
It also reports paired differences between selectors over the same 50 repeated splits (Nadeau-Bengio s.e.),
the per-observable shot distribution of the 15-setting plan, and the Marrakesh 6q worst-chain single-qubit slopes.
"""
import json, ast, itertools, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import basque_experiment as B
from kernel import gaussian_kernel, median_gamma

st = json.load(open("results/basque_basque.json")); n = 6; obs = B.build_observables(n)
Xtr, ytr, Xte, yte = (np.array(st[k]) for k in ("X_train", "y_train", "X_test", "y_test")); ntr, nte = len(Xtr), len(Xte)
F_ex_tr, F_ex_te = B.exact_features(Xtr, obs), B.exact_features(Xte, obs); F_ex = np.vstack([F_ex_tr, F_ex_te])
allidx = np.arange(len(obs)); iu = np.triu_indices(ntr, k=1)
settings_all = st["settings"]; cover_pool = B.pauli_covering(n)   # 27 settings; a fresh design may pick any of them

def n_settings(idx):
    """Greedy set cover of the observables idx over the 27-setting GF(3)^3 pool (same rule as measurement_plan)."""
    serves = {m: [i for i, s in enumerate(cover_pool) if all(s[q] == p for q, p in zip(obs[m].qubits, obs[m].paulis))] for m in idx}
    unc, chosen = set(idx), []
    while unc:
        best = max(range(len(cover_pool)), key=lambda j: sum(1 for m in unc if j in serves[m]))
        chosen.append(best); unc -= {m for m in unc if best in serves[m]}
    k = len({q for m in idx for q in obs[m].qubits})
    CAN = {1: 3, 2: 9, 3: 9, 4: 9, 5: 11, 6: 12}   # covering-array numbers CAN(2,k,3): any set on k qubits fits in this many settings
    return min(len(set(chosen)), CAN[k])

def Koff(F, idx, g=None):
    g = median_gamma(F[:, idx]) if g is None else g
    return gaussian_kernel(F[:, idx], F[:, idx], g)[iu]

out = {"basque": {}, "shots_per_observable": {}, "marrakesh6_worst_slopes_1q": None}
# shots per observable under the frozen plan (each setting that serves an observable contributes its shots)
shots = st["config"].get("shots_pqk") or st["config"].get("shots") or 1000
serve_count = np.array([sum(1 for s in settings_all if all(s[q] == p for q, p in zip(o.qubits, o.paulis))) for o in obs])
vals, cnts = np.unique(serve_count, return_counts=True)
out["shots_per_observable"] = {"shots_per_setting": int(shots), "n_settings": len(settings_all), "distribution": {int(v * shots): int(c) for v, c in zip(vals, cnts)}}
out["minimal_covering_array_n6"] = 12   # CA(12;2,6,3) verified in the paper repo (see main.tex, Sect. 3.1)

for name in ("good", "bad"):
    stage = f"pqk_{name}"; snaps = [v for v in st["stage_cal"][stage].values() if v.get("profile")]
    prof = [ast.literal_eval(v["profile"]) if isinstance(v["profile"], str) else v["profile"] for v in snaps]
    p_cal = np.mean([p["readout"] for p in prof], axis=0)
    ro = st["readout_counts"][stage]; p_meas = np.mean([B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)], axis=0)
    F_hw = B.features_from_counts(st["counts"][stage], settings_all, n, obs, len(F_ex)); F_tr, F_te = F_hw[:ntr], F_hw[ntr:]
    m = B.chain_metrics(F_hw, F_ex, p_cal, p_meas, obs, 0.25); keep_W = m["keep_W"]; k = len(keep_W)
    W, Wm = m["pred_cal"], m["pred_meas"]
    kta = B.per_observable_kta(F_tr, ytr, median_gamma(F_tr))
    sel = {"full": allidx, "W": keep_W, "W_meas": B.prune(Wm, top_k=k), "KTAxW": B.prune(B.rank01(kta) * B.rank01(W), top_k=k),
           "KTA_only": B.prune(kta, top_k=k)}
    order = np.argsort(p_cal)
    for kq in (3, 4):
        qs = set(int(q) for q in order[:kq]); sel[f"best{kq}q"] = np.array([i for i, o in enumerate(obs) if set(o.qubits) <= qs])
    K_ex_full = Koff(F_ex_tr, allidx); g_full = median_gamma(F_ex_tr)
    R_tr_full, R_te_full = B.kernels(F_ex_tr, F_ex_te, allidx, g_full); ref_full = B.svm_eval(R_tr_full, R_te_full, ytr, yte)
    rows = {}
    for lab, idx in sel.items():
        K_tr, K_te = B.kernels(F_tr, F_te, idx); g = median_gamma(F_ex_tr[:, idx]); R_tr, R_te = B.kernels(F_ex_tr, F_ex_te, idx, g)
        rs = B.svm_eval(R_tr, R_te, ytr, yte); e = B.svm_eval(K_tr, K_te, ytr, yte, rs["_dec"], rs["_pred"]); ef = B.svm_eval(K_tr, K_te, ytr, yte, ref_full["_dec"], ref_full["_pred"])
        rows[lab] = {"n_obs": int(len(idx)), "settings": n_settings(list(idx)), "qubits": sorted({int(q) for i in idx for q in obs[i].qubits}),
                     "spearman_sub": float(spearmanr(Koff(F_tr, idx), Koff(F_ex_tr, idx)).correlation),
                     "spearman_full": float(spearmanr(Koff(F_tr, idx), K_ex_full).correlation),
                     "spearman_ex": float(spearmanr(Koff(F_ex_tr, idx), K_ex_full).correlation),
                     "acc_hw": e["acc"], "acc_ex": rs["acc"], "flips": e["flips"], "flips_full": ef["flips"], "decision_corr": e["decision_corr"]}
    # is the W selection exactly "all observables on its qubits"?
    wq = set(rows["W"]["qubits"]); all_on_wq = {i for i, o in enumerate(obs) if set(o.qubits) <= wq}
    rows["W"]["is_all_obs_on_its_qubits"] = set(keep_W) == all_on_wq; rows["W"]["n_obs_on_its_qubits"] = len(all_on_wq)
    rows["W"]["n_obs_measured_free_by_its_settings"] = None
    # paired repeated splits (same split sequence as analyze(): seed from config, R=50)
    F_all, y_all = F_hw, np.concatenate([ytr, yte]); n_all = len(y_all); n_te = max(1, round(n_all * nte / (ntr + nte)))
    rng = np.random.default_rng(st["config"]["seed"]); R = 50
    keys = ["full", "W", "W_meas", "KTAxW", "best3q", "best4q"]; acc = {kk: [] for kk in keys}; accx = {kk: [] for kk in keys}
    for r in range(R):
        te_idx = np.concatenate([rng.choice(np.where(y_all == cl)[0], max(1, int(round(n_te * (y_all == cl).mean()))), replace=False) for cl in (-1, 1)])
        tr_idx = np.setdiff1d(np.arange(n_all), te_idx)
        kta_r = B.per_observable_kta(F_all[tr_idx], y_all[tr_idx], median_gamma(F_all[tr_idx]))
        sels = dict(sel); sels["KTAxW"] = B.prune(B.rank01(kta_r) * B.rank01(W), top_k=k)
        for kk in keys:
            idx = sels[kk]; K_tr, K_te = B.kernels(F_all[tr_idx], F_all[te_idx], idx)
            g = median_gamma(F_ex[tr_idx][:, idx]); R_tr, R_te = B.kernels(F_ex[tr_idx], F_ex[te_idx], idx, g)
            rs = B.svm_eval(R_tr, R_te, y_all[tr_idx], y_all[te_idx]); e = B.svm_eval(K_tr, K_te, y_all[tr_idx], y_all[te_idx], rs["_dec"], rs["_pred"])
            acc[kk].append(e["acc"]); accx[kk].append(rs["acc"])
    nb = lambda v: float(np.sqrt(np.var(v, ddof=1) * (1 / R + n_te / (n_all - n_te))))
    rep = {kk: {"acc_mean": float(np.mean(acc[kk])), "se": nb(acc[kk]), "acc_ex_mean": float(np.mean(accx[kk])), "se_ex": nb(accx[kk])} for kk in keys}
    pairs = [("W", "full"), ("KTAxW", "W"), ("KTAxW", "full"), ("W_meas", "W"), ("best4q", "W"), ("best4q", "KTAxW")]
    diffs = {f"{a}-{b}": {"mean": float(np.mean(np.array(acc[a]) - np.array(acc[b]))), "se": nb(np.array(acc[a]) - np.array(acc[b])),
                          "mean_noiseless": float(np.mean(np.array(accx[a]) - np.array(accx[b]))), "se_noiseless": nb(np.array(accx[a]) - np.array(accx[b]))} for a, b in pairs}
    mde = float(2 * np.sqrt(np.var(np.array(acc["W"]) - np.array(acc["full"]), ddof=1) * (1 / R + n_te / (n_all - n_te))))
    out["basque"][name] = {"chain": st["chains"][name]["chain"], "p_cal_pct": (100 * p_cal).round(2).tolist(), "p_meas_pct": (100 * p_meas).round(2).tolist(),
                           "fixed_split": rows, "repeated_splits": rep, "paired_differences": diffs, "min_detectable_difference_2se": mde,
                           "noiseless_full_repeated": rep["full"]["acc_ex_mean"], "noiseless_full_repeated_se": rep["full"]["se_ex"]}
    print(f"\n{name} chain {st['chains'][name]['chain']}  p_cal% {np.round(100*p_cal,1)}")
    print(f"  {'selector':9s} {'obs':>4s} {'set':>4s} {'sp_sub':>7s} {'sp_full':>8s} {'sp_ex':>6s} {'acc':>4s} {'accx':>5s} {'flip':>5s} {'flipF':>6s}  qubits")
    for lab, r in rows.items():
        print(f"  {lab:9s} {r['n_obs']:4d} {r['settings']:4d} {r['spearman_sub']:7.3f} {r['spearman_full']:8.3f} {r['spearman_ex']:6.3f} {r['acc_hw']:4.2f} {r['acc_ex']:5.2f} {100*r['flips']:4.0f}% {100*r['flips_full']:5.0f}%  {r['qubits']}")
    print("  repeated:", {kk: f"{100*v['acc_mean']:.1f}±{100*v['se']:.1f} (ex {100*v['acc_ex_mean']:.1f}±{100*v['se_ex']:.1f})" for kk, v in rep.items()})
    print("  paired  :", {kk: f"{100*v['mean']:+.1f}±{100*v['se']:.1f}" for kk, v in diffs.items()}, f" MDE(2se) {100*mde:.1f}")
    print("  W is all obs on its qubits:", rows["W"]["is_all_obs_on_its_qubits"], "| obs on W qubits:", rows["W"]["n_obs_on_its_qubits"])

# Marrakesh 6q worst chain: single-qubit slopes (the X/Y-vs-Z pattern)
oct_ = json.load(open("paper/data/october_hardware.json"))
try:
    s1 = oct_["marrakesh6"]["chains"]["bad"]["slopes_1q"]; out["marrakesh6_worst_slopes_1q"] = s1
    out["marrakesh6_worst_readout_meas_pct"] = oct_["marrakesh6"]["chains"]["bad"].get("readout_measured_pct")
    print("\nmarrakesh6 worst slopes_1q:", s1)
except KeyError as e:
    print("october key missing:", e)
print("\nshots per observable:", out["shots_per_observable"])
json.dump(out, open("paper/data/revision.json", "w"), indent=1)

# table: baselines at the frozen split
lab = {"full": "all 153", "W": "$W$ (calibration)", "W_meas": "$W$ (measured readout)", "KTAxW": "KTA$\\otimes W$", "KTA_only": "KTA only",
       "best4q": "all obs.\\ on 4 best qubits", "best3q": "all obs.\\ on 3 best qubits"}
L = [r"\begin{table}[t]", r"\caption{Selectors compared at the frozen split on \ibm{basquecountry}. ``same'': Spearman of the hardware kernel against the noiseless kernel on the same observables; ``full'': against the noiseless kernel on all 153 observables (the PQK one set out to compute); ``noiseless'': Spearman of the noiseless pruned kernel against the noiseless full kernel, i.e.\ what pruning alone changes. Flips are hardware-vs-noiseless label disagreements on the test set against the same-subset classifier / against the full-set classifier. Settings: the smaller of the greedy set cover over the 27-setting pool and the covering-array number $\mathrm{CAN}(2,k,3)$ for the $k$ qubits the set spans (12 for all six qubits, 9 for at most four), i.e.\ the circuits a run restricted to these observables would need.}\label{tab:baselines}",
     r"\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrcccccc@{}}", r"\toprule",
     r"Selector & obs. & sett. & same & full & noiseless & acc$_{\rm hw}$ & acc$_{\rm ex}$ & flips (\%) \\", r"\midrule"]
for name, title in (("good", "Best chain"), ("bad", "Worst chain")):
    L.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{title}}}}}\\")
    for kk in ("full", "W", "W_meas", "KTAxW", "KTA_only", "best4q", "best3q"):
        r = out["basque"][name]["fixed_split"][kk]
        L.append(f"{lab[kk]} & {r['n_obs']} & {r['settings']} & {r['spearman_sub']:.3f} & {r['spearman_full']:.3f} & {r['spearman_ex']:.3f} & {100*r['acc_hw']:.0f} & {100*r['acc_ex']:.0f} & {100*r['flips']:.0f} / {100*r['flips_full']:.0f} \\\\")
L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
open("paper/tables/tab_baselines.tex", "w").write("\n".join(L) + "\n")
print("wrote paper/data/revision.json, paper/tables/tab_baselines.tex")

# random subsets of 39 drawn from the 66 observables on the 4 best-readout qubits (worst chain): fraction reaching W
name = "bad"; stage = f"pqk_{name}"; snaps = [v for v in st["stage_cal"][stage].values() if v.get("profile")]
prof = [ast.literal_eval(v["profile"]) if isinstance(v["profile"], str) else v["profile"] for v in snaps]; p_cal = np.mean([p["readout"] for p in prof], axis=0)
F_hw = B.features_from_counts(st["counts"][stage], settings_all, n, obs, len(F_ex)); F_tr = F_hw[:ntr]
m = B.chain_metrics(F_hw, F_ex, p_cal, p_cal, obs, 0.25); spW = float(spearmanr(Koff(F_tr, m["keep_W"]), Koff(F_ex_tr, m["keep_W"])).correlation)
pool = out["basque"]["bad"]["fixed_split"]["best4q"]; qs = set(pool["qubits"]); pool_idx = np.array([i for i, o in enumerate(obs) if set(o.qubits) <= qs])
rng = np.random.default_rng(42); vals = []
for _ in range(500):
    idx = np.sort(rng.choice(pool_idx, 39, replace=False)); vals.append(float(spearmanr(Koff(F_tr, idx), Koff(F_ex_tr, idx)).correlation))
vals = np.array(vals); out["random_from_best4q_bad"] = {"n_draws": 500, "mean": float(vals.mean()), "sd": float(vals.std()), "frac_ge_W": float((vals >= spW).mean()), "W": spW}
print(f"random 39-of-66 (best 4 qubits, worst chain): {vals.mean():.3f} ± {vals.std():.3f}, fraction >= W ({spW:.3f}): {out['random_from_best4q_bad']['frac_ge_W']:.3f}")
json.dump(out, open("paper/data/revision.json", "w"), indent=1)
