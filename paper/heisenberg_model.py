"""Where does the non-readout attenuation sit?  Test of a one-parameter 'scrambled qubit' model (revision, 2026-11-26).

Feature map: single-qubit Ry Rz layer, then the CX ladder CX(0,1) CX(1,2) ... CX(n-2,n-1).  Back-propagating a measured Pauli
string through the ladder (Heisenberg picture) gives the operator whose expectation is actually estimated; its support is the
set of qubits whose state matters for that feature.  Hypothesis: a qubit with a very large readout error on these runs is also
a qubit whose state is scrambled during the circuit, so every feature whose Heisenberg support contains it is attenuated by an
extra factor (1-d), on top of the readout product over the MEASURED support.  d is fitted (one number per chain) on the strong
observables; the readout-only model has no free parameter.  Writes paper/data/heisenberg.json and paper/tables/tab_heis.tex."""
import json, ast, sys
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, ".")
import basque_experiment as B

def heisenberg_support(obs, n):
    """Support of U^dagger O U for the CX ladder, obtained by conjugating with the gates in reverse order."""
    pauli = ["I"] * n
    for q, p in zip(obs.qubits, obs.paulis): pauli[q] = p
    # conjugation table for CX(c,t): (P_c, P_t) -> (P_c', P_t') up to phase
    def cx(pc, pt):
        # X_c -> X_c X_t ; Z_t -> Z_c Z_t ; others by composition.  Work with (x,z) bits per qubit.
        xc, zc = pc in "XY", pc in "ZY"; xt, zt = pt in "XY", pt in "ZY"
        xt2 = xt ^ xc; zc2 = zc ^ zt
        back = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
        return back[(int(xc), int(zc2))], back[(int(xt2), int(zt))]
    for c in range(n - 2, -1, -1):           # last applied gate first
        pauli[c], pauli[c + 1] = cx(pauli[c], pauli[c + 1])
    return {q for q, p in enumerate(pauli) if p != "I"}

def fit(F_hw, F_ex, p_meas, obs, n, sick):
    m = B.chain_metrics(F_hw, F_ex, p_meas, p_meas, obs, 0.25)
    s, pred, strong = m["slope"], m["pred_meas"], m["strong"]
    H = [heisenberg_support(o, n) for o in obs]; hit = np.array([sick in h for h in H])
    def sse(d): return float(np.sum((s[strong] - pred[strong] * np.where(hit[strong], 1 - d, 1.0)) ** 2))
    r0 = float(np.corrcoef(pred[strong], s[strong])[0, 1])
    res = minimize_scalar(sse, bounds=(0, 1), method="bounded"); d = float(res.x)
    pred2 = pred * np.where(hit, 1 - d, 1.0); r1 = float(np.corrcoef(pred2[strong], s[strong])[0, 1])
    rms0 = float(np.sqrt(np.mean((s[strong] - pred[strong]) ** 2))); rms1 = float(np.sqrt(res.fun / strong.sum()))
    ctrl = sick - 1
    return {"sick": int(sick), "n_strong": int(strong.sum()), "n_strong_hit": int((hit & strong).sum()), "d": d, "r_readout": r0, "r_readout_scrambled": r1,
            "rms_readout": rms0, "rms_readout_scrambled": rms1,
            "control_slopes_XYZ": [float(s[3 * ctrl + i]) for i in range(3)] if ctrl >= 0 else None,
            "control_readout_pct": float(100 * p_meas[ctrl]) if ctrl >= 0 else None, "sick_readout_pct": float(100 * p_meas[sick])}

out = {}
for tag, path in (("marrakesh6", "results/hw_live.json"), ("marrakesh12", "results/hw_marrakesh12.json"), ("kingston12", "results/hw_kingston12.json")):
    st = json.load(open(path)); n = len(st["X"][0]); obs = B.build_observables(n); X = np.array(st["X"]); F_ex = B.exact_features(X, obs)
    names = [k[4:] for k in st["counts"] if k.startswith("pqk_")]; ro = st["counts"]["readout"]
    for ci, name in enumerate(names):
        idx = 2 * ci if len(ro) == 2 * len(names) else (2 if name == "bad" and len(ro) == 4 else 0)
        p_meas = B.readout_from_counts(ro[idx:idx + 2], n); F_hw = B.features_from_counts(st["counts"][f"pqk_{name}"], st["settings"], n, obs, len(X))
        sick = int(np.argmax(p_meas)); r = fit(F_hw, F_ex, p_meas, obs, n, sick); r["chain"] = st["chains"][name]["chain"]; out[f"{tag}:{name}"] = r
st = json.load(open("results/basque_basque.json")); n = 6; obs = B.build_observables(n)
X = np.vstack([st["X_train"], st["X_test"]]); F_ex = B.exact_features(np.array(X), obs)
for name in ("good", "bad"):
    F_hw = B.features_from_counts(st["counts"][f"pqk_{name}"], st["settings"], n, obs, len(X))
    ro = st["readout_counts"][f"pqk_{name}"]; p_meas = np.mean([B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)], axis=0)
    sick = int(np.argmax(p_meas)); r = fit(F_hw, F_ex, p_meas, obs, n, sick); r["chain"] = st["chains"][name]["chain"]; out[f"basque:{name}"] = r
for k, r in out.items():
    print(f"{k:16s} sick idx {r['sick']} ({r['sick_readout_pct']:.1f} %)  control XYZ {np.round(r['control_slopes_XYZ'],2) if r['control_slopes_XYZ'] else None} (readout {r['control_readout_pct']})  "
          f"d={r['d']:.2f}  r {r['r_readout']:.2f} -> {r['r_readout_scrambled']:.2f}  rms {r['rms_readout']:.3f} -> {r['rms_readout_scrambled']:.3f}  hit {r['n_strong_hit']}/{r['n_strong']}")
json.dump(out, open("paper/data/heisenberg.json", "w"), indent=1)
lab = {"marrakesh6:good": "Marrakesh 6q, best", "marrakesh6:bad": "Marrakesh 6q, worst", "marrakesh12:bad": "Marrakesh 12q, worst", "kingston12:good": "Kingston 12q, best", "kingston12:bad": "Kingston 12q, worst", "basque:good": "Basquecountry 6q, best", "basque:bad": "Basquecountry 6q, worst"}
rows = []
for k, l in lab.items():
    r = out[k]; c = r["control_slopes_XYZ"]
    cs = f"{c[0]:.2f} / {c[1]:.2f} / {c[2]:.2f}" if c else "--"
    rows.append(f"{l} & {r['sick']} & {r['sick_readout_pct']:.1f} & {cs} & {r['n_strong_hit']}/{r['n_strong']} & {r['r_readout']:.2f} & {r['r_readout_scrambled']:.2f} & {r['d']:.2f} \\\\")
open("paper/tables/tab_heis.tex", "w").write(r"""\begin{table}[t]
\caption{Where the non-readout attenuation sits. For each chain, ``sick'' is the chain index of the qubit with the largest measured readout error; ``control'' gives the measured slopes of $X$, $Y$, $Z$ on the qubit immediately before it, i.e.\ the control of the CX whose target is the sick qubit; ``hit'' counts the strong observables whose Heisenberg support (Results of the main text) contains the sick qubit. $r$: correlation between measured slopes and the readout prediction over the strong observables, without and with the one-parameter scrambling factor $(1-d)$ on the hit observables; $d$ is fitted per chain.}\label{tab:heis}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}
\toprule
Chain & sick & $p$ (\%) & control $X/Y/Z$ & hit & $r$ readout & $r$ + scr. & $d$ \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
""")
print("wrote paper/data/heisenberg.json, paper/tables/tab_heis.tex")

# ---------------------------------------------------------------- calibration-only Heisenberg-aware selector W_H
# W_H(m) = prod_{q in measured support} (1-2p_q) x prod_{q in Heisenberg support \ measured support} (1-2p_q):
# the readout factor of a qubit is applied also to the features that back-propagate onto it.  No threshold, no fitted
# parameter; p = calibration of the day (as for W) or the same-job readout check (p_meas).  Same number kept as W.
from scipy.stats import spearmanr
from kernel import gaussian_kernel, median_gamma
def sp(F_hw, F_ex, idx):
    iu = np.triu_indices(len(F_ex), k=1); g = median_gamma(F_ex[:, idx])
    return float(spearmanr(gaussian_kernel(F_hw[:, idx], F_hw[:, idx], g)[iu], gaussian_kernel(F_ex[:, idx], F_ex[:, idx], g)[iu]).correlation)
def wh(F_hw, F_ex, p_cal, p_meas, obs, n, nsp=None):
    """nsp: number of leading points used for the Spearman (Basque: training block, as in Table 3); selection uses all points."""
    m = B.chain_metrics(F_hw, F_ex, p_cal, p_meas, obs, 0.25); keep_W = m["keep_W"]; k = len(keep_W)
    H = [heisenberg_support(o, n) for o in obs]; allidx = np.arange(len(obs))
    Fh, Fe = (F_hw[:nsp], F_ex[:nsp]) if nsp else (F_hw, F_ex)
    def WH(p): return np.array([np.prod([1 - 2 * p[q] for q in H[j] | set(o.qubits)]) for j, o in enumerate(obs)])
    exact_k = lambda score: np.sort(np.lexsort((np.arange(len(score)), -score))[:k])   # exactly k, ties by index
    keep_Hc, keep_Hm = B.prune(WH(p_cal), top_k=k), B.prune(WH(p_meas), top_k=k)
    return {"n_kept": k, "spearman_full": sp(Fh, Fe, allidx), "spearman_W": sp(Fh, Fe, keep_W),
            "spearman_WH_cal": sp(Fh, Fe, keep_Hc), "spearman_WH_meas": sp(Fh, Fe, keep_Hm),
            "spearman_W_exactk": sp(Fh, Fe, exact_k(m["pred_cal"])), "spearman_WH_cal_exactk": sp(Fh, Fe, exact_k(WH(p_cal))),
            "overlap_cal": int(len(set(keep_W) & set(keep_Hc))), "overlap_meas": int(len(set(keep_W) & set(keep_Hm))),
            "n_kept_cal": int(len(keep_Hc)), "n_kept_meas": int(len(keep_Hm))}
sel = {}
for tag, path in (("marrakesh6", "results/hw_live.json"), ("marrakesh12", "results/hw_marrakesh12.json"), ("kingston12", "results/hw_kingston12.json")):
    st = json.load(open(path)); n = len(st["X"][0]); obs = B.build_observables(n); X = np.array(st["X"]); F_ex = B.exact_features(X, obs)
    names = [k[4:] for k in st["counts"] if k.startswith("pqk_")]; ro = st["counts"]["readout"]
    for ci, name in enumerate(names):
        idx = 2 * ci if len(ro) == 2 * len(names) else (2 if name == "bad" and len(ro) == 4 else 0)
        p_meas = B.readout_from_counts(ro[idx:idx + 2], n); F_hw = B.features_from_counts(st["counts"][f"pqk_{name}"], st["settings"], n, obs, len(X))
        sel[f"{tag}:{name}"] = wh(F_hw, F_ex, np.array(st["chains"][name]["readout"]), p_meas, obs, n)
st = json.load(open("results/basque_basque.json")); n = 6; obs = B.build_observables(n)
X = np.vstack([st["X_train"], st["X_test"]]); F_ex = B.exact_features(np.array(X), obs)
for name in ("good", "bad"):
    stage = f"pqk_{name}"; snaps = [v for v in st["stage_cal"][stage].values() if v.get("profile")]
    prof = [ast.literal_eval(v["profile"]) if isinstance(v["profile"], str) else v["profile"] for v in snaps]; p_cal = np.mean([p["readout"] for p in prof], axis=0)
    F_hw = B.features_from_counts(st["counts"][stage], st["settings"], n, obs, len(X))
    ro = st["readout_counts"][stage]; p_meas = np.mean([B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)], axis=0)
    sel[f"basque:{name}"] = wh(F_hw, F_ex, p_cal, p_meas, obs, n, nsp=len(st["X_train"]))
for k, r in sel.items(): print(f"W_H {k:16s} full {r['spearman_full']:.3f}  W {r['spearman_W']:.3f}  W_H(cal) {r['spearman_WH_cal']:.3f} [{r['n_kept_cal']}, ov {r['overlap_cal']}]  W_H(meas) {r['spearman_WH_meas']:.3f} [{r['n_kept_meas']}, ov {r['overlap_meas']}]  k={r['n_kept']}  exact-k: W {r['spearman_W_exactk']:.3f} W_H {r['spearman_WH_cal_exactk']:.3f}")
out["selector_WH"] = sel
json.dump(out, open("paper/data/heisenberg.json", "w"), indent=1)

# table: W vs W_H
rows = []
for k, l in lab.items():
    r = sel[k]
    rows.append(f"{l} & {r['n_kept']} & {r['spearman_full']:.3f} & {r['spearman_W']:.3f} & {r['spearman_WH_cal']:.3f} & {r['n_kept_cal']} & {r['overlap_cal']} & {r['spearman_WH_cal_exactk']:.3f} \\\\")
open("paper/tables/tab_wh.tex", "w").write(r"""\begin{table}[t]
\caption{Post-hoc comparison of the readout weight $W$ with the Heisenberg-aware weight $W_H$, which applies the calibration readout factor $(1-2p_q)$ of every qubit in the Heisenberg support of an observable (Results of the main text); no fitted parameter. Spearman of the hardware kernel against the noiseless kernel on the kept observables, as in main-text Fig.~\ref{fig:oct}c and Table~\ref{tab:basque}. ``kept'': observables kept by $W$ (whole tie groups); $W_H$ has fewer ties, so its whole-tie set can be slightly larger (``kept$_H$''); the last column keeps exactly the same number as $W$. ``overlap'': observables common to the two selections.}\label{tab:wh}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccc@{}}
\toprule
Chain & kept & full & $W$ & $W_H$ & kept$_H$ & overlap & $W_H$ (same count) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
""")
print("wrote paper/tables/tab_wh.tex")
