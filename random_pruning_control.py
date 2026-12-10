"""Random-pruning control on the ibm_basquecountry counts (no QPU).

Question: do the calibration-based selectors (W, KTA x W) beat a RANDOM choice of the same number of observables?
For each chain we draw many random subsets of n_keep observables (n_keep = size of the frozen W selection, 39 at
keep_fraction 0.25) and compute exactly what `analyze` computes for a selector: Spearman of the hardware kernel
against the noiseless kernel on the same observables (label-free, the main criterion), hardware test accuracy,
noiseless same-subset accuracy, and noise flips.  Three random families:
  * uniform: any 39 of the 153
  * weight-matched: same number of 1-qubit and 2-qubit observables as the W selection
  * qubit-aware oracle: 39 drawn only from observables that avoid the worst-readout qubit (what a human would do
    with the calibration in hand) -- a tougher, partly informed baseline
Output: results/basque_basque_random_control.json and figures/basque_basque_random_control.png
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import basque_experiment as B

R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
st = json.load(open("results/basque_basque.json"))
c = st["config"]; n = c["n_qubits"]
Xtr, ytr, Xte, yte = (np.array(st[k]) for k in ("X_train", "y_train", "X_test", "y_test"))
ntr, nte = len(Xtr), len(Xte)
obs = B.build_observables(n)
F_ex_tr, F_ex_te = B.exact_features(Xtr, obs), B.exact_features(Xte, obs)
F_ex_all = np.vstack([F_ex_tr, F_ex_te])
iu = np.triu_indices(ntr, k=1)
w1 = np.array([o.weight == 1 for o in obs]); idx1, idx2 = np.where(w1)[0], np.where(~w1)[0]
rng = np.random.default_rng(c["seed"])
out = {"n_draws": R, "chains": {}}

def evaluate(F_tr, F_te, idx):
    K_tr, K_te = B.kernels(F_tr, F_te, idx)
    g = B.median_gamma(F_ex_tr[:, idx]); R_tr, R_te = B.kernels(F_ex_tr, F_ex_te, idx, g)
    rs = B.svm_eval(R_tr, R_te, ytr, yte); ev = B.svm_eval(K_tr, K_te, ytr, yte, rs["_dec"], rs["_pred"])
    return {"spearman": float(spearmanr(K_tr[iu], R_tr[iu]).correlation), "acc_hw": ev["acc"], "acc_exact": rs["acc"], "flips": ev["flips"]}

for name in ("good", "bad"):
    stage = f"pqk_{name}"
    ch = st["chains"][name]
    snaps = [v for v in st["stage_cal"][stage].values() if v.get("profile")]
    prof = [eval(v["profile"]) if isinstance(v["profile"], str) else v["profile"] for v in snaps]
    p_cal = np.mean([p["readout"] for p in prof], axis=0)
    ro = st["readout_counts"][stage]; p_meas = np.mean([B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)], axis=0)
    F_hw = B.features_from_counts(st["counts"][stage], st["settings"], n, obs, ntr + nte)
    F_tr, F_te = F_hw[:ntr], F_hw[ntr:]
    cm = B.chain_metrics(F_hw, F_ex_all, p_cal, p_meas, obs, c["keep_fraction"])
    W = cm["pred_cal"]; keep_W = cm["keep_W"]; k = len(keep_W)
    kta = B.per_observable_kta(F_tr, ytr, B.median_gamma(F_tr))
    keep_KW = B.prune(B.rank01(kta) * B.rank01(W), top_k=k)
    keep_KTA = B.prune(kta, top_k=k)                       # label-informed but calibration-blind, for reference
    n1 = int(np.isin(keep_W, idx1).sum()); n2 = k - n1
    worst_q = int(np.argmax(p_cal)); avoid = np.array([worst_q not in o.qubits for o in obs]); idx_avoid = np.where(avoid)[0]
    res = {"chain": ch["chain"], "n_keep": k, "n_keep_1q": n1, "n_keep_2q": n2, "worst_qubit_index": worst_q,
           "selectors": {"W": evaluate(F_tr, F_te, keep_W), "KTAxW": evaluate(F_tr, F_te, keep_KW), "KTA_only": evaluate(F_tr, F_te, keep_KTA),
                         "full": evaluate(F_tr, F_te, np.arange(len(obs)))},
           "random": {}}
    fams = {"uniform": lambda: rng.choice(len(obs), k, replace=False),
            "weight_matched": lambda: np.concatenate([rng.choice(idx1, n1, replace=False), rng.choice(idx2, n2, replace=False)]),
            "avoid_worst_qubit": lambda: rng.choice(idx_avoid, k, replace=False)}
    for fam, draw in fams.items():
        rows = [evaluate(F_tr, F_te, np.sort(draw())) for _ in range(R)]
        arr = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        summ = {key: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "p05": float(np.percentile(v, 5)), "p50": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())} for key, v in arr.items()}
        for sel in ("W", "KTAxW"):
            s = res["selectors"][sel]["spearman"]
            summ[f"frac_draws_spearman_ge_{sel}"] = float((arr["spearman"] >= s).mean())
            summ[f"percentile_of_{sel}_spearman"] = float((arr["spearman"] < s).mean() * 100)
        res["random"][fam] = summ; res["random"][fam]["_spearman_draws"] = arr["spearman"].tolist(); res["random"][fam]["_acc_draws"] = arr["acc_hw"].tolist()
    out["chains"][name] = res
    print(f"\n== {name} chain {ch['chain']}  n_keep={k} ({n1} 1q + {n2} 2q), worst qubit index {worst_q} (p={p_cal[worst_q]:.3f}), {R} draws per family")
    print(f"   {'selector':20s} {'spearman':>8s} {'acc hw':>7s} {'acc exact':>9s} {'flips':>6s}")
    for sel, v in res["selectors"].items():
        print(f"   {sel:20s} {v['spearman']:8.4f} {v['acc_hw']:7.2f} {v['acc_exact']:9.2f} {100*v['flips']:5.0f}%")
    for fam, s in res["random"].items():
        sp = s["spearman"]
        print(f"   random {fam:13s} {sp['mean']:8.4f} +-{sp['sd']:.4f}  [p5 {sp['p05']:.4f}, p95 {sp['p95']:.4f}, max {sp['max']:.4f}]   acc hw {s['acc_hw']['mean']:.3f}+-{s['acc_hw']['sd']:.3f}  flips {100*s['flips']['mean']:.1f}%"
              f"   draws >= W: {100*s['frac_draws_spearman_ge_W']:.1f}%   >= KTAxW: {100*s['frac_draws_spearman_ge_KTAxW']:.1f}%")

json.dump(out, open("results/basque_basque_random_control.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, name in zip(ax, ("good", "bad")):
    r = out["chains"][name]
    for fam, col in (("uniform", "tab:gray"), ("weight_matched", "tab:olive"), ("avoid_worst_qubit", "tab:cyan")):
        a.hist(r["random"][fam]["_spearman_draws"], bins=40, alpha=.5, color=col, label=f"random {fam.replace('_', ' ')}")
    for sel, col in (("W", "tab:blue"), ("KTAxW", "tab:orange"), ("full", "k")):
        a.axvline(r["selectors"][sel]["spearman"], color=col, lw=2, label=f"{sel} ({r['selectors'][sel]['spearman']:.3f})")
    a.set_title(f"{name} chain: {r['n_keep']} of 153 observables kept", fontsize=10); a.set_xlabel("Spearman(K_hw, K_exact), same observables"); a.legend(fontsize=7)
ax[0].set_ylabel(f"random draws (n={R})"); fig.tight_layout(); fig.savefig("figures/basque_basque_random_control.png", dpi=150)
print("\nwrote results/basque_basque_random_control.json and figures/basque_basque_random_control.png")
