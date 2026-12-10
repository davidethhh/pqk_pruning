"""Readout-mitigated baselines added in the revision (2026-11-26).  Run from the repo root.

(1) PQK features corrected by tensored confusion-matrix inversion (TCI): with per-qubit p10 = P(read 1 | prepared 0) and
    p01 = P(read 0 | prepared 1) from the readout-check circuits of the SAME jobs, E[z_meas] = a z + delta with
    a = 1 - p10 - p01, delta = p01 - p10, so (z_meas - delta)/a is unbiased per qubit and the product over the support of a
    Pauli string is unbiased for its expectation (uncorrelated readout).  This is the exact inverse of the tensored
    confusion matrix, i.e. what M3/TREX reduce to for product observables with uncorrelated readout; it includes the
    asymmetric offsets that the diagonal rescaling of the first draft ignores.
(2) Fidelity kernel corrected the same way: P_mit(0...0) = sum_b counts(b)/N prod_q [M_q^{-1}]_{0, b_q}.
Evaluated on ibm_basquecountry exactly like Table 3 (frozen split; Spearman on the training block; SVC C=1; flips vs the
same-subset noiseless classifier).  Writes paper/data/readout_inversion.json.
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import basque_experiment as B
from kernel import gaussian_kernel, median_gamma
from kernel_comparison import fidelity_kernel_exact

st = json.load(open("results/basque_basque.json")); n = 6; obs = B.build_observables(n)
Xtr, ytr, Xte, yte = (np.array(st[k]) for k in ("X_train", "y_train", "X_test", "y_test")); ntr, nte = len(Xtr), len(Xte)
F_ex_tr, F_ex_te = B.exact_features(Xtr, obs), B.exact_features(Xte, obs)
settings = st["settings"]; _, serves = B.measurement_plan(n, obs); iu = np.triu_indices(ntr, k=1)

def asym_rates(ro_chunks):
    """mean over chunks of p10[q], p01[q] from the |0..0> and |1..1> check circuits."""
    p10, p01 = [], []
    for k in sorted(ro_chunks, key=int):
        c0, c1 = ro_chunks[k]
        def rate(c, expect):
            tot = sum(c.values()); r = np.zeros(n)
            for b, cnt in c.items():
                bits = b[::-1]
                for q in range(n): r[q] += cnt * (bits[q] != expect)
            return r / tot
        p10.append(rate(c0, "0")); p01.append(rate(c1, "1"))
    return np.mean(p10, axis=0), np.mean(p01, axis=0)

def features_tci(counts, p10, p01, n_points):
    a, d = 1 - p10 - p01, p01 - p10
    F = np.empty((n_points, len(obs)))
    for k in range(n_points):
        cs = counts[k * len(settings):(k + 1) * len(settings)]
        for m, o in enumerate(obs):
            acc, tot = 0.0, 0
            for j in serves[o]:
                for b, c in cs[j].items():
                    bits = b[::-1]; v = 1.0
                    for q in o.qubits: v *= ((1 - 2 * int(bits[q])) - d[q]) / a[q]
                    acc += v * c; tot += c
            F[k, m] = acc / tot
    return F

def fidelity_tci(counts, pairs, p10, p01):
    # [M^{-1}]_{0,b}: M = [[1-p10, p01],[p10, 1-p01]] (columns = true state, rows = read); inverse first row
    a = 1 - p10 - p01; inv0 = {q: ((1 - p01[q]) / a[q], -p01[q] / a[q]) for q in range(n)}   # weight for read 0 / read 1
    K_tr, K_te = np.eye(ntr), np.zeros((nte, ntr))
    for (i, j), c in zip(pairs, counts):
        N = sum(c.values()); p = 0.0
        for b, cnt in c.items():
            bits = b[::-1]; w = 1.0
            for q in range(n): w *= inv0[q][int(bits[q])]
            p += w * cnt / N
        if i < ntr: K_tr[i, j] = K_tr[j, i] = p
        else: K_te[i - ntr, j] = p
    return K_tr, K_te

out = {}
for name in ("good", "bad"):
    stage = f"pqk_{name}"; p10, p01 = asym_rates(st["readout_counts"][stage])
    F_raw = B.features_from_counts(st["counts"][stage], settings, n, obs, ntr + nte)
    F_tci = features_tci(st["counts"][stage], p10, p01, ntr + nte)
    p_meas = (p10 + p01) / 2; pred = np.array([np.prod([1 - 2 * p_meas[q] for q in o.qubits]) for o in obs])
    F_rs = F_raw / np.clip(pred, 0.05, None)
    res = {"chain": st["chains"][name]["chain"], "p10_pct": (100 * p10).round(2).tolist(), "p01_pct": (100 * p01).round(2).tolist(), "kernels": {}}
    allidx = np.arange(len(obs)); g = median_gamma(F_ex_tr); R_tr, R_te = B.kernels(F_ex_tr, F_ex_te, allidx, g); ref = B.svm_eval(R_tr, R_te, ytr, yte)
    for lab, F in (("raw", F_raw), ("rescaled", F_rs), ("tci", F_tci)):
        K_tr, K_te = B.kernels(F[:ntr], F[ntr:], allidx); e = B.svm_eval(K_tr, K_te, ytr, yte, ref["_dec"], ref["_pred"])
        res["kernels"][lab] = {"spearman": float(spearmanr(K_tr[iu], R_tr[iu]).correlation), "acc": e["acc"], "flips": e["flips"], "decision_corr": e["decision_corr"],
                               "feature_rmse_vs_exact": float(np.sqrt(np.mean((F - np.vstack([F_ex_tr, F_ex_te])) ** 2))),
                               "max_abs_feature": float(np.abs(F).max())}
    if f"fid_{name}" in st["counts"]:
        q10, q01 = asym_rates(st["readout_counts"][f"fid_{name}"])
        K_tr, K_te = B.fidelity_from_counts(st["counts"][f"fid_{name}"], st["fid_pairs"], n, ntr, nte)
        Km_tr, Km_te = fidelity_tci(st["counts"][f"fid_{name}"], st["fid_pairs"], q10, q01)
        Kx_tr, Kx_te = fidelity_kernel_exact(Xtr, Xtr), fidelity_kernel_exact(Xte, Xtr); rf = B.svm_eval(Kx_tr, Kx_te, ytr, yte)
        for lab, (A, Bk) in (("fidelity_raw", (K_tr, K_te)), ("fidelity_tci", (Km_tr, Km_te))):
            e = B.svm_eval(A, Bk, ytr, yte, rf["_dec"], rf["_pred"])
            sl = float(np.polyfit(Kx_tr[iu], A[iu], 1)[0]); ic = float(np.polyfit(Kx_tr[iu], A[iu], 1)[1])
            res["kernels"][lab] = {"spearman": float(spearmanr(A[iu], Kx_tr[iu]).correlation), "acc": e["acc"], "flips": e["flips"], "decision_corr": e["decision_corr"],
                                   "fit_slope": sl, "fit_intercept": ic, "msd_vs_exact": float(np.mean((A[iu] - Kx_tr[iu]) ** 2))}
        res["fid_prod_1_minus_p10"] = float(np.prod(1 - q10)); res["fid_p10_pct"] = (100 * q10).round(2).tolist(); res["fid_p01_pct"] = (100 * q01).round(2).tolist()
    out[name] = res
    print(f"\n{name} chain {res['chain']}  p10% {np.round(100*p10,1)}  p01% {np.round(100*p01,1)}")
    for lab, v in res["kernels"].items():
        extra = f"  slope {v['fit_slope']:.3f} icpt {v['fit_intercept']:.3f} msd {v['msd_vs_exact']:.5f}" if "fit_slope" in v else f"  featRMSE {v['feature_rmse_vs_exact']:.3f} max|f| {v['max_abs_feature']:.2f}"
        print(f"  {lab:13s} spearman {v['spearman']:.3f}  acc {v['acc']:.2f}  flips {100*v['flips']:.0f}%  dec {v['decision_corr']:.3f}{extra}")
    if "fid_prod_1_minus_p10" in res: print(f"  fidelity stage: prod(1-p10) = {res['fid_prod_1_minus_p10']:.3f}  p10% {res['fid_p10_pct']}")
json.dump(out, open("paper/data/readout_inversion.json", "w"), indent=1)
print("wrote paper/data/readout_inversion.json")
