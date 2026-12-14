"""Paper figures for Quantum Information Processing, generated from the result files (run from the repo root):
    python paper/make_figures.py
Writes paper/figures/Fig*.pdf (vector, Liberation Sans = Arial metrics, 8 pt) and paper/data/numbers.json with every
number the figures/tables/text quote, so the manuscript can be checked against the data mechanically."""
import json, sys, ast
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, ".")
import basque_experiment as B
from kernel_comparison import fidelity_kernel_exact

for f in font_manager.findSystemFonts():
    if "Liberation" in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.2, "figure.dpi": 150})
MM = 1 / 25.4; W1, W2 = 84 * MM, 119 * MM          # QIP: 84 mm half width, 119 mm full width (small-format journal)
C = {"full": "#4c4c4c", "W": "#1f77b4", "KW": "#ff7f0e", "mit": "#2ca02c", "fid": "#9467bd", "cls": "#8c564b", "rand": "#bdbdbd",
     "good": "#1f77b4", "bad": "#d62728", "q1": "#1f77b4", "q2": "#ff7f0e"}
FIG = "paper/figures/"; N = {}            # N collects every quoted number
J = lambda p: json.load(open(p))
def panel_label(ax, s, dx=-0.16, dy=1.0): ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="right")
plt.rcParams["axes.titlepad"] = 4

# ------------------------------------------------------------------ Fig 1: method schematic (drawn, no data)
def fig1():
    fig, ax = plt.subplots(figsize=(W2, 72 * MM)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 52)
    def box(x, y, w, h, t, fc="#f4f6fa", ec="#333", fs=6.2, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, zorder=3, fontweight="bold" if bold else "normal", linespacing=1.25)
    def arrow(x0, y0, x1, y1, c="#333"): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c), zorder=4)
    box(1, 36, 14, 12, "input $x\\in\\mathbb{R}^n$\nPCA to $n$ features\nscaled to angles")
    box(18, 36, 20, 12, "feature map $U(x)$\n$R_y(x_i)R_z(x_i)$ per qubit\n+ nearest-neighbour CNOTs")
    box(41, 36, 26, 12, "$3n+9\\binom{n}{2}$ Pauli observables\n$n=6$: 153 in 15 settings\n$n=12$: 630 in 19 settings")
    box(70, 36, 29, 12, "projected features $f_m(x)=\\langle O_m\\rangle$\non a noisy device:\n$\\tilde f_m \\approx \\prod_{q\\in O_m}(1-2p_q)\\, f_m$")
    arrow(15, 42, 18, 42); arrow(38, 42, 41, 42); arrow(67, 42, 70, 42)
    # selectors
    box(1, 16, 27, 13, "calibration weight, label-free\n$W_m=\\prod_{q\\in O_m}(1-2p_q)$\nreadout errors $p_q$ of the day", fc="#e8f1fb")
    box(31, 16, 27, 13, "kernel–target alignment\n$\\mathrm{KTA}_m$ of the one-feature\nkernel, training fold only", fc="#fdf0e6")
    box(61, 16, 38, 13, "selector: keep the top 25 % by\n$W$  or  rank($\\mathrm{KTA}$)$\\cdot$rank($W$)\nwhole tie groups kept: 39 of 153", fc="#f4f6fa", bold=False)
    arrow(28, 22.5, 31, 22.5, "#bbb"); arrow(58, 22.5, 61, 22.5)
    arrow(85, 36, 80, 29)
    # kernel and SVM
    box(1, 1, 44, 11, "Gaussian projected kernel on the kept features\n$K(x,x')=\\exp(-\\gamma\\,\\|f_S(x)-f_S(x')\\|^2)$, median-heuristic $\\gamma$")
    box(49, 1, 23, 11, "precomputed-kernel\nSVM, test accuracy")
    box(76, 1, 23, 11, "diagnostics vs the noiseless\n$K$ on the same observables:\nSpearman, decision corr., flips")
    arrow(80, 16, 23, 12); arrow(45, 6.5, 49, 6.5); arrow(72, 6.5, 76, 6.5)
    fig.savefig(FIG + "Fig1.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 2: simulated dose–response and matched-budget kernels
def fig2():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 95 * MM))
    N["sim"] = {}
    for j, ds in enumerate(("synthetic", "breast_cancer")):
        d = J(f"results/dose_{ds}.json"); rows = d["rows"]; x = [r["factor"] for r in rows]
        ax = axs[0, j]
        ax.plot(x, [r["frob_full"] for r in rows], "o-", color=C["full"], label="full (153 obs.)")
        ax.plot(x, [r["frob_pruned"] for r in rows], "s-", color=C["KW"], label="pruned 25 % (rank KTA·rank W)")
        ax.set_xscale("symlog", linthresh=0.5); ax.set_xlabel("readout-noise dose (×)"); ax.set_ylabel("$\\|K-K_{\\rm exact}\\|_F$ (same obs.)")
        ax.set_title({"synthetic": "synthetic (6 qubits, 300 points)", "breast_cancer": "Breast Cancer (PCA to 6)"}[ds]); ax.set_xticks([0, 0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0", ".5", "1", "2", "4", "8", "16"])
        if j == 0: ax.legend(frameon=False)
        N["sim"][f"dose_{ds}"] = {r["factor"]: {k: r[k] for k in ("acc_full", "acc_full_std", "acc_pruned", "acc_pruned_std", "frob_full", "frob_pruned")} for r in rows}
        c = J(f"results/compare_matched_{ds}.json"); rows = c["rows"]; x = [r["dose"] for r in rows]
        ax = axs[1, j]
        for k, lab, col, mk in (("fidelity", "fidelity kernel", C["fid"], "^"), ("pqk_full", "PQK full", C["full"], "o"), ("pqk_pruned", "PQK pruned 25 %", C["KW"], "s")):
            ax.plot(x, [r["diag"][k]["spearman"] for r in rows], marker=mk, color=col, label=lab)
        ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
        ax.set_xlabel("readout-noise dose (×), equal shot budget"); ax.set_ylabel("Spearman($K_{\\rm noisy}$, $K_{\\rm exact}$)"); ax.set_ylim(0.25, 1.02)
        if j == 0: ax.legend(frameon=False, loc="lower left")
        N["sim"][f"matched_{ds}"] = {r["dose"]: {"n_seeds": r["n_seeds"], "spearman": {k: r["diag"][k]["spearman"] for k in r["diag"]}, "flips": {k: r["diag"][k]["pred_flip_frac"] for k in r["diag"]},
                                                 "acc": {k: (r["acc"][k]["mean"], r["acc"][k]["std"]) for k in r["acc"]}, "acc_exact": r["acc_exact"]} for r in rows}
        N["sim"][f"matched_{ds}_shots"] = {"pqk_shots": c["pqk_shots"], "fid_shots": c["fid_shots"], "per_point": c["pqk_total_shots_per_point"], "seeds": c["seeds"], "extra": c["extra_seeds"], "extra_at": c["extra_seeds_at"]}
    for ax, s in zip(axs.flat, "abcd"): panel_label(ax, s)
    fig.tight_layout(h_pad=1.0); fig.savefig(FIG + "Fig2.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 3: panel heat-map (7 datasets x 7 profiles)
def fig3():
    p = J("results/panel.json"); dss = ["synthetic", "breast_cancer", "wine", "pima", "heart", "sonar", "ionosphere"]
    profs = ["sim1x", "kingston_median", "marrakesh_median", "fez_worst", "marrakesh_p90", "marrakesh_worst", "sim4x"]
    plab = ["sim 1×", "Kingston med.", "Marrakesh med.", "Fez worst", "Marrakesh p90", "Marrakesh worst", "sim 4×"]
    dlab = ["synthetic", "breast c.", "wine", "pima", "heart", "sonar", "ionosph."]
    sels = [("full", None), ("random", "random 25 %"), ("w_only", "W 25 %"), ("kta_rank_w", "rank KTA·rank W 25 %")]
    M = np.zeros((4, len(dss), len(profs))); A = np.zeros_like(M); AI = np.zeros((len(dss), len(profs))); NS = np.zeros_like(AI)
    for i, ds in enumerate(dss):
        for j, pr in enumerate(profs):
            c = p[f"{ds}|{pr}"]; AI[i, j] = c["full"]["acc_ideal"]["mean"]; NS[i, j] = c["n_seeds"]
            M[0, i, j] = c["full"]["spearman"]["mean"]; A[0, i, j] = c["full"]["acc"]["mean"]
            for s, (sel, _) in enumerate(sels[1:], 1):
                M[s, i, j] = c["selectors"][sel]["0.25"]["spearman"]["mean"]; A[s, i, j] = c["selectors"][sel]["0.25"]["acc"]["mean"]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 105 * MM), sharey=True, sharex=True); axs = list(axs.flat)
    for s, ax in enumerate(axs):
        im = ax.imshow(M[s], vmin=0.65, vmax=1.0, cmap="viridis", aspect="auto")
        for i in range(len(dss)):
            for j in range(len(profs)):
                ax.text(j, i, f"{M[s, i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if M[s, i, j] < 0.9 else "k")
        ax.set_xticks(range(len(profs))); ax.set_xticklabels(plab, fontsize=6.3, rotation=45, ha="right"); ax.set_yticks(range(len(dss))); ax.set_yticklabels(dlab); ax.tick_params(length=0)
        ax.set_title(["full (all observables)", "random 25 %", "W 25 %", "rank KTA · rank W 25 %"][s], fontsize=7.5); ax.spines[:].set_visible(False)
        panel_label(ax, "abcd"[s], dx=-0.02 if s % 2 else -0.3, dy=1.02)
    cb = fig.colorbar(im, ax=list(axs), fraction=0.03, pad=0.02, shrink=0.8); cb.set_label("Spearman($K_{\\rm noisy}$, $K_{\\rm exact}$), mean over seeds")
    fig.savefig(FIG + "Fig3.pdf", bbox_inches="tight"); plt.close(fig)
    N["panel"] = {"datasets": dss, "profiles": profs, "spearman": {sels[s][0]: M[s].tolist() for s in range(4)}, "acc": {sels[s][0]: A[s].tolist() for s in range(4)},
                  "acc_ideal": AI.tolist(), "n_seeds": NS.tolist(),
                  "mean_spearman_by_profile": {sels[s][0]: M[s].mean(0).tolist() for s in range(4)},
                  "mean_acc_by_profile": {sels[s][0]: A[s].mean(0).tolist() for s in range(4)},
                  "readout_profiles_pct": {pr: [100 * v for v in p[f"sonar|{pr}"]["readout_profile"]] for pr in profs}}

# ------------------------------------------------------------------ helpers for hardware figures
def october_chain(path, name, ci_hint=None):
    st = J(path); n = len(st["X"][0]); obs = B.build_observables(n); X = np.array(st["X"]); F_ex = B.exact_features(X, obs)
    names = [k[4:] for k in st["counts"] if k.startswith("pqk_")]; ci = names.index(name); ro = st["counts"]["readout"]
    idx = 2 * ci if len(ro) == 2 * len(names) else (2 if name == "bad" and len(ro) == 4 else 0)
    p_meas = B.readout_from_counts(ro[idx:idx + 2], n); F_hw = B.features_from_counts(st["counts"][f"pqk_{name}"], st["settings"], n, obs, len(X))
    m = B.chain_metrics(F_hw, F_ex, np.array(st["chains"][name]["readout"]), p_meas, obs, 0.25)
    return m, obs, st["chains"][name]["chain"], st["backend"]

def basque_chain(st, name):
    n = st["config"]["n_qubits"]; obs = B.build_observables(n)
    Xtr, Xte = np.array(st["X_train"]), np.array(st["X_test"]); F_ex = np.vstack([B.exact_features(Xtr, obs), B.exact_features(Xte, obs)])
    stage = f"pqk_{name}"; snaps = [v for v in st["stage_cal"][stage].values() if v.get("profile")]
    prof = [ast.literal_eval(v["profile"]) if isinstance(v["profile"], str) else v["profile"] for v in snaps]
    p_cal = np.mean([p["readout"] for p in prof], axis=0); ro = st["readout_counts"][stage]
    p_meas = np.mean([B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)], axis=0)
    F_hw = B.features_from_counts(st["counts"][stage], st["settings"], n, obs, len(F_ex))
    m = B.chain_metrics(F_hw, F_ex, p_cal, p_meas, obs, 0.25); m["_F_hw"], m["_F_ex"] = F_hw, F_ex
    return m, obs, p_cal, p_meas, prof

def scatter_att(ax, m, obs, title, r):
    s = m["strong"]; w1 = np.array([o.weight == 1 for o in obs])
    ax.scatter(m["pred_meas"][s & w1], m["slope"][s & w1], s=9, color=C["q1"], label="1-qubit", alpha=.85, lw=0)
    ax.scatter(m["pred_meas"][s & ~w1], m["slope"][s & ~w1], s=9, color=C["q2"], label="2-qubit", alpha=.75, lw=0)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7); ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.1); ax.set_title(title, fontsize=7.5)
    ax.set_xlabel("predicted $\\prod_q(1-2p_q)$"); ax.text(0.04, 0.9, f"$r$ = {r:.2f}", transform=ax.transAxes)

# ------------------------------------------------------------------ Fig 4: October runs (3 devices, 16 points)
def fig4():
    oc = J("paper/data/october_hardware.json"); N["october"] = oc
    fig = plt.figure(figsize=(W2, 60 * MM)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.7], wspace=0.5)
    ax1, ax2, ax3 = [fig.add_subplot(gs[0, i]) for i in range(3)]
    m, obs, ch, bk = october_chain("results/hw_live.json", "bad"); scatter_att(ax1, m, obs, "Marrakesh, 6 qubits\nworst chain", m["attenuation"]["corr_pred_meas"]); ax1.set_ylabel("measured attenuation $\\hat a_m$"); ax1.legend(frameon=False, loc="lower right")
    m, obs, ch, bk = october_chain("results/hw_kingston12.json", "bad"); scatter_att(ax2, m, obs, "Kingston, 12 qubits\nworst chain", m["attenuation"]["corr_pred_meas"])
    runs = [("marrakesh6", "good", "Marr.\n6q\nbest"), ("marrakesh6", "bad", "Marr.\n6q\nworst"), ("marrakesh12", "bad", "Marr.\n12q\nworst"), ("kingston12", "good", "King.\n12q\nbest"), ("kingston12", "bad", "King.\n12q\nworst")]
    xk = np.arange(len(runs)); wd = 0.26
    for off, key, lab, col in ((-wd, "pqk_full", "full", C["full"]), (0, "pqk_pruned_W", "pruned W 25 %", C["W"]), (wd, "pqk_mitigated", "readout rescaled", C["mit"])):
        ax3.bar(xk + off, [oc[t]["chains"][c]["spearman"][key] for t, c, _ in runs], wd, color=col, label=lab)
    ax3.set_xticks(xk); ax3.set_xticklabels([l for _, _, l in runs], fontsize=6.3); ax3.set_ylim(0, 1.02); ax3.set_ylabel("Spearman($K_{\\rm hw}$, $K_{\\rm exact}$)"); ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, fontsize=6.3); ax3.set_title(" ")
    for ax, s in zip((ax1, ax2, ax3), "abc"): panel_label(ax, s)
    fig.savefig(FIG + "Fig4.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 5: Basque attenuation + per-qubit X/Y/Z slopes
def fig5(st):
    fig = plt.figure(figsize=(W2, 60 * MM)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.5); axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    N["basque_att"] = {}
    for ax, name, lab in ((axs[0], "good", "best chain"), (axs[1], "bad", "worst chain")):
        m, obs, p_cal, p_meas, prof = basque_chain(st, name)
        scatter_att(ax, m, obs, f"Basquecountry, 6 qubits\n{lab}", m["attenuation"]["corr_pred_meas"])
        sl1 = {f"{'XYZ'[k % 3]}{k // 3}": float(m["slope"][k]) for k in range(18)}
        N["basque_att"][name] = {"attenuation": m["attenuation"], "slopes_1q": sl1, "pred_cal_1q": {f"{'XYZ'[k % 3]}{k // 3}": float(m["pred_cal"][k]) for k in range(18)},
                                 "p_cal": p_cal.tolist(), "p_meas": p_meas.tolist(), "two_qubit": prof[0]["two_qubit"], "n_strong": int(m["strong"].sum()),
                                 "outliers_pred_gt_0.8_meas_lt_0.6": [obs[k].label if hasattr(obs[k], "label") else str(obs[k]) for k in np.where(m["strong"] & (m["pred_meas"] > 0.8) & (m["slope"] < 0.6))[0]]}
        if name == "bad":
            ax3 = axs[2]; q = np.arange(6); wd = 0.26
            F_hw_b, F_ex_b = m["_F_hw"], m["_F_ex"]
            se1 = {}
            for k in range(18):
                res = F_hw_b[:, k] - m["slope"][k] * F_ex_b[:, k]
                se1[f"{'XYZ'[k % 3]}{k // 3}"] = float(np.sqrt((res @ res) / (len(res) - 1)) / np.sqrt(F_ex_b[:, k] @ F_ex_b[:, k]))
            N["basque_att"][name]["slopes_1q_se"] = se1
            for off, P, col in ((-wd, "X", "#1f77b4"), (0, "Y", "#2ca02c"), (wd, "Z", "#d62728")):
                ax3.bar(q + off, [sl1[f"{P}{i}"] for i in q], wd, yerr=[se1[f"{P}{i}"] for i in q], color=col, capsize=1.5, error_kw=dict(lw=0.6), label=f"$\\langle {P}_q\\rangle$ slope")
            ax3.plot(q, [1 - 2 * p for p in p_meas], "k_", ms=14, mew=1.4, label="$1-2p_q$ (readout)")
            ax3.set_xticks(q); ax3.set_xticklabels([f"q{i}\n{c}" for i, c in enumerate(st["chains"]["bad"]["chain"])], fontsize=6.3); ax3.set_ylim(0, 1.1)
            ax3.set_ylabel("single-qubit attenuation"); ax3.set_title(" "); ax3.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2)
    axs[0].set_ylabel("measured attenuation $\\hat a_m$"); axs[0].legend(frameon=False, loc="lower right")
    for ax, s in zip(axs, "abc"): panel_label(ax, s)
    fig.savefig(FIG + "Fig5.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 6: Basque kernels, accuracy, keep sweep
def fig6(an):
    N["basque"] = an
    keys = ["pqk_full", "pqk_pruned_W", "pqk_pruned_KTAxW", "pqk_mitigated", "fidelity"]; lab = ["full\n153", "W\n39", "KTA$\\otimes$W\n39", "resc.\n153", "fidelity\nkernel"]
    fig = plt.figure(figsize=(W2, 100 * MM)); gs = fig.add_gridspec(2, 2); ax1, ax2, ax3, ax4 = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    xk = np.arange(len(keys)); wd = 0.38
    for off, name, col in ((-wd / 2, "good", C["good"]), (wd / 2, "bad", C["bad"])):
        ax1.bar(xk + off, [an["chains"][name]["kernels"][k]["spearman"] for k in keys], wd, color=col, label=f"{'best' if name == 'good' else 'worst'} chain")
        ax2.bar(xk + off, [100 * an["chains"][name]["kernels"][k]["flips"] for k in keys], wd, color=col)
    ax1.set_ylim(0.85, 1.0); ax1.set_ylabel("Spearman($K_{\\rm hw}$, $K_{\\rm exact}$)"); ax1.set_xticks(xk); ax1.set_xticklabels(lab, fontsize=6.5); ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, fontsize=6.5); ax1.set_xlabel("PQK variant (observables)")
    ax2.set_ylabel("test predictions flipped by noise (%)"); ax2.set_xticks(xk); ax2.set_xticklabels(lab, fontsize=6.5); ax2.set_xlabel("PQK variant (observables)")
    # repeated splits
    rk = ["full", "W", "KTAxW", "mitigated"]; rl = ["full", "W 25 %", "KTA$\\otimes$W\n25 %", "resc."]; xk = np.arange(4)
    for off, name, col in ((-wd / 2, "good", C["good"]), (wd / 2, "bad", C["bad"])):
        rs = an["chains"][name]["repeated_splits"]
        ax3.bar(xk + off, [100 * rs[k]["acc_mean"] for k in rk], wd, yerr=[100 * rs[k]["acc_se_nadeau_bengio"] for k in rk], color=col, capsize=2, error_kw=dict(lw=0.8))
    REV = json.load(open("paper/data/revision.json"))
    for name, col in (("good", C["good"]), ("bad", C["bad"])):
        ax3.axhline(100 * REV["basque"][name]["noiseless_full_repeated"], color=col, ls="--", lw=0.8)
    ax3.plot([], [], "k--", lw=0.8, label="noiseless PQK (153), same splits"); ax3.set_ylim(50, 85)
    ax3.set_ylabel("test accuracy (%)\n50 repeated splits"); ax3.set_xticks(xk); ax3.set_xticklabels(rl, fontsize=6.5); ax3.legend(frameon=False, fontsize=6.3)
    # keep sweep (bad chain)
    for name, ls in (("bad", "-"), ("good", ":")):
        ks = an["chains"][name]["keep_sweep"]; x = [100 * r["keep_fraction"] for r in ks]
        ax4.plot(x, [r["W"]["spearman"] for r in ks], ls, marker="o", color=C["W"], label=f"W, {'worst' if name == 'bad' else 'best'} chain")
        ax4.plot(x, [r["KTAxW"]["spearman"] for r in ks], ls, marker="s", color=C["KW"], label=f"KTA$\\otimes$W, {'worst' if name == 'bad' else 'best'} chain")
    ax4.set_xlabel("observables kept (%)"); ax4.set_ylabel("Spearman($K_{\\rm hw}$, $K_{\\rm exact}$)"); ax4.set_ylim(0.9, 1.0); ax4.legend(frameon=False, fontsize=6)
    for ax, s in zip((ax1, ax2, ax3, ax4), "abcd"): panel_label(ax, s, dx=-0.3)
    fig.tight_layout(); fig.savefig(FIG + "Fig6.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 7: random-pruning control
def fig7():
    import copy
    rc = J("results/basque_basque_random_control.json"); N["random_control"] = copy.deepcopy(rc)
    for ch in N["random_control"]["chains"].values():
        for fam in ch["random"].values(): fam.pop("_spearman_draws", None); fam.pop("_acc_draws", None)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 50 * MM))
    for ax, name, lab in ((axs[0], "good", "best chain"), (axs[1], "bad", "worst chain")):
        r = rc["chains"][name]
        for fam, col, fl in (("uniform", "#9e9e9e", "random, uniform"), ("weight_matched", "#c5b358", "random, same 1q/2q mix"), ("avoid_worst_qubit", "#5bc0de", "random, avoiding worst qubit")):
            ax.hist(r["random"][fam]["_spearman_draws"], bins=40, alpha=.55, color=col, label=fl)
        for sel, col, sl in (("full", "k", "full"), ("W", C["W"], "W"), ("KTAxW", C["KW"], "KTA$\\otimes$W")):
            ax.axvline(r["selectors"][sel]["spearman"], color=col, lw=1.6, label=f"{sl} ({r['selectors'][sel]['spearman']:.3f})")
        ax.set_title(f"{lab}: {r['n_keep']} of 153 observables", fontsize=7.5); ax.set_xlabel("Spearman($K_{\\rm hw}$, $K_{\\rm exact}$), same observables")
        ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    axs[0].set_ylabel(f"random draws (n = {rc['n_draws']} per family)")
    for ax, s in zip(axs, "ab"): panel_label(ax, s)
    fig.tight_layout(); fig.savefig(FIG + "Fig7.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 8: equal-budget fidelity vs PQK and readout drift
def fig8(st, an):
    n = 6; Xtr, Xte = np.array(st["X_train"]), np.array(st["X_test"]); X = np.vstack([Xtr, Xte]); pairs = st["fid_pairs"]
    Kx = fidelity_kernel_exact(X, X); kex = np.array([Kx[i, j] for i, j in pairs]); rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 3, figsize=(W2, 50 * MM), gridspec_kw=dict(wspace=0.55)); N["fid_check"] = {}
    for ax, name, col in ((axs[0], "good", C["good"]), (axs[1], "bad", C["bad"])):
        cnt = st["counts"][f"fid_{name}"]; shots = sum(cnt[0].values()); khw = np.array([c.get("0" * n, 0) / sum(c.values()) for c in cnt])
        sl, ic = np.polyfit(kex, khw, 1); sims = [spearmanr(kex, rng.binomial(shots, kex) / shots).correlation for _ in range(20)]
        ax.scatter(kex, khw, s=2, alpha=.25, color=col, lw=0); ax.plot([0, 1], [0, 1], "k--", lw=0.7); ax.plot([0, 1], [ic, ic + sl], color="k", lw=0.9)
        ax.set_xlabel("$K^{\\rm fid}_{\\rm exact}$"); ax.set_title(f"{'best' if name == 'good' else 'worst'} chain", fontsize=7.5); ax.text(0.97, 0.04, f"$\\hat K = {sl:.2f}\\,K + {ic:.3f}$", transform=ax.transAxes, fontsize=6, ha="right", va="bottom"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        N["fid_check"][name] = {"shots_per_circuit": shots, "n_circuits": len(cnt), "slope": float(sl), "intercept": float(ic), "pearson": float(np.corrcoef(kex, khw)[0, 1]),
                                "spearman_all_pairs": float(spearmanr(kex, khw).correlation), "spearman_shot_noise_only": [float(np.mean(sims)), float(np.std(sims))],
                                "msd_hw_exact": float(((khw - kex) ** 2).mean()), "var_shot_noise": float((kex * (1 - kex) / shots).mean())}
    axs[0].set_ylabel("$\\hat K^{\\rm fid}_{\\rm hw}$ (226 shots)")
    # drift of measured readout per chunk, worst chain
    ax = axs[2]; rows = []; labels = []
    for stage, tag in (("pqk_bad", "PQK, Nov 17"), ("fid_bad", "fidelity, Nov 24")):
        ro = st["readout_counts"][stage]
        for k in sorted(ro, key=int): rows.append(B.readout_from_counts(ro[k], n)); labels.append(tag)
    rows = np.array(rows); x = np.arange(len(rows))
    for q, col in ((4, "#ff7f0e"), (5, "#d62728")): ax.plot(x, 100 * rows[:, q], "o-", ms=3, color=col, label=f"q{q} ({st['chains']['bad']['chain'][q]})")
    ax.plot(x, 100 * rows[:, :4].mean(1), "s-", ms=3, color="#7f7f7f", label="q0–q3 mean")
    ax.axvline(2.5, color="k", lw=0.6, ls=":"); ax.text(1.1, 46, "PQK\n17 Nov", ha="center", va="top", fontsize=6); ax.text(8, 46, "fidelity, 24 Nov", ha="center", va="top", fontsize=6)
    ax.set_xlim(-0.8, len(rows) - 0.2); ax.set_xlabel("job (readout-check circuits)"); ax.set_ylabel("measured readout error (%)"); ax.set_ylim(0, 50); ax.set_title("worst chain: readout checks", fontsize=7.5); ax.legend(frameon=False, fontsize=6, loc="center right")
    N["drift_bad"] = {"per_job_readout_pct": (100 * rows).round(2).tolist(), "labels": labels}
    for ax, s in zip(axs, "abc"): panel_label(ax, s, dx=-0.3)
    fig.savefig(FIG + "Fig8.pdf", bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    st = J("results/basque_basque.json"); an = J("results/basque_basque_analysis.json")
    assert st["design_hash"] == "7851c869eb" and an["qpu_seconds_charged"] == 2466.0
    fig2(); fig3(); fig4(); fig5(st); fig6(an); fig7(); fig8(st, an)
    N["basque_state"] = {"design_hash": st["design_hash"], "pulled_at": st["pulled_at"], "chains": st["chains"], "config": st["config"],
                         "usage_by_job": st["usage_by_job"], "jobs": {k: v["chunks"] for k, v in st["jobs"].items()}, "n_fid_pairs": len(st["fid_pairs"]),
                         "stage_dates": {s: sorted({v["pulled_at"][:10] for v in st["stage_cal"][s].values()}) for s in st["stage_cal"]},
                         "shots_per_circuit": {s: sorted({sum(c.values()) for c in st["counts"][s]}) for s in st["counts"]},
                         "n_circuits": {s: len(st["counts"][s]) for s in st["counts"]}, "failed": st["failed"]}
    N["baseline"] = J("results/baseline.json")
    json.dump(N, open("paper/data/numbers.json", "w"), indent=1, default=float)
    print("figures written to", FIG, "; numbers in paper/data/numbers.json")
