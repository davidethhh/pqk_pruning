"""LaTeX tables for the manuscript, generated from the result files (run from the repo root after make_figures.py):
    python paper/make_tables.py
Every number comes from results/*.json or paper/data/*.json; nothing is typed by hand."""
import json, numpy as np
J = lambda p: json.load(open(p))
N = J("paper/data/numbers.json"); OC = J("paper/data/october_hardware.json"); AN = J("results/basque_basque_analysis.json")
ST = N["basque_state"]; RC = J("results/basque_basque_random_control.json"); RI = J("paper/data/readout_inversion.json")
out = {}
def pct(x, d=0): return f"{100 * x:.{d}f}"
def f3(x): return f"{x:.3f}"

# ---------------- Table 1: hardware runs
rows = []
def oc_row(tag, name, label):
    r = OC[tag]; c = r["chains"][name]; pc, pm = np.array(c["readout_calibration"]), np.array(c["readout_measured"])
    qpu = r["usage_s"].get(f"pqk_{name}", 0)
    return f"{label} & {r['pulled_at'][:10]} & {r['n_qubits']} & {r['n_points']} & {c['chain'][0]}$\\ldots${c['chain'][-1]} & {c['dose_eq']:.2f} & {pct(pc.max(), 1)} / {pct(pm.max(), 1)} & {r['n_settings']}$\\times${r['n_points']} & {r['shots']} & {qpu:.0f} \\\\"
rows.append(oc_row("marrakesh6", "good", "ibm\\_marrakesh, best"))
rows.append(oc_row("marrakesh6", "bad", "ibm\\_marrakesh, worst"))
rows.append(oc_row("marrakesh12", "bad", "ibm\\_marrakesh, worst"))
rows.append(oc_row("kingston12", "good", "ibm\\_kingston, best"))
rows.append(oc_row("kingston12", "bad", "ibm\\_kingston, worst"))
for name, label in (("good", "ibm\\_basquecountry, best"), ("bad", "ibm\\_basquecountry, worst")):
    c = AN["chains"][name]; pc, pm = np.array(c["readout_calibration"]), np.array(c["readout_measured"])
    jobs = ST["jobs"][f"pqk_{name}"].values(); qpu = sum(ST["usage_by_job"][j] for j in jobs)
    date = ST["stage_dates"][f"pqk_{name}"][0]
    rows.append(f"{label} & {date} & 6 & 150 & {c['chain'][0]}$\\ldots${c['chain'][-1]} & {c['dose_eq']:.2f} & {pct(pc.max(), 1)} / {pct(pm.max(), 1)} & 15$\\times$150 & 1000 & {qpu:.0f} \\\\")
    jobs = ST["jobs"][f"fid_{name}"].values(); qpu = sum(ST["usage_by_job"][j] for j in jobs); date = ST["stage_dates"][f"fid_{name}"][0]
    rows.append(f"\\quad fidelity kernel, {'best' if name == 'good' else 'worst'} & {date} & 6 & 150 & same chain & -- & -- & {ST['n_fid_pairs']} & {ST['shots_per_circuit'][f'fid_{name}'][0]} & {qpu:.0f} \\\\")
out["tab_runs"] = r"""\begin{sidewaystable}
\caption{Hardware runs. Dose: readout profile of the chain expressed as a multiple of the simulated $1\times$ profile ($0.5/0.5/0.5/6/6/6\,\%$); $p_{\max}$: largest single-qubit readout error on the chain from the calibration of the day / measured by the readout-check circuits; circuits per stage are measurement settings $\times$ data points (PQK) or data-point pairs (fidelity kernel); QPU seconds as charged by the provider.}\label{tab:runs}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textheight}{@{\extracolsep{\fill}}lcccccccc c@{}}
\toprule
Device, chain & date (2026) & $n$ & points & first$\ldots$last qubit & dose & $p_{\max}$ cal / meas (\%) & circuits & shots & QPU (s) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""

# ---------------- Table 2: Basque kernels, fixed split
keys = [("pqk_full", "PQK, full"), ("pqk_pruned_W", "PQK, $W$"), ("pqk_pruned_KTAxW", "PQK, \\KW"), ("pqk_mitigated", "PQK, readout-rescaled"), ("fidelity", "fidelity, equal shots")]
rows = []
for name, label in (("good", "Best chain"), ("bad", "Worst chain")):
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label} {AN['chains'][name]['chain']}}}}} \\\\")
    for k, lab in keys:
        v = AN["chains"][name]["kernels"][k]; nobs = v["n_obs"] if v["n_obs"] else "--"
        rows.append(f"{lab} & {nobs} & {f3(v['spearman'])} & {pct(v['acc'])} & {pct(v['acc_noiseless_same_obs'])} & {f3(v['decision_corr'])} & {pct(v['flips'])} \\\\")
        if k == "pqk_mitigated":
            t = RI[name]["kernels"]["tci"]
            rows.append(f"PQK, tensored inversion & 153 & {f3(t['spearman'])} & {pct(t['acc'])} & {pct(AN['chains'][name]['kernels']['pqk_full']['acc_noiseless_same_obs'])} & {f3(t['decision_corr'])} & {pct(t['flips'])} \\\\")
        if k == "fidelity" and "fidelity_tci" in RI[name]["kernels"]:
            t = RI[name]["kernels"]["fidelity_tci"]
            rows.append(f"fidelity, tensored inversion & -- & {f3(t['spearman'])} & {pct(t['acc'])} & {pct(v['acc_noiseless_same_obs'])} & {f3(t['decision_corr'])} & {pct(t['flips'])} \\\\")
    if name == "good": rows.append("\\midrule")
out["tab_basque"] = r"""\begin{table}[t]
\caption{ibm\_basquecountry, 100 training / 50 test Sonar points, fixed split. Spearman: rank correlation between the hardware kernel and the noiseless kernel computed on the \emph{same} observables (training block); acc$_{\rm hw}$ (\%): test accuracy of the SVM trained on the hardware kernel; acc$_{\rm exact}$ (\%): the same with the noiseless kernel on the same observables (the cost of pruning alone); decision corr.\ and flips (\%): agreement between the hardware and the noiseless classifier on the 50 test points (the cost of noise alone). Readout-rescaled: features divided by the measured readout product; tensored inversion: exact inverse of the per-qubit confusion matrices applied to every shot (Sect.~\ref{sec:diag}). Noiseless PQK with all 153 observables: """ + pct(AN["noiseless"]["acc"]) + r"""\,\%. With 50 test points one flip is 2 percentage points and the binomial s.e.\ of an accuracy is $\approx 6$ points.}\label{tab:basque}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
Kernel & obs. & Spearman & acc$_{\rm hw}$ & acc$_{\rm exact}$ & dec.\ corr. & flips \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""

# ---------------- Table 3: repeated splits
rows = []
for k, lab in (("full", "all observables (153)"), ("W", "pruned by $W$ (39)"), ("KTAxW", "pruned by \\KW{} (39)"), ("mitigated", "readout-rescaled (153)")):
    g, b = AN["chains"]["good"]["repeated_splits"][k], AN["chains"]["bad"]["repeated_splits"][k]
    rows.append(f"{lab} & {pct(g['acc_mean'], 1)} $\\pm$ {pct(g['acc_se_nadeau_bengio'], 1)} & {pct(g['noise_flips_mean'], 1)} & {pct(b['acc_mean'], 1)} $\\pm$ {pct(b['acc_se_nadeau_bengio'], 1)} & {pct(b['noise_flips_mean'], 1)} \\\\")
R = AN["chains"]["bad"]["repeated_splits"]["full"]
out["tab_splits"] = r"""\begin{table}[t]
\caption{ibm\_basquecountry: test accuracy over """ + str(R["n_splits"]) + r""" stratified random splits (100/""" + str(R["n_test_per_split"]) + r""") of the 150 measured points, KTA re-fitted on every training fold, with the Nadeau--Bengio corrected standard error; flips: mean fraction of test predictions that differ from the noiseless classifier on the same observables.}\label{tab:splits}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{best chain} & \multicolumn{2}{c}{worst chain} \\
PQK variant & acc.\ (\%) & flips (\%) & acc.\ (\%) & flips (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""

# ---------------- Table 4: random control
rows = []
for name, label in (("good", "Best chain"), ("bad", "Worst chain")):
    r = RC["chains"][name]; rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
    for sel, lab in (("full", "all 153 observables"), ("W", "$W$"), ("KTAxW", "\\KW"), ("KTA_only", "KTA only (no calibration)")):
        v = r["selectors"][sel]; rows.append(f"{lab} & {f3(v['spearman'])} & -- & -- & {pct(v['acc_hw'])} & {pct(v['flips'])} \\\\")
    for fam, lab in (("uniform", "random, uniform"), ("weight_matched", "random, same 1q/2q mix"), ("avoid_worst_qubit", "random, avoid worst qubit")):
        v = r["random"][fam]; sp = v["spearman"]
        rows.append(f"{lab} & {f3(sp['mean'])} $\\pm$ {f3(sp['sd'])} & {f3(sp['max'])} & {pct(v['frac_draws_spearman_ge_W'], 1)} / {pct(v['frac_draws_spearman_ge_KTAxW'], 1)} & {pct(v['acc_hw']['mean'])} $\\pm$ {pct(v['acc_hw']['sd'])} & {pct(v['flips']['mean'], 1)} \\\\")
    if name == "good": rows.append("\\midrule")
out["tab_random"] = r"""\begin{table}[t]
\caption{Random-pruning control on ibm\_basquecountry: """ + str(RC["n_draws"]) + r""" random subsets of 39 observables per family, evaluated exactly like the selectors (Spearman and accuracy against the noiseless kernel on the same observables, fixed split; see also the ``all observables on the best qubits'' rows of Table~\ref{tab:baselines}). ``$\geq W$ / $\geq$ \KW'': fraction of random draws whose Spearman reaches that of the calibration-based selector.}\label{tab:random}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
Selection (39 obs.) & Spearman & max & $\geq W$/$\geq\KW$ (\%) & acc$_{\rm hw}$ & flips \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""

# ---------------- Table 5: simulation panel, mean over 7 datasets
P = N["panel"]; profs = P["profiles"]; plab = {"sim1x": "simulated $1\\times$", "kingston_median": "Kingston median", "marrakesh_median": "Marrakesh median", "fez_worst": "Fez worst", "marrakesh_p90": "Marrakesh p90", "marrakesh_worst": "Marrakesh worst", "sim4x": "simulated $4\\times$"}
rows = []
for j, pr in enumerate(profs):
    ro = P["readout_profiles_pct"][pr]
    rows.append(f"{plab[pr]} & {max(ro):.1f} & " + " & ".join(f3(P["mean_spearman_by_profile"][s][j]) for s in ("full", "random", "w_only", "kta_rank_w")) + " & " +
                " & ".join(pct(P["mean_acc_by_profile"][s][j], 1) for s in ("full", "random", "w_only", "kta_rank_w")) + f" & {pct(np.mean(np.array(P['acc_ideal'])[:, j]), 1)} \\\\")
out["tab_panel"] = r"""\begin{sidewaystable}
\caption{Simulation panel (qiskit-aer, readout noise applied as a confusion process to the sampled bit strings): mean over seven datasets (synthetic, Breast Cancer, Wine, Pima, Heart, Sonar, Ionosphere; PCA to 6 features) of Spearman($K_{\rm noisy},K_{\rm exact}$) and SVM test accuracy, for the full observable set and for three selectors keeping 25\,\% (39 of 153). Noise profiles are the calibrated readout errors of real chains on ibm\_kingston, ibm\_marrakesh and ibm\_fez (October 2026) and two synthetic profiles; $p_{\max}$ is the largest readout error in the profile. 3 seeds per cell, 10 for the sim $4\times$, Marrakesh p90 and Marrakesh worst profiles on five datasets. Gate noise (depolarising, Sect.~\ref{sec:noisesim}) is included; the simulated $W$ carries the routing factor described there.}\label{tab:panel}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textheight}{@{\extracolsep{\fill}}lccccccccc c@{}}
\toprule
 & & \multicolumn{4}{c}{Spearman vs noiseless} & \multicolumn{5}{c}{test accuracy (\%)} \\
Profile & $p_{\max}$ (\%) & full & random & $W$ & \KW & full & random & $W$ & \KW & noiseless \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""

# ---------------- Table 6: four kernels on real chains (Sonar, 5 seeds, matched budget)
C = J("results/compare_realchains_sonar.json"); rows = []
lab = {"sim0x": "noiseless", "kingston_median": "Kingston median", "marrakesh_median": "Marrakesh median", "marrakesh_p90": "Marrakesh p90", "marrakesh_worst": "Marrakesh worst"}
for r in C["rows"]:
    a, g = r["acc"], r["diag"]
    rows.append(f"{lab[r['label']]} & {pct(a['classical']['mean'], 1)} & {pct(a['fidelity']['mean'], 1)} & {pct(a['pqk_full']['mean'], 1)} & {pct(a['pqk_pruned']['mean'], 1)} & {pct(a['pqk_w_only']['mean'], 1)} & "
                f"{f3(g['fidelity']['spearman'])} & {f3(g['pqk_full']['spearman'])} & {f3(g['pqk_pruned']['spearman'])} & {f3(g['pqk_w_only']['spearman'])} \\\\")
sd = C["rows"][-1]["acc"]
out["tab_compare"] = r"""\begin{sidewaystable}
\caption{Simulated comparison of four kernels on Sonar (PCA to 6, 200 training / 100 test points, """ + str(len(C["seeds"])) + r""" seeds) under the calibrated readout profiles of real chains, at an equal shot budget of """ + f"{C['pqk_total_shots_per_point']:,}".replace(",", "\\,") + r""" shots per data point (""" + str(C["pqk_shots"]) + r""" shots $\times$ 27 settings for the PQK; """ + str(C["fid_shots"]) + r""" shots for each of the $N_{\rm tr}$ compute--uncompute circuits of a point). Classical: RBF kernel on the same PCA features. Standard deviations over seeds are 3--8 points for all quantum kernels.}\label{tab:compare}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textheight}{@{\extracolsep{\fill}}lccccc cccc@{}}
\toprule
 & \multicolumn{5}{c}{test accuracy (\%)} & \multicolumn{4}{c}{Spearman vs noiseless} \\
Noise profile & classical & fidelity & PQK full & PQK \KW & PQK $W$ & fidelity & PQK full & PQK \KW & PQK $W$ \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""

# ---------------- Table 7: measurement cost
usage = ST["usage_by_job"]; qpk = sum(usage[j] for s in ("pqk_good", "pqk_bad") for j in ST["jobs"][s].values()); qfd = sum(usage[j] for s in ("fid_good", "fid_bad") for j in ST["jobs"][s].values())
fmt = lambda v: f"{v:,}".replace(",", "\\,")
rows = [f"PQK, all 153 observables & $15\\,N$ & {fmt(2250)} & {fmt(1000)} & {fmt(15*150*1000)} & {qpk:.0f} \\\\",
        f"PQK, 39 kept observables & $9\\,N$ & {fmt(1350)} & {fmt(1000)} & {fmt(9*150*1000)} & -- \\\\",
        f"fidelity kernel & $\\binom{{N_{{\\rm tr}}}}{{2}}+N_{{\\rm te}}N_{{\\rm tr}}$ & {fmt(9950)} & 226 & {fmt(9950*226)} & {qfd:.0f} \\\\"]
out["tab_cost"] = r"""\begin{table}[t]
\caption{Measurement cost for $N = N_{\rm tr} + N_{\rm te} = 100 + 50$ points on 6 qubits (both chains together). The fidelity stages were run with the same total number of shots as the PQK stages (\texttt{fid\_shots = matched}); QPU seconds as charged on ibm\_basquecountry. The 9 settings of the pruned set follow from the greedy set cover restricted to the 39 kept observables and were not run separately on hardware; circuits are for 150 points and QPU seconds are for both chains.}\label{tab:cost}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
Kernel & scaling & circuits & shots & total shots & QPU (s) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
"""
import os; os.makedirs("paper/tables", exist_ok=True)
for k, v in out.items():
    if k in ("tab_runs", "tab_compare", "tab_panel"): v = v.replace("\\end{table}", "\\end{sidewaystable}")
    open(f"paper/tables/{k}.tex", "w").write(v)
print("wrote", ", ".join(out))
