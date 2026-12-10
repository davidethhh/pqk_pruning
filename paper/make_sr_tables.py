"""Tables specific to the Scientific Reports layout: the merged mechanism + W_H table (main Table 3).  Run from the repo root."""
import json
HZ = json.load(open("paper/data/heisenberg.json")); sel = HZ["selector_WH"]
lab = {"marrakesh6:good": "Marr.\\ 6q best", "marrakesh6:bad": "Marr.\\ 6q worst", "marrakesh12:bad": "Marr.\\ 12q worst",
       "kingston12:good": "King.\\ 12q best", "kingston12:bad": "King.\\ 12q worst", "basque:good": "Basque 6q best", "basque:bad": "Basque 6q worst"}
rows = []
for k, l in lab.items():
    r, w = HZ[k], sel[k]; c = r["control_slopes_XYZ"]
    rows.append(f"{l} & {r['sick']} & {r['sick_readout_pct']:.1f} & {c[0]:.2f} / {c[1]:.2f} / {c[2]:.2f} & {r['r_readout']:.2f} & {r['r_readout_scrambled']:.2f} & {r['d']:.2f} & {w['spearman_W']:.3f} & {w['spearman_WH_cal_exactk']:.3f} \\\\")
open("paper/tables/tab_heiswh.tex", "w").write(r"""\begin{table}[t]
\caption{One scrambled qubit explains the residual attenuation, and a calibration-only weight that accounts for it. For each chain: chain index of the qubit with the largest measured readout error (``sick'') and that error; measured slopes of $\langle X\rangle$, $\langle Y\rangle$, $\langle Z\rangle$ on the qubit immediately before it (the control of the CNOT into it); correlation between measured and predicted slopes over the strong observables for the readout model alone ($r_{\rm ro}$) and with one fitted scrambling factor $(1-d)$ on the observables whose Heisenberg support contains the sick qubit; and the rank correlation of the hardware kernel with the noiseless kernel on the observables kept by $W$ and by $W_H$ (same number kept). $W_H$ was formulated after these data were seen.}\label{tab:heiswh}
\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}
\toprule
Chain & sick & $p$ (\%) & control $X/Y/Z$ & $r_{\rm ro}$ & $r_{\rm ro+scr}$ & $d$ & $W$ & $W_H$ \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}
""")
print("wrote paper/tables/tab_heiswh.tex")
