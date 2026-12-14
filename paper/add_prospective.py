"""Turn the pre-registered prospective W_H test into its paper insertions.

Reads results/prospective_<tag>_analysis.json (written by `prospective_wh.py analyze --tag <tag>`)
and results/basque_<tag>.json (the frozen design with its prereg block) and writes

  paper/tables/tab_heiswh.tex          Table 3 regenerated with one extra row, separated by a rule
  paper/prospective_paragraph.tex      the paragraph for the last Results subsection
  paper/data/prospective.json          the numbers check_claims.py asserts against

The paragraph templates below were written BEFORE the run (see README_prospective.md, "Paper text")
so that the description of the outcome is pre-registered along with the test. Only the numbers are
filled in; the sentence chosen depends on the verdict string that analyze() wrote.

Usage (from the repository root):   python3 paper/add_prospective.py --tag <tag>
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"

TEMPLATES = {
    "CONFIRMED": (
        "Finally, we tested $W_H$ prospectively. Before any data were taken we froze a design on \\ibm{{{backend}}} "
        "(physical qubits {chain}, {n_train} training and {n_test} test points, one job of {n_circ} circuits at 1\\,000 shots), "
        "chosen by a pre-registered rule from the public calibration alone: exactly one interior qubit with readout error "
        "above $30\\,\\%$ (chain index {sick}, calibrated {p_cal}\\,\\%, measured {p_meas}\\,\\%) and the rest below $5\\,\\%$. "
        "The pre-registered primary outcome was $\\Delta=\\rho(W_H)-\\rho(W)$ on the same number of kept observables, with "
        "confirmation requiring $\\Delta>0.01$ and a bootstrap interval excluding zero. The run gave "
        "$\\rho(W)={rho_W}$ and $\\rho(W_H)={rho_WH}$, $\\Delta={delta}$ (95\\,\\% bootstrap over training points "
        "[{lo}, {hi}]), so the pre-registered criterion was met. The mechanism tests behaved as on the retrospective chains: "
        "the control qubit's $X$, $Y$ and $Z$ slopes were {cx}, {cy} and {cz}, and the scrambled-qubit fit raised "
        "$r$ from {r0} to {r1} with $d={d}$ (Table~\\ref{{tab:heiswh}}, last row). $W_H$ {best4_clause} the best-four-qubit "
        "baseline ({rho_b4})."
    ),
    "NOT CONFIRMED": (
        "Finally, we tested $W_H$ prospectively. Before any data were taken we froze a design on \\ibm{{{backend}}} "
        "(physical qubits {chain}, {n_train} training and {n_test} test points, one job of {n_circ} circuits at 1\\,000 shots), "
        "chosen by a pre-registered rule from the public calibration alone: exactly one interior qubit with readout error "
        "above $30\\,\\%$ (chain index {sick}, calibrated {p_cal}\\,\\%, measured {p_meas}\\,\\%) and the rest below $5\\,\\%$. "
        "The pre-registered primary outcome was $\\Delta=\\rho(W_H)-\\rho(W)$ on the same number of kept observables, with "
        "confirmation requiring $\\Delta>0.01$ and a bootstrap interval excluding zero. The run gave "
        "$\\rho(W)={rho_W}$ and $\\rho(W_H)={rho_WH}$, $\\Delta={delta}$ (95\\,\\% bootstrap over training points "
        "[{lo}, {hi}]): $W_H$ was worse than $W$ on this chain, and the pre-registered criterion was not met. The control "
        "qubit's $X$, $Y$ and $Z$ slopes were {cx}, {cy} and {cz}, and the scrambled-qubit fit changed $r$ from {r0} to {r1} "
        "with $d={d}$ (Table~\\ref{{tab:heiswh}}, last row). We report this as evidence against the generality of the "
        "one-scrambled-qubit picture: the retrospective agreement on four chains does not transfer to every chain with the "
        "same calibration signature, and $W_H$ should be read as a diagnosis-driven candidate rather than a drop-in selector."
    ),
    "NOT EXERCISED": (
        "Finally, we tested $W_H$ prospectively. Before any data were taken we froze a design on \\ibm{{{backend}}} "
        "(physical qubits {chain}, {n_train} training and {n_test} test points, one job of {n_circ} circuits at 1\\,000 shots), "
        "chosen by a pre-registered rule from the public calibration alone: exactly one interior qubit with readout error "
        "above $30\\,\\%$ (chain index {sick}, calibrated {p_cal}\\,\\%, measured {p_meas}\\,\\%) and the rest below $5\\,\\%$. "
        "The pre-registered primary outcome was $\\Delta=\\rho(W_H)-\\rho(W)$ on the same number of kept observables, with "
        "confirmation requiring $\\Delta>0.01$ and a bootstrap interval excluding zero. The run gave "
        "$\\rho(W)={rho_W}$ and $\\rho(W_H)={rho_WH}$, $\\Delta={delta}$ (95\\,\\% bootstrap over training points "
        "[{lo}, {hi}]), which neither confirms nor rejects the selector: on this chain the sick qubit did not scramble its "
        "neighbour (control slopes {cx}, {cy}, {cz}; fitted $d={d}$, $r$ {r0}$\\to${r1}; Table~\\ref{{tab:heiswh}}, last row), "
        "so $W$ and $W_H$ kept nearly the same observables and the test had nothing to discriminate. A high readout error is "
        "therefore not by itself a predictor of scrambling, and the retrospective chains where $W_H$ helped are the ones where "
        "the control-qubit signature was present."
    ),
    "NOT EXERCISED (mechanism present)": (
        # Written 2026-12-14 AFTER attempt 2 (ibm_fez): the pre-written NOT EXERCISED text assumed a small Delta because of no scrambling;
        # the data showed strong scrambling with a small Delta because W was already near its ceiling.  The verdict class is unchanged;
        # only the wording is post hoc, and the paragraph says so.
        "Finally, we tested $W_H$ prospectively, with the chain rule, validity criterion, outcome rule and analysis fixed before any "
        "circuit was submitted (Methods). A first attempt on \\ibm{{marrakesh}} was void by the pre-registered criterion, two chain qubits "
        "having drifted from $0.6\\,\\%$ and $1.3\\,\\%$ to $14\\,\\%$ and $18\\,\\%$ readout error within 100 minutes of calibration "
        "(Supplementary Table~S10). The second attempt ran on \\ibm{{{backend}}}, physical qubits {chain}, with qubit {sick_phys} at "
        "{p_cal}\\,\\% calibrated and {p_meas}\\,\\% measured and the five others at most $1.1\\,\\%$ ({n_train} training and {n_test} test "
        "points, one job of {n_circ} circuits). The pre-registered mechanism tests all held: control-qubit $X$ and $Y$ slopes of {cx} and {cy} "
        "against $Z$ {cz}; target-side $Z$ {tz} against $X$ {tx}; hit/unhit slope ratio {ratio}; $r$ from {r0} to {r1} with $d={d}$ "
        "(Table~\\ref{{tab:heiswh}}, last row). The pre-registered primary outcome was not met: $\\Delta=\\rho(W_H)-\\rho(W)={delta}$ "
        "(95\\,\\% bootstrap [{lo}, {hi}]), positive but below the $0.01$ we had fixed, so by our own rule the test is reported as not "
        "exercised. The reason is a ceiling, not an absence of scrambling: $W$ kept {n_hit_W} scrambled observables (mean slope "
        "{slope_dropped}) that $W_H$ replaced by unscrambled ones ({slope_added}), but with five clean qubits $\\rho(W)$ is already {rho_W} "
        "and would be {rho_W_ceiling} even with those features measured exactly, so the largest attainable $\\Delta$ was {delta_max}, of "
        "which $W_H$ obtained {delta_abs}. Our pre-registered effect-size prediction ($\\Delta\\geq0.025$ for $d\\geq0.35$) was therefore "
        "wrong: it ignored how close $W$ sits to its ceiling when one sick qubit has clean neighbours. $W_H$ {best4_clause} the "
        "best-four-qubit baseline ({rho_WH} vs {rho_b4}). The wording of this paragraph is post hoc; the verdict class is not, and the text "
        "pre-written for it, which assumed no scrambling, was discarded (Supplementary Note on the prospective test)."
    ),
    "VOID": (
        "% VOID BY CRITERION: the measured readout pattern did not match the pre-registered one (stale calibration). "
        "Per the pre-registration this run is reported in Supplementary Information only, not in the main text."
    ),
}


def ceiling_numbers(st, res, sick):
    """How much Delta was attainable: rho(W) with W's scrambled features replaced by their exact values."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    import prospective_wh as P, basque_experiment as B
    from pqk import build_observables, exact_features
    from kernel import gaussian_kernel, median_gamma
    from scipy.stats import spearmanr
    n = 6; obs = build_observables(n); pre = st["prereg"]
    Xtr = np.array(st["X_train"]); Xte = np.array(st["X_test"]).reshape(-1, n); ntr = len(Xtr)
    F_ex = exact_features(np.vstack([Xtr, Xte]), obs); F_hw = B.features_from_counts(st["counts"]["pqk_bad"], st["settings"], n, obs, len(F_ex))
    s = np.array([(F_hw[:, m] @ F_ex[:, m]) / (F_ex[:, m] @ F_ex[:, m]) for m in range(len(obs))])
    hit = np.array([sick in P.heisenberg_support(o, n) for o in obs])
    W, WH = set(pre["selection"]["W"]), set(pre["selection"]["WH_same_count"])
    only_W, only_H = sorted(W - WH), sorted(WH - W)
    def sp(idx, A, Bm):
        idx = np.asarray(idx); iu = np.triu_indices(ntr, k=1)
        return float(spearmanr(gaussian_kernel(A[:ntr][:, idx], A[:ntr][:, idx], median_gamma(A[:ntr][:, idx]))[iu],
                               gaussian_kernel(Bm[:ntr][:, idx], Bm[:ntr][:, idx], median_gamma(Bm[:ntr][:, idx]))[iu]).correlation)
    F_fix = np.where(np.isin(np.arange(len(obs)), only_W)[None, :], F_ex, F_hw)
    rho_W, rho_ceiling = sp(sorted(W), F_hw, F_ex), sp(sorted(W), F_fix, F_ex)
    return {"n_hit_W": int(sum(hit[m] for m in only_W)), "slope_dropped": fmt(float(np.nanmean(s[only_W])), 2),
            "slope_added": fmt(float(np.nanmean(s[only_H])), 2), "rho_W_ceiling": fmt(rho_ceiling), "delta_max": f"{rho_ceiling - rho_W:.3f}",
            "_raw": {"rho_W_ceiling": rho_ceiling, "n_hit_W": int(sum(hit[m] for m in only_W)),
                     "slope_dropped": float(np.nanmean(s[only_W])), "slope_added": float(np.nanmean(s[only_H]))}}


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main(tag):
    res = json.load(open(ROOT / "results" / f"prospective_{tag}_analysis.json"))
    st = json.load(open(ROOT / "results" / f"basque_{tag}.json"))
    pre = st["prereg"]
    v = res["verdict"]
    key = "CONFIRMED" if v.startswith("CONFIRMED") else "NOT CONFIRMED" if v.startswith("NOT CONFIRMED") \
        else "NOT EXERCISED" if v.startswith("NOT EXERCISED") else "VOID"
    if key == "NOT EXERCISED" and res["mechanism"]["control_side_XY_below_Z_3se"] and res["mechanism"]["target_side_Z_below_X_3se"]:
        key = "NOT EXERCISED (mechanism present)"
    sick = int(pre["sick_index"]) if "sick_index" in pre else int(max(range(len(res["readout_cal_pct"])), key=lambda i: res["readout_cal_pct"][i]))
    ctrl = sick - 1
    sl = res["slopes_1q"][f"q{ctrl}"]
    S, fit = res["spearman"], res["scrambled_fit"]
    lo, hi = res["delta_bootstrap_95"]
    n_circ = 15 * (res["n_train"] + res["n_test"]) + 2
    fields = dict(backend=res["backend"].replace("ibm_", ""), chain=", ".join(str(q) for q in res["chain"]),
                  n_train=res["n_train"], n_test=res["n_test"], n_circ=n_circ, sick=sick,
                  p_cal=f"{res['readout_cal_pct'][sick]:.1f}", p_meas=f"{res['readout_meas_pct'][sick]:.1f}",
                  rho_W=fmt(S["W"]), rho_WH=fmt(S["WH_same_count"]), delta=f"{res['delta_WH_minus_W']:+.3f}",
                  lo=f"{lo:+.3f}", hi=f"{hi:+.3f}", cx=fmt(sl["X"][0], 2), cy=fmt(sl["Y"][0], 2), cz=fmt(sl["Z"][0], 2),
                  r0=fmt(fit["r_readout"], 2), r1=fmt(fit["r_readout_scrambled"], 2), d=fmt(fit["d"], 2),
                  rho_b4=fmt(S["best4_qubits"]),
                  best4_clause="matched or exceeded" if res["secondary_WH_ge_best4"] else "fell below")
    if key == "NOT EXERCISED (mechanism present)":
        fields.update(ceiling_numbers(st, res, sick))
        fields["sick_phys"] = res["chain"][sick]
        tz, tx = res["slopes_1q"][f"q{sick+1}"]["Z"][0], res["slopes_1q"][f"q{sick+1}"]["X"][0]
        fields.update(tz=fmt(tz, 2), tx=fmt(tx, 2), ratio=fmt(res["mechanism"]["hit_vs_unhit_slope_ratio"], 2), delta_abs=f"{res['delta_WH_minus_W']:.3f}")
    para = TEMPLATES[key].format(**fields)
    (PAPER / "prospective_paragraph.tex").write_text(para + "\n")

    # Table 3 row (same columns as make_sr_tables.py)
    label = f"Prosp.\\ {fields['backend'].capitalize()[:5]}.\\ 6q"
    row = (f"{label} & {sick} & {fields['p_meas']} & {fields['cx']} / {fields['cy']} / {fields['cz']} & "
           f"{fields['r0']} & {fields['r1']} & {fields['d']} & {fields['rho_W']} & {fields['rho_WH']} \\\\")
    tab = (PAPER / "tables" / "tab_heiswh.tex").read_text()
    if "Prosp." not in tab:
        tab = tab.replace("\\botrule", "\\midrule\n" + row + "\n\\botrule")
        tab = tab.replace("$W_H$ was formulated after these data were seen.",
                          "$W_H$ was formulated after the seven retrospective chains were seen; the last row is the pre-registered "
                          "prospective test (Methods), run after $W_H$ was fixed.")
        (PAPER / "tables" / "tab_heiswh.tex").write_text(tab)

    json.dump({"tag": tag, "verdict_class": key, **{k: fields[k] for k in ("rho_W", "rho_WH", "delta", "lo", "hi", "cx", "cy", "cz", "r0", "r1", "d", "rho_b4", "p_meas")},
               "ceiling": fields.get("_raw"), "raw": res}, open(PAPER / "data" / "prospective.json", "w"), indent=1)
    print(f"verdict class: {key}\n\nparagraph -> paper/prospective_paragraph.tex\nrow       -> paper/tables/tab_heiswh.tex\n"
          f"numbers   -> paper/data/prospective.json\n\nNext: \\input{{prospective_paragraph}} at the end of the last Results "
          f"subsection (after Table 3), add the Methods sentence from README_prospective.md, run check_claims.py.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); main(ap.parse_args().tag)
