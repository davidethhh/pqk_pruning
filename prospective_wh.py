"""Prospective test of the Heisenberg-aware selector W_H (manuscript Sect. 5.6) on an IBM open-plan device.

The question: given ONLY the public calibration of the day, does W_H pick a better-reproduced sub-kernel than W on a
noisy chain that was never analysed before?  Everything that makes it a test is fixed BEFORE any circuit is submitted
and written to results/prospective_<tag>_prereg.json: the chain (chosen mechanically by `scan`), the two selections
with their hash, the validity criteria and the success metric.  The run itself reuses the frozen basque_experiment.py
machinery unchanged (same circuits, settings, chunking, readout-check circuits in every job, calibration snapshot).

    python prospective_wh.py scan                      # pull today's calibration of the open-plan devices, list every
                                                       #   qualifying chain, pick one by the pre-stated rule
    python prospective_wh.py dry-run                   # whole pipeline on FakeMarrakesh (local), no QPU time
    python prospective_wh.py freeze --from-scan        # write the pre-registration file and submit (asks YES)
    python prospective_wh.py fetch                     # pull finished jobs
    python prospective_wh.py analyze                   # validity criteria, W vs W_H, control-qubit slopes, baselines

Pre-stated chain rule (scan): a linear 6-qubit path in which exactly one qubit has calibrated readout error >= 20 %,
that qubit is interior (chain index 1..4), every other qubit is < 5 %, and every coupler is < 5 %.  Among the
qualifying chains of all devices scanned, prefer a sick qubit at chain index 2 or 3 (so that observables straddle it
on both sides), then the smallest largest-non-sick readout error; ties by device order as given on the command line,
then by qubit tuple.  No chain is ever chosen by hand.

Pre-stated validity (analyze): the readout-check circuits of the run must confirm the sick qubit at >= 20 % and every
other chain qubit at < 5 % (mean over jobs).  If not, the run is VOID BY CRITERION (stale calibration) and is
reported as such; it is neither a success nor a failure of the model.

Pre-stated success metric: Spearman correlation between the hardware kernel and the noiseless kernel on the kept
observables (training block), W_H with exactly the same number of observables as W, compared with W.  Secondary:
the X and Y slopes of the control qubit (index sick-1) below its Z slope by more than three standard errors.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

import basque_experiment as B
from calibration_scan import MAX_2Q_ERROR, chain_profile, dump_calibration, linear_chains
from kernel import gaussian_kernel, median_gamma
from pqk import build_observables, exact_features

RESULTS = Path("results")
SICK_MIN, CLEAN_MAX, N = 0.20, 0.05, 6
DEFAULT_BACKENDS = ["ibm_fez", "ibm_marrakesh", "ibm_kingston"]   # Heron r2 only, like the four devices in the paper
CFG = {"service_name": None, "backend": None, "tag": None, "dataset": "sonar", "n_qubits": N, "n_train": 48, "n_test": 24,
       "shots": 1000, "fid_shots": "matched", "stages": ["pqk_bad"], "max_circuits_per_job": 1000, "budget_minutes": 10.0,
       "keep_fraction": 0.25, "seed": 42, "chains": None, "qpu_safety_factor": 1.5}


# ---------------------------------------------------------------- Heisenberg support and the two weights
def heisenberg_support(o, n: int) -> set[int]:
    """Support of U^dagger O U for the CX ladder CX(0,1)...CX(n-2,n-1): conjugate by the gates in reverse order."""
    pauli = ["I"] * n
    for q, p in zip(o.qubits, o.paulis):
        pauli[q] = p
    back = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
    for c in range(n - 2, -1, -1):
        pc, pt = pauli[c], pauli[c + 1]
        xc, zc, xt, zt = pc in "XY", pc in "ZY", pt in "XY", pt in "ZY"
        pauli[c], pauli[c + 1] = back[(int(xc), int(zc ^ zt))], back[(int(xt ^ xc), int(zt))]
    return {q for q, p in enumerate(pauli) if p != "I"}


def weights(p: np.ndarray, obs, n: int) -> tuple[np.ndarray, np.ndarray]:
    H = [heisenberg_support(o, n) for o in obs]
    W = np.array([np.prod([1 - 2 * p[q] for q in o.qubits]) for o in obs])
    WH = np.array([np.prod([1 - 2 * p[q] for q in H[j] | set(o.qubits)]) for j, o in enumerate(obs)])
    return W, WH


def exact_k(score: np.ndarray, k: int) -> np.ndarray:
    return np.sort(np.lexsort((np.arange(len(score)), -score))[:k])   # exactly k, ties by observable index


def selections(p_cal: np.ndarray, obs, n: int, keep: float) -> dict:
    W, WH = weights(p_cal, obs, n)
    keep_W = B.prune(W, keep_fraction=keep); k = len(keep_W)
    sel = {"keep_fraction": keep, "n_kept": int(k), "W": keep_W.tolist(), "WH_same_count": exact_k(WH, k).tolist(),
           "WH_whole_ties": B.prune(WH, top_k=k).tolist(), "W_values": W.tolist(), "WH_values": WH.tolist()}
    sel["hash"] = hashlib.sha1(json.dumps({"W": sel["W"], "WH": sel["WH_same_count"]}, sort_keys=True).encode()).hexdigest()[:10]
    return sel


# ---------------------------------------------------------------- scan
def qualifying(cal: dict) -> list[dict]:
    out = []
    for c in linear_chains(cal["edges"], N):
        p = chain_profile(cal, c)
        if p is None or max(p["two_qubit"]) >= MAX_2Q_ERROR:
            continue
        r = p["readout"]; sick = [i for i, v in enumerate(r) if v >= SICK_MIN]
        if len(sick) != 1 or sick[0] in (0, N - 1):
            continue
        others = [v for i, v in enumerate(r) if i != sick[0]]
        if max(others) >= CLEAN_MAX:
            continue
        out.append({"backend": cal["backend"], "chain": list(c), "readout": r, "two_qubit": p["two_qubit"], "sick_index": sick[0],
                    "sick_readout": r[sick[0]], "max_other_readout": max(others), "max_2q": max(p["two_qubit"]),
                    "t1_us": [None if cal["t1_s"].get(str(q), cal["t1_s"].get(q)) is None else 1e6 * cal["t1_s"].get(str(q), cal["t1_s"].get(q)) for q in c],
                    "t2_us": [None if cal["t2_s"].get(str(q), cal["t2_s"].get(q)) is None else 1e6 * cal["t2_s"].get(str(q), cal["t2_s"].get(q)) for q in c]})
    return out


def connect(service_name: str | None):
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(name=service_name) if service_name else QiskitRuntimeService()


def scan(backends: list[str], service_name: str | None, from_json: list[str] | None) -> dict:
    cals = []
    if from_json:
        cals = [json.load(open(f)) for f in from_json]
    else:
        svc = connect(service_name)
        for name in backends:
            try:
                b = svc.backend(name)
            except Exception as e:
                print(f"   {name}: not available to this account ({str(e)[:60]})"); continue
            cal = dump_calibration(b); cals.append(cal)
            RESULTS.mkdir(exist_ok=True); json.dump(cal, open(RESULTS / f"calibration_{b.name}.json", "w"), indent=1)
            print(f"   {name}: calibration pulled {cal['pulled_at'][:16]} UTC, {b.num_qubits} qubits")
    order = {name: i for i, name in enumerate(backends)}
    cands = [q for cal in cals for q in qualifying(cal)]
    cands.sort(key=lambda q: (0 if q["sick_index"] in (2, 3) else 1, q["max_other_readout"], order.get(q["backend"], 99), tuple(q["chain"])))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M")
    out = {"scanned_at": datetime.now(timezone.utc).isoformat(), "backends": [c["backend"] for c in cals],
           "rule": {"sick_min": SICK_MIN, "clean_max": CLEAN_MAX, "max_2q": MAX_2Q_ERROR, "sick_interior": True,
                    "order": "sick index in (2,3) first, then smallest max non-sick readout, then backend order, then qubit tuple"},
           "candidates": cands, "chosen": cands[0] if cands else None}
    RESULTS.mkdir(exist_ok=True); path = RESULTS / f"prospective_scan_{stamp}.json"; json.dump(out, open(path, "w"), indent=1)
    print(f"\n== {len(cands)} qualifying chain(s) on {[c['backend'] for c in cals]}; log: {path}")
    for q in cands[:10]:
        print(f"   {q['backend']:14s} {q['chain']}  readout {[f'{100*v:.1f}' for v in q['readout']]}%  sick idx {q['sick_index']}  max other {100*q['max_other_readout']:.1f}%  max 2q {100*q['max_2q']:.2f}%")
    if cands:
        print(f"   CHOSEN by rule: {cands[0]['backend']} {cands[0]['chain']}")
    else:
        print("   no chain qualifies today; do not run. Try again tomorrow (the rule must not be relaxed).")
    json.dump(out, open(RESULTS / "prospective_scan_latest.json", "w"), indent=1)
    return out


# ---------------------------------------------------------------- freeze + submit
def freeze(backend_name: str, chain: list[int], service_name: str | None, dry: bool, tag: str | None) -> None:
    obs = build_observables(N)
    if dry:
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
        backend, svc = FakeMarrakesh(), None
    else:
        svc = connect(service_name); backend = svc.backend(backend_name)
    cal = dump_calibration(backend)
    prof = chain_profile(cal, tuple(chain))
    if prof is None:
        raise SystemExit("chain has missing calibration entries today")
    p_cal = np.array(prof["readout"]); sick = int(np.argmax(p_cal))
    sel = selections(p_cal, obs, N, CFG["keep_fraction"])
    tag = tag or f"{'dry_' if dry else ''}prosp_{backend.name.replace('ibm_', '')}_{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    cfg = dict(CFG, service_name=service_name, backend=backend.name, tag=tag, chains={"good": list(chain), "bad": list(chain)})
    prereg = {"written_at": datetime.now(timezone.utc).isoformat(), "backend": backend.name, "chain": list(chain), "dry_run": dry,
              "calibration_pulled_at": cal["pulled_at"], "readout_cal": p_cal.tolist(), "two_qubit_cal": prof["two_qubit"],
              "t1_us": [None if cal["t1_s"].get(str(q), cal["t1_s"].get(q)) is None else 1e6 * cal["t1_s"].get(str(q), cal["t1_s"].get(q)) for q in chain],
              "t2_us": [None if cal["t2_s"].get(str(q), cal["t2_s"].get(q)) is None else 1e6 * cal["t2_s"].get(str(q), cal["t2_s"].get(q)) for q in chain],
              "sick_index": sick, "control_index": sick - 1, "selection": sel,
              "validity": {"sick_measured_min": SICK_MIN, "others_measured_max": CLEAN_MAX, "evaluated_on": "mean of the readout-check circuits of all jobs"},
              "success_metric": "Spearman(K_hw, K_noiseless on kept obs, training block): WH_same_count vs W; secondary: control qubit X,Y slopes < Z slope by > 3 s.e.",
              "config": cfg}
    qual = qualifying(cal); ok = any(q["chain"] == list(chain) for q in qual)
    prereg["chain_qualifies_at_freeze"] = ok
    if not ok and not dry:
        print("   !! this chain does NOT satisfy the pre-stated rule with the calibration just pulled; refusing to submit")
        print(f"   readout today {[f'{100*v:.1f}' for v in p_cal]}%  2q {[f'{100*v:.2f}' for v in prof['two_qubit']]}%"); return
    RESULTS.mkdir(exist_ok=True)
    ppath = RESULTS / f"prospective_{tag}_prereg.json"; json.dump(prereg, open(ppath, "w"), indent=1)
    spath = B.state_path(cfg)
    if not spath.exists():                                   # pre-registration goes into the state file before the design
        B.save_state({"prereg": prereg, "dry_run": dry}, spath)
    print(f"== pre-registration written: {ppath}")
    print(f"   {backend.name} chain {chain}  readout {[f'{100*v:.1f}' for v in p_cal]}%  sick idx {sick}  T2 {[None if t is None else round(t) for t in prereg['t2_us']]} us")
    print(f"   W keeps {sel['n_kept']} obs; W_H (same count) differs on {sel['n_kept'] - len(set(sel['W']) & set(sel['WH_same_count']))} of them; selection hash {sel['hash']}")
    B.run(cfg, backend, service=svc, dry=dry, submit_only=not dry)
    if dry:
        analyze(cfg["tag"])


# ---------------------------------------------------------------- analysis
def analyze(tag: str) -> dict:
    st = json.load(open(RESULTS / f"basque_{tag}.json")); pre = st["prereg"]; obs = build_observables(N); n = N
    if "pqk_bad" not in st["counts"]:
        raise SystemExit("stage pqk_bad not complete; run `fetch` first")
    Xtr, ytr, Xte, yte = (np.array(st[k]) for k in ("X_train", "y_train", "X_test", "y_test")); ntr = len(Xtr)
    F_ex = exact_features(np.vstack([Xtr, Xte]), obs); F_hw = B.features_from_counts(st["counts"]["pqk_bad"], st["settings"], n, obs, len(F_ex))
    ro = st["readout_counts"]["pqk_bad"]; pm = [B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)]; p_meas = np.mean(pm, axis=0)
    sick, ctrl = pre["sick_index"], pre["control_index"]
    valid = p_meas[sick] >= pre["validity"]["sick_measured_min"] and all(p_meas[i] < pre["validity"]["others_measured_max"] for i in range(n) if i != sick)
    iu = np.triu_indices(ntr, k=1)
    def sp(idx):
        idx = np.asarray(idx); g = median_gamma(F_ex[:ntr][:, idx])
        return float(spearmanr(gaussian_kernel(F_hw[:ntr][:, idx], F_hw[:ntr][:, idx], median_gamma(F_hw[:ntr][:, idx]))[iu],
                               gaussian_kernel(F_ex[:ntr][:, idx], F_ex[:ntr][:, idx], g)[iu]).correlation)
    sel = pre["selection"]; allidx = np.arange(len(obs))
    # baselines computed post hoc (not pre-registered): best-4 qubits by calibration, W from measured readout
    order = np.argsort(np.array(pre["readout_cal"])); q4 = set(int(q) for q in order[:4]); best4 = [i for i, o in enumerate(obs) if set(o.qubits) <= q4]
    Wm, WHm = weights(p_meas, obs, n); k = sel["n_kept"]
    res = {"tag": tag, "backend": st["backend"], "chain": pre["chain"], "valid_by_criterion": bool(valid),
           "readout_cal_pct": [round(100 * float(v), 2) for v in pre["readout_cal"]], "readout_meas_pct": [round(100 * float(v), 2) for v in p_meas],
           "readout_meas_per_job_sick_pct": [round(100 * float(p[sick]), 1) for p in pm],
           "spearman": {"full": sp(allidx), "W": sp(sel["W"]), "WH_same_count": sp(sel["WH_same_count"]), "WH_whole_ties": sp(sel["WH_whole_ties"]),
                        "best4_qubits_posthoc": sp(best4), "W_measured_posthoc": sp(exact_k(Wm, k)), "WH_measured_posthoc": sp(exact_k(WHm, k))},
           "n_kept": {"W": len(sel["W"]), "WH_same_count": len(sel["WH_same_count"]), "WH_whole_ties": len(sel["WH_whole_ties"]), "best4": len(best4)},
           "overlap_W_WH": len(set(sel["W"]) & set(sel["WH_same_count"]))}
    # slopes with s.e. (through-origin regression), all points
    s, se = np.zeros(len(obs)), np.zeros(len(obs))
    for m in range(len(obs)):
        fe, fh = F_ex[:, m], F_hw[:, m]; d = fe @ fe
        s[m] = (fh @ fe) / d if d > 0 else np.nan; r = fh - s[m] * fe
        se[m] = np.sqrt((r @ r) / max(len(r) - 1, 1) / d) if d > 0 else np.nan
    lab = lambda q: {P: (round(float(s[3 * q + i]), 3), round(float(se[3 * q + i]), 3)) for i, P in enumerate("XYZ")}
    res["slopes_1q"] = {f"q{q}": lab(q) for q in range(n)}
    cx, cy, cz = (s[3 * ctrl + i] for i in range(3)); ex, ey, ez = (se[3 * ctrl + i] for i in range(3))
    res["control_qubit"] = {"index": ctrl, "X": float(cx), "Y": float(cy), "Z": float(cz),
                            "XY_below_Z_by_3se": bool((cz - cx) > 3 * np.sqrt(ex ** 2 + ez ** 2) and (cz - cy) > 3 * np.sqrt(ey ** 2 + ez ** 2))}
    # one-parameter scrambled-qubit fit on the strong observables
    m_ = B.chain_metrics(F_hw, F_ex, np.array(pre["readout_cal"]), p_meas, obs, 0.25); strong, pred = m_["strong"], m_["pred_meas"]
    hit = np.array([sick in heisenberg_support(o, n) for o in obs])
    from scipy.optimize import minimize_scalar
    f = lambda d: float(np.nansum((s[strong] - pred[strong] * np.where(hit[strong], 1 - d, 1)) ** 2))
    d = float(minimize_scalar(f, bounds=(0, 1), method="bounded").x)
    r0 = float(np.corrcoef(pred[strong], s[strong])[0, 1]); r1 = float(np.corrcoef((pred * np.where(hit, 1 - d, 1))[strong], s[strong])[0, 1])
    res["scrambled_fit"] = {"d": d, "r_readout": r0, "r_readout_scrambled": r1, "n_strong": int(strong.sum())}
    verdict = ("VOID BY CRITERION (calibration stale: measured readout does not match the pre-registered pattern)" if not valid else
               ("CONFIRMED: W_H >= W on the pre-stated metric" if res["spearman"]["WH_same_count"] >= res["spearman"]["W"] - 1e-3 else "NOT CONFIRMED: W_H < W on the pre-stated metric"))
    res["verdict"] = verdict
    out = RESULTS / f"prospective_{tag}_analysis.json"; json.dump(res, open(out, "w"), indent=1)
    print(f"\n== prospective test {tag} on {st['backend']} chain {pre['chain']}")
    print(f"   readout calibrated {res['readout_cal_pct']}  measured {res['readout_meas_pct']}  (sick idx {sick} per job {res['readout_meas_per_job_sick_pct']})")
    print(f"   valid by criterion: {valid}")
    print("   Spearman vs noiseless (same obs): " + "  ".join(f"{k} {v:.3f}" for k, v in res["spearman"].items()))
    print(f"   kept: {res['n_kept']}  overlap W/W_H {res['overlap_W_WH']}")
    print(f"   control qubit q{ctrl}: X {cx:.2f}±{ex:.2f}  Y {cy:.2f}±{ey:.2f}  Z {cz:.2f}±{ez:.2f}  -> X,Y below Z by >3 s.e.: {res['control_qubit']['XY_below_Z_by_3se']}")
    print(f"   scrambled-qubit fit: r {r0:.2f} -> {r1:.2f}, d = {d:.2f} (strong obs {int(strong.sum())})")
    print(f"   VERDICT: {verdict}\n   saved {out}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["scan", "dry-run", "freeze", "fetch", "analyze"])
    ap.add_argument("--backends", nargs="*", default=DEFAULT_BACKENDS)
    ap.add_argument("--service-name", default=None, help="QiskitRuntimeService(name=...); default: the saved default account")
    ap.add_argument("--from-json", nargs="*", default=None, help="scan saved calibration dumps instead of pulling")
    ap.add_argument("--from-scan", action="store_true", help="freeze: take backend and chain from results/prospective_scan_latest.json")
    ap.add_argument("--backend", default=None); ap.add_argument("--chain", default=None, help="comma-separated physical qubits")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.mode == "scan":
        scan(a.backends, a.service_name, a.from_json)
    elif a.mode == "dry-run":
        freeze("FakeMarrakesh", [int(x) for x in (a.chain or "89,90,91,92,93,94").split(",")], None, dry=True, tag=a.tag)
    elif a.mode == "freeze":
        if a.from_scan:
            ch = json.load(open(RESULTS / "prospective_scan_latest.json"))["chosen"]
            if ch is None:
                raise SystemExit("the latest scan found no qualifying chain; do not run")
            backend, chain = ch["backend"], ch["chain"]
        else:
            if not (a.backend and a.chain):
                raise SystemExit("give --from-scan or --backend and --chain")
            backend, chain = a.backend, [int(x) for x in a.chain.split(",")]
        freeze(backend, chain, a.service_name, dry=False, tag=a.tag)
    elif a.mode == "fetch":
        if not a.tag:
            raise SystemExit("give --tag (printed by freeze)")
        B.fetch(dict(CFG, tag=a.tag, service_name=a.service_name, backend=json.load(open(RESULTS / f"basque_{a.tag}.json"))["backend"]))
    else:
        if not a.tag:
            raise SystemExit("give --tag")
        analyze(a.tag)
