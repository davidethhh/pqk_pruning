"""Prospective test of the Heisenberg-aware selector W_H (manuscript Sect. 5.6) on an IBM open-plan device.

The question: given ONLY the public calibration of the day, does W_H pick a better-reproduced sub-kernel than W on a
noisy chain that was never analysed before?  Everything that makes it a test is fixed BEFORE any circuit is submitted
and written to results/prospective_<tag>_prereg.json: the chain (chosen mechanically by `scan`), the two selections
with their hash, the validity criteria and the success metric.  The run itself reuses the frozen basque_experiment.py
machinery unchanged (same circuits, settings, chunking, readout-check circuits in every job, calibration snapshot).

    python prospective_wh.py scan                      # pull today's calibration of the open-plan devices, list every
                                                       #   qualifying chain, pick one by the pre-stated rule
    python prospective_wh.py dry-run                   # whole pipeline on FakeMarrakesh (local), no QPU time
    python prospective_wh.py preflight                 # rev. 4: run the two readout-check circuits on the candidate chain(s)
                                                       #   in rule order (about 3 s of QPU each); MATCH or NO MATCH
    python prospective_wh.py freeze --from-preflight   # write the pre-registration file and submit (asks YES)
    python prospective_wh.py fetch                     # pull finished jobs
    python prospective_wh.py analyze                   # validity criteria, W vs W_H, control-qubit slopes, baselines

Pre-stated chain rule (scan): a linear 6-qubit path in which exactly one qubit has calibrated readout error >= 30 %,
that qubit is interior (chain index 1..4), every other qubit is < 5 %, and every coupler is < 5 %.  Among the
qualifying chains of all devices scanned, prefer a sick qubit at chain index 2 or 3 (so that observables straddle it
on both sides), then the smallest largest-non-sick readout error; ties by device order as given on the command line,
then by qubit tuple.  No chain is ever chosen by hand.
Rev. 4 additions (written 2026-12-11 after attempt 1 was void; apply to attempt 2 onward): the control qubit (sick-1) must
have calibrated T2 >= 60 us; the candidate's readout is MEASURED by a pre-flight job of the two check circuits before the
design is frozen, and the run proceeds only on MATCH; a qubit measured outside the pattern is not retried the same day;
every attempt is reported.

Pre-stated validity (analyze): the readout-check circuits of the run must confirm the sick qubit at >= 30 % and every
other chain qubit at < 5 % (mean over jobs).  If not, the run is VOID BY CRITERION (stale calibration) and is
reported as such; it is neither a success nor a failure of the model.

Pre-stated primary outcome: Delta = Spearman(hardware kernel vs noiseless kernel on the kept observables, training block)
for W_H with exactly the same number of observables as W (ties by observable index), minus the same for W; bootstrap
over the training points gives its 95 % interval.  CONFIRMED if Delta > 0.01 and the lower bound > 0; NOT CONFIRMED if the
upper bound < 0; otherwise NOT EXERCISED (no resolvable scrambling on this chain; the fitted d is reported).  Under the
scrambled-qubit model with the smallest d seen so far (0.35) the predicted Delta is >= 0.025 against a resolution of
about 0.002 at 56 training points.  Mechanism tests (co-primary): X, Y slopes of the control qubit (sick-1) below its Z
slope by > 3 s.e.; Z slope of the qubit after the sick one below its X slope by > 3 s.e.; hit/unhit slope ratio < 1.
Secondary: W_H >= all observables on the 4 best-readout qubits.  The chain is listed in the canonical order of
linear_chains; the CX ladder runs along that order, so "control" means chain index sick-1.
Resuming: if a frozen design exists under the tag, `freeze` resubmits only missing chunks and never rewrites the
pre-registration.  Budget: the remaining allowance of the plan (28-day rolling window) is read from service.usage()
or typed in from the dashboard, and the run is refused if it does not fit.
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
SICK_MIN, CLEAN_MAX, N = 0.30, 0.05, 6          # 0.30: calibrated 21 % qubits measured 1-9 % in October; >= 33 % always confirmed
DEFAULT_BACKENDS = ["ibm_fez", "ibm_marrakesh", "ibm_kingston"]   # Heron r2 only, like the four devices in the paper
CFG = {"service_name": None, "backend": None, "tag": None, "dataset": "sonar", "n_qubits": N, "n_train": 56, "n_test": 8,
       "shots": 1000, "fid_shots": "matched", "stages": ["pqk_bad"], "max_circuits_per_job": 1000, "budget_minutes": 10.0,
       "keep_fraction": 0.25, "seed": 42, "chains": None, "qpu_safety_factor": 1.1}   # 64 points x 15 settings + 2 checks = 962 circuits: ONE job
# qpu_safety_factor 1.2 -> 1.1 on 2026-12-12: attempt 1 (identical job) cost 264 s against an estimate of 267 s, so the factor now has an
# empirical basis; it is a budget guard only and has no effect on what is measured or how it is judged.


CONTROL_T2_MIN_US = 60.0   # rev. 4 (attempt 2 onward): the control qubit (sick-1) must have T2 >= 60 us, so that dephasing of its
                           #   X/Y cannot mimic the control-side scrambling signature (attempt 1: control T2 = 22 us)
PREFLIGHT_SHOTS = 1000     # rev. 4: two readout-check circuits run BEFORE the design is frozen (about 3 s of QPU)
MAX_PREFLIGHTS_PER_CALL = 2
EXCLUDED = RESULTS / "prospective_excluded_qubits.json"   # qubits measured outside the pattern today; never retried the same day
DELTA_MIN = 0.01        # pre-stated: CONFIRMED needs Spearman(W_H) - Spearman(W) > DELTA_MIN and bootstrap 2.5 % bound > 0
N_BOOT = 1000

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
            RESULTS.mkdir(exist_ok=True); json.dump(cal, open(RESULTS / f"calibration_{b.name}_{cal['pulled_at'][:10]}.json", "w"), indent=1)   # dated: the October dumps used by the paper are never overwritten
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


# ---------------------------------------------------------------- pre-flight (rev. 4)
def today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_excluded() -> dict:
    """{backend: {qubit(str): {"measured": p, "calibrated": p_cal, "when": iso, "source": tag}}}.
    Rev. 4.1 (2026-12-12): an entry stays in force while the qubit's calibrated readout value is unchanged (i.e. until IBM
    re-measures it), and at most 7 days; entries without a stored calibrated value (rev. 4) count for their day only."""
    d = json.load(open(EXCLUDED)) if EXCLUDED.exists() else {}
    now = datetime.now(timezone.utc)
    out = {}
    for b, qs in d.items():
        for q, e in qs.items():
            age_days = (now - datetime.fromisoformat(e["when"])).days
            if ("calibrated" in e and age_days < 7) or e["when"][:10] == today_utc():
                out.setdefault(b, {})[q] = e
    return out


def still_excluded(entry: dict, calibrated_now: float) -> bool:
    """An exclusion lapses once the calibrated value for that qubit has changed (the table was refreshed)."""
    if "calibrated" not in entry:
        return True                                   # rev. 4 entries: same-day only, already filtered by load_excluded
    return abs(float(entry["calibrated"]) - float(calibrated_now)) < 5e-4


def exclude(backend: str, qubits: dict[int, float], source: str, calibrated: dict[int, float] | None = None) -> None:
    d = json.load(open(EXCLUDED)) if EXCLUDED.exists() else {}
    d.setdefault(backend, {}).update({str(q): {"measured": float(p), "calibrated": None if calibrated is None else float(calibrated[q]),
                                               "when": datetime.now(timezone.utc).isoformat(), "source": source} for q, p in qubits.items()})
    RESULTS.mkdir(exist_ok=True); json.dump(d, open(EXCLUDED, "w"), indent=1)


def violating(p_meas: np.ndarray, sick: int) -> dict[int, float]:
    """Chain indices whose measured readout breaks the pre-stated pattern (sick >= SICK_MIN, others < CLEAN_MAX)."""
    bad = {i: float(v) for i, v in enumerate(p_meas) if i != sick and v >= CLEAN_MAX}
    if p_meas[sick] < SICK_MIN:
        bad[sick] = float(p_meas[sick])
    return bad


def exclusions_from_void_runs(backend_name: str) -> dict[int, float]:
    """Qubits of today's VOID runs on this backend whose measured readout broke the pattern (e.g. attempt 1)."""
    out = {}
    for f in sorted(RESULTS.glob("prospective_*_analysis.json")):
        a = json.load(open(f))
        if a.get("backend") != backend_name or a.get("valid_by_criterion", True):
            continue
        sp = B.state_path(dict(CFG, tag=a["tag"]))
        if not sp.exists():
            continue
        st = json.load(open(sp))
        when = (st.get("prereg", {}).get("written_at") or "")[:10]
        if when != today_utc():
            continue
        p = np.array(a["readout_meas_pct"]) / 100; sick = int(np.argmax(np.array(a["readout_cal_pct"])))
        out.update({a["chain"][i]: (v, a["readout_cal_pct"][i] / 100) for i, v in violating(p, sick).items()})
    return out


def check_circuits(n: int):
    from qiskit import QuantumCircuit
    zeros = QuantumCircuit(n, n); zeros.measure(range(n), range(n))
    ones = QuantumCircuit(n, n); ones.x(range(n)); ones.measure(range(n), range(n))
    return [zeros, ones]


def measure_readout(backend, chain: list[int], shots: int) -> tuple[np.ndarray, str, dict]:
    """Run the two readout-check circuits on the chain (job mode, not batch) and return the per-qubit error, job id, counts."""
    from qiskit_ibm_runtime import SamplerV2
    circs = B.transpile_to(backend, check_circuits(len(chain)), chain)
    job = SamplerV2(mode=backend).run(circs, shots=shots)
    res = job.result(); cnts = [r.data.c.get_counts() for r in res]
    jid = getattr(job, "job_id", lambda: "local")(); jid = jid if isinstance(jid, str) else "local"
    return B.readout_from_counts(cnts, len(chain)), jid, {"zeros": cnts[0], "ones": cnts[1]}


def preflight(service_name: str | None, max_jobs: int, dry: bool = False, dry_chain: list[int] | None = None) -> dict | None:
    """Rev. 4, attempt 2 onward.  Walk today's scan candidates in the pre-stated order; skip any chain that contains a qubit
    measured outside the pattern today, or whose control qubit (sick-1) has T2 < CONTROL_T2_MIN_US; for the first remaining
    chain run the two readout-check circuits NOW.  MATCH if the measured readout satisfies the validity pattern; then
    `freeze --from-preflight` may submit.  NO MATCH excludes the violating qubits for the day and moves to the next chain,
    at most `max_jobs` check jobs per call (each about 3 s of QPU).  Nothing here touches the design or the selections."""
    if dry:
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
        backend_of = {"FakeMarrakesh": FakeMarrakesh()}; svc = None
        cands = [{"backend": "FakeMarrakesh", "chain": list(dry_chain), "sick_index": 2, "t2_us": [100.0] * N, "readout": [0.0] * N}]
        rem, need_run, need_pf = 1e9, 0.0, 0.0
    else:
        scanp = RESULTS / "prospective_scan_latest.json"
        sc = json.load(open(scanp))
        if sc["scanned_at"][:10] != today_utc():
            raise SystemExit("   the latest scan is not from today; run `scan` first")
        cands = sc["candidates"]; svc = connect(service_name); backend_of = {}
        need_run = B.estimate_seconds((CFG["n_train"] + CFG["n_test"]) * 15 + 2, CFG["shots"], CFG["max_circuits_per_job"], CFG["qpu_safety_factor"])
        need_pf = B.estimate_seconds(2, PREFLIGHT_SHOTS, 1000, CFG["qpu_safety_factor"])
        rem = remaining_open_plan_seconds(svc)
        if rem is None:
            rem = float(input(f"   type the remaining QPU seconds of your plan from the dashboard: ").strip())
        print(f"   allowance {rem:.0f} s; the run needs {need_run:.0f} s, each pre-flight about {need_pf:.0f} s")
    excl = load_excluded(); tried = 0
    for q in cands:
        bname, chain, sick = q["backend"], list(q["chain"]), int(q["sick_index"])
        if bname not in backend_of and not dry:
            backend_of[bname] = svc.backend(bname)
            for pq, (v, pc) in exclusions_from_void_runs(bname).items():
                if (bname not in excl) or (str(pq) not in excl[bname]):
                    excl.setdefault(bname, {})[str(pq)] = {"measured": v, "calibrated": pc, "source": "void run", "when": datetime.now(timezone.utc).isoformat()}
        hit = [pq for i, pq in enumerate(chain) if str(pq) in excl.get(bname, {}) and still_excluded(excl[bname][str(pq)], q["readout"][i])]
        if hit:
            print(f"   skip {bname} {chain}: qubit(s) {hit} measured outside the pattern (exclusion in force)"); continue
        t2c = q["t2_us"][sick - 1]
        if t2c is None or t2c < CONTROL_T2_MIN_US:
            print(f"   skip {bname} {chain}: control qubit {chain[sick-1]} T2 = {t2c if t2c is None else round(t2c)} us < {CONTROL_T2_MIN_US:.0f}"); continue
        if tried >= max_jobs:
            print(f"   {max_jobs} pre-flight job(s) already run in this call; stopping to protect the allowance"); break
        if rem - need_pf < need_run:
            raise SystemExit("   refused: a pre-flight would leave less allowance than the run needs")
        print(f"== pre-flight {tried+1}: {bname} {chain}  calibrated {[f'{100*v:.1f}' for v in q['readout']]}%  control T2 {round(t2c)} us")
        p_meas, jid, cnts = measure_readout(backend_of[bname], chain, PREFLIGHT_SHOTS); tried += 1
        bad = violating(p_meas, sick); matched = not bad
        rec = {"when": datetime.now(timezone.utc).isoformat(), "backend": bname, "chain": chain, "sick_index": sick, "control_t2_us": t2c,
               "readout_cal": q["readout"], "readout_meas": p_meas.tolist(), "shots": PREFLIGHT_SHOTS, "job_id": jid, "counts": cnts,
               "matched": matched, "violating": {chain[i]: v for i, v in bad.items()}, "rule": {"sick_min": SICK_MIN, "clean_max": CLEAN_MAX, "control_t2_min_us": CONTROL_T2_MIN_US}}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        RESULTS.mkdir(exist_ok=True); json.dump(rec, open(RESULTS / f"prospective_preflight_{stamp}.json", "w"), indent=1)
        json.dump(rec, open(RESULTS / "prospective_preflight_latest.json", "w"), indent=1)
        print(f"   measured {[f'{100*v:.1f}' for v in p_meas]}%  -> {'MATCH' if matched else 'NO MATCH'}  (job {jid})")
        if matched:
            print(f"   next: python prospective_wh.py freeze --from-preflight"); return rec
        if not dry:
            exclude(bname, {chain[i]: v for i, v in bad.items()}, f"preflight {jid}", calibrated={chain[i]: q["readout"][i] for i in bad})
        for i, v in bad.items():                               # rev. 4.2: also update the in-memory list, so the next candidate in the
            excl.setdefault(bname, {})[str(chain[i])] = {"measured": v, "calibrated": q["readout"][i], "when": rec["when"], "source": f"preflight {jid}"}   # same call skips these qubits
        rem -= need_pf
    print("   no chain passed pre-flight today; do not run. Scan again tomorrow.")
    return None


# ---------------------------------------------------------------- freeze + submit
def remaining_open_plan_seconds(svc) -> float | None:
    """Remaining allowance of the account's plan in this 28-day window, from service.usage(); None if the structure is unknown."""
    try:
        u = svc.usage()
    except Exception as e:
        print(f"   warning: service.usage() failed ({e})"); return None
    def find(d, keys):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in keys and isinstance(v, (int, float)): return float(v)
                r = find(v, keys)
                if r is not None: return r
        if isinstance(d, list):
            for v in d:
                r = find(v, keys)
                if r is not None: return r
        return None
    rem = find(u, {"usage_remaining_seconds", "remaining_seconds", "quantum_seconds_remaining"})
    if rem is None:
        used, quota = find(u, {"usage", "usage_seconds", "quantum_seconds"}), find(u, {"quota", "quota_seconds", "limit"})
        if used is not None and quota is not None: rem = quota - used
    print(f"   service.usage(): {json.dumps(u)[:300]}")
    return rem


def file_hashes() -> dict:
    return {f: hashlib.sha1(open(f, "rb").read()).hexdigest()[:12] for f in ("prospective_wh.py", "basque_experiment.py", "pqk.py", "calibration_scan.py", "dataset_loader.py", "data/sonar.csv") if Path(f).exists()}


def freeze(backend_name: str, chain: list[int], service_name: str | None, dry: bool, tag: str | None, preflight_rec: dict | None = None) -> None:
    obs = build_observables(N)
    if dry:
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
        backend, svc = FakeMarrakesh(), None
    else:
        svc = connect(service_name); backend = svc.backend(backend_name)
    tag = tag or f"{'dry_' if dry else ''}prosp_{backend.name.replace('ibm_', '')}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M')}"   # rev. 4: time in the tag, so a second attempt never resumes the first
    cfg = dict(CFG, service_name=service_name, backend=backend.name, tag=tag, chains={"good": list(chain), "bad": list(chain)})
    spath = B.state_path(cfg)
    if spath.exists() and "X_train" in json.load(open(spath)):
        # a frozen design already exists under this tag: resume (B.run resubmits only missing/failed chunks); never rewrite the prereg
        print(f"== resuming frozen design {spath}; pre-registration untouched")
        B.run(cfg, backend, service=svc, dry=dry, submit_only=not dry); return
    cal = dump_calibration(backend)
    prof = chain_profile(cal, tuple(chain))
    if prof is None:
        raise SystemExit("chain has missing calibration entries today")
    p_cal = np.array(prof["readout"]); sick = int(np.argmax(p_cal))
    sel = selections(p_cal, obs, N, CFG["keep_fraction"])
    order = np.argsort(p_cal); q4 = sorted(int(q) for q in order[:4]); best4 = [i for i, o in enumerate(obs) if set(o.qubits) <= set(q4)]
    stamps = {}
    try:                                                   # when the calibration entries were last updated (staleness evidence)
        props = backend.properties()
        stamps["properties_last_update"] = str(props.last_update_date)
        stamps["readout_error_dates"] = {str(q): str(props.readout_error(q)) + " @ " + str(next((x.date for x in props.qubits[q] if x.name == "readout_error"), None)) for q in chain}
    except Exception as e:
        stamps["note"] = f"backend.properties() unavailable ({str(e)[:80]})"
    prereg = {"written_at": datetime.now(timezone.utc).isoformat(), "backend": backend.name, "chain": list(chain), "dry_run": dry,
              "chain_orientation": "chain listed in the canonical order of linear_chains (min of the tuple and its reverse); the CX ladder runs CX(0,1)...CX(4,5) along this order, so the control of the gate into the sick qubit is chain index sick-1",
              "calibration_pulled_at": cal["pulled_at"], "calibration_timestamps": stamps, "readout_cal": p_cal.tolist(), "two_qubit_cal": prof["two_qubit"],
              "t1_us": [None if cal["t1_s"].get(str(q), cal["t1_s"].get(q)) is None else 1e6 * cal["t1_s"].get(str(q), cal["t1_s"].get(q)) for q in chain],
              "t2_us": [None if cal["t2_s"].get(str(q), cal["t2_s"].get(q)) is None else 1e6 * cal["t2_s"].get(str(q), cal["t2_s"].get(q)) for q in chain],
              "sick_index": sick, "control_index": sick - 1, "target_side_index": sick + 1, "selection": sel,
              "best4_qubits": q4, "best4_observables": best4,
              "validity": {"sick_measured_min": SICK_MIN, "others_measured_max": CLEAN_MAX, "evaluated_on": "mean of the readout-check circuits of all jobs"},
              "primary": {"metric": "Delta = Spearman(K_hw, K_noiseless on kept observables, training block) for WH_same_count minus the same for W; "
                                    "exact_k ties broken by observable index; bootstrap over training points (N_BOOT resamples) gives the 2.5/97.5 % bounds",
                          "confirmed_if": f"Delta > {DELTA_MIN} and bootstrap 2.5 % bound > 0",
                          "not_confirmed_if": "bootstrap 97.5 % bound < 0",
                          "otherwise": "NOT EXERCISED: no resolvable scrambling on this chain (report fitted d); neither confirms nor refutes"},
              "mechanism_tests": {"control_side": "X and Y slopes of qubit sick-1 below its Z slope by > 3 s.e. (through-origin regression, all points)",
                                  "target_side": "Z slope of qubit sick+1 below its X slope by > 3 s.e. (Z_{s+1} back-propagates onto the sick qubit, X_{s+1} does not)",
                                  "hit_vs_unhit": "mean slope of strong observables whose Heisenberg support contains the sick qubit but which are not measured on it, divided by the mean slope of strong observables not containing it; predicted < 1"},
              "secondary": "Spearman(W_H same count) >= Spearman(all observables on the 4 best-readout qubits by calibration)",
              "code_hashes": file_hashes(), "config": cfg}
    qual = qualifying(cal); ok = any(q["chain"] == list(chain) for q in qual)
    prereg["chain_qualifies_at_freeze"] = ok
    previous = sorted(f.name[len("prospective_"):-len("_analysis.json")] for f in RESULTS.glob("prospective_*_analysis.json") if not f.name.startswith("prospective_dry"))
    prereg["attempt"] = len(previous) + 1; prereg["previous_attempts"] = previous
    prereg["rule_rev"] = 4.1
    prereg["rule_additions_rev4"] = {"written": "2026-12-11, after attempt 1 was VOID BY CRITERION (two background qubits drifted from 0.6/1.3 % to 14/18 % within 100 min of calibration)",
                                     "preflight": f"the two readout-check circuits are run on the candidate chain before the design is frozen ({PREFLIGHT_SHOTS} shots); the run proceeds only if they satisfy the validity pattern",
                                     "control_t2": f"the control qubit (chain index sick-1) must have calibrated T2 >= {CONTROL_T2_MIN_US:.0f} us, so that dephasing cannot mimic the control-side signature",
                                     "exclusion": "a qubit measured outside the pattern (pre-flight or void run) is not retried until IBM's calibrated value for it changes (rev. 4.1, 2026-12-12; at most 7 days)",
                                     "reporting": "every attempt, void or not, is reported (void attempts in Supplementary Information)"}
    if not dry:
        pf = preflight_rec
        if pf is None or not pf.get("matched") or pf["backend"] != backend.name or list(pf["chain"]) != list(chain) or pf["when"][:10] != today_utc():
            print("   !! no matching pre-flight for this chain today; run `preflight` first (rev. 4 rule)"); return
        prereg["preflight"] = pf
    if not ok and not dry:
        print("   !! this chain does NOT satisfy the pre-stated rule with the calibration just pulled; refusing to submit")
        print(f"   readout today {[f'{100*v:.1f}' for v in p_cal]}%  2q {[f'{100*v:.2f}' for v in prof['two_qubit']]}%"); return
    if not dry:                                              # the frozen machinery only knows the usage recorded in ITS state file
        n_circ = (cfg["n_train"] + cfg["n_test"]) * 15 + 2
        need = B.estimate_seconds(n_circ, cfg["shots"], cfg["max_circuits_per_job"], cfg["qpu_safety_factor"])
        rem = remaining_open_plan_seconds(svc)
        if rem is None:
            ans = input(f"   could not read the remaining allowance automatically. Open the IBM Quantum dashboard and type the remaining QPU seconds of your plan (need about {need:.0f}): ").strip()
            try: rem = float(ans)
            except ValueError: raise SystemExit("   not a number; nothing submitted")
        prereg["plan_remaining_seconds_at_freeze"] = rem; prereg["estimated_seconds"] = need
        print(f"   plan allowance remaining: {rem:.0f} s; this run needs about {need:.0f} s (x{cfg['qpu_safety_factor']} safety)")
        if rem < need:
            raise SystemExit("   refused: not enough allowance left in this 28-day window")
    RESULTS.mkdir(exist_ok=True)
    ppath = RESULTS / f"prospective_{tag}_prereg.json"; json.dump(prereg, open(ppath, "w"), indent=1)
    B.save_state({"prereg": prereg, "dry_run": dry}, spath)   # pre-registration goes into the state file before the design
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
    Xtr, ytr = np.array(st["X_train"]), np.array(st["y_train"]); Xte = np.array(st["X_test"]).reshape(-1, n); ntr = len(Xtr)
    F_ex = exact_features(np.vstack([Xtr, Xte]), obs); F_hw = B.features_from_counts(st["counts"]["pqk_bad"], st["settings"], n, obs, len(F_ex))
    ro = st["readout_counts"]["pqk_bad"]; pm = [B.readout_from_counts(ro[k], n) for k in sorted(ro, key=int)]; p_meas = np.mean(pm, axis=0)
    sick, ctrl, tgt = pre["sick_index"], pre["control_index"], pre.get("target_side_index", pre["sick_index"] + 1)
    valid = p_meas[sick] >= pre["validity"]["sick_measured_min"] and all(p_meas[i] < pre["validity"]["others_measured_max"] for i in range(n) if i != sick)
    Fh, Fe = F_hw[:ntr], F_ex[:ntr]
    def sp(idx, rows=None):
        idx = np.asarray(idx); A, Bm = (Fh, Fe) if rows is None else (Fh[rows], Fe[rows]); iu = np.triu_indices(len(A), k=1)
        return float(spearmanr(gaussian_kernel(A[:, idx], A[:, idx], median_gamma(A[:, idx]))[iu],
                               gaussian_kernel(Bm[:, idx], Bm[:, idx], median_gamma(Bm[:, idx]))[iu]).correlation)
    sel = pre["selection"]; allidx = np.arange(len(obs)); k = sel["n_kept"]
    best4 = pre.get("best4_observables") or [i for i, o in enumerate(obs) if set(o.qubits) <= set(np.argsort(np.array(pre["readout_cal"]))[:4].tolist())]
    Wm, WHm = weights(p_meas, obs, n)
    S = {"full": sp(allidx), "W": sp(sel["W"]), "WH_same_count": sp(sel["WH_same_count"]), "WH_whole_ties": sp(sel["WH_whole_ties"]),
         "best4_qubits": sp(best4), "W_measured_posthoc": sp(exact_k(Wm, k)), "WH_measured_posthoc": sp(exact_k(WHm, k))}
    delta = S["WH_same_count"] - S["W"]
    rng = np.random.default_rng(0); boots = []
    for _ in range(N_BOOT):
        rows = np.unique(rng.choice(ntr, ntr, replace=True))          # unique rows: duplicated points would create zero distances
        if len(rows) < 10: continue
        boots.append(sp(sel["WH_same_count"], rows) - sp(sel["W"], rows))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (float("nan"),) * 2
    # slopes with s.e. (through-origin regression), all points
    s, se = np.zeros(len(obs)), np.zeros(len(obs))
    for m in range(len(obs)):
        fe, fh = F_ex[:, m], F_hw[:, m]; d = fe @ fe
        s[m] = (fh @ fe) / d if d > 0 else np.nan; r = fh - s[m] * fe
        se[m] = np.sqrt((r @ r) / max(len(r) - 1, 1) / d) if d > 0 else np.nan
    lab = lambda q: {P: (round(float(s[3 * q + i]), 3), round(float(se[3 * q + i]), 3)) for i, P in enumerate("XYZ")}
    sl = lambda q, P: (float(s[3 * q + "XYZ".index(P)]), float(se[3 * q + "XYZ".index(P)]))
    (cx, ex), (cy, ey), (cz, ez) = sl(ctrl, "X"), sl(ctrl, "Y"), sl(ctrl, "Z")
    control_ok = bool((cz - cx) > 3 * np.hypot(ex, ez) and (cz - cy) > 3 * np.hypot(ey, ez))
    target_ok = None
    if tgt < n:
        (tz, etz), (tx, etx) = sl(tgt, "Z"), sl(tgt, "X"); target_ok = bool((tx - tz) > 3 * np.hypot(etx, etz))
    m_ = B.chain_metrics(F_hw, F_ex, np.array(pre["readout_cal"]), p_meas, obs, 0.25); strong, pred = m_["strong"], m_["pred_meas"]
    hit = np.array([sick in heisenberg_support(o, n) for o in obs]); meas_on_sick = np.array([sick in o.qubits for o in obs])
    hit_not_meas, unhit = strong & hit & ~meas_on_sick, strong & ~hit
    ratio = float(np.nanmean(s[hit_not_meas]) / np.nanmean(s[unhit])) if hit_not_meas.any() and unhit.any() else None
    from scipy.optimize import minimize_scalar
    f = lambda d_: float(np.nansum((s[strong] - pred[strong] * np.where(hit[strong], 1 - d_, 1)) ** 2))
    dfit = float(minimize_scalar(f, bounds=(0, 1), method="bounded").x)
    r0 = float(np.corrcoef(pred[strong], s[strong])[0, 1]); r1 = float(np.corrcoef((pred * np.where(hit, 1 - dfit, 1))[strong], s[strong])[0, 1])
    if not valid:
        verdict = "VOID BY CRITERION (measured readout does not match the pre-registered pattern: stale calibration)"
        if not st.get("dry_run") and (pre.get("written_at") or "")[:10] == today_utc():
            exclude(st["backend"], {pre["chain"][i]: v for i, v in violating(p_meas, sick).items()}, f"void run {tag}",
                    calibrated={pre["chain"][i]: pre["readout_cal"][i] for i in violating(p_meas, sick)})
    elif delta > DELTA_MIN and lo > 0:
        verdict = f"CONFIRMED: Delta = {delta:+.4f} [{lo:+.4f}, {hi:+.4f}] > {DELTA_MIN}"
    elif hi < 0:
        verdict = f"NOT CONFIRMED: Delta = {delta:+.4f} [{lo:+.4f}, {hi:+.4f}] < 0"
    else:
        verdict = f"NOT EXERCISED: Delta = {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]; no resolvable scrambling on this chain (fitted d = {dfit:.2f})"
    res = {"tag": tag, "backend": st["backend"], "chain": pre["chain"], "valid_by_criterion": bool(valid),
           "readout_cal_pct": [round(100 * float(v), 2) for v in pre["readout_cal"]], "readout_meas_pct": [round(100 * float(v), 2) for v in p_meas],
           "readout_meas_per_job_sick_pct": [round(100 * float(p[sick]), 1) for p in pm],
           "spearman": S, "delta_WH_minus_W": delta, "delta_bootstrap_95": [lo, hi], "n_bootstrap": len(boots),
           "n_kept": {"W": len(sel["W"]), "WH_same_count": len(sel["WH_same_count"]), "WH_whole_ties": len(sel["WH_whole_ties"]), "best4": len(best4)},
           "overlap_W_WH": len(set(sel["W"]) & set(sel["WH_same_count"])), "n_train": int(ntr), "n_test": int(len(Xte)),
           "slopes_1q": {f"q{q}": lab(q) for q in range(n)},
           "mechanism": {"control_side_XY_below_Z_3se": control_ok, "target_side_Z_below_X_3se": target_ok,
                         "hit_vs_unhit_slope_ratio": ratio, "n_hit_not_measured_on_sick": int(hit_not_meas.sum()), "n_unhit": int(unhit.sum())},
           "secondary_WH_ge_best4": bool(S["WH_same_count"] >= S["best4_qubits"]),
           "scrambled_fit": {"d": dfit, "r_readout": r0, "r_readout_scrambled": r1, "n_strong": int(strong.sum())}, "verdict": verdict}
    out = RESULTS / f"prospective_{tag}_analysis.json"; json.dump(res, open(out, "w"), indent=1)
    print(f"\n== prospective test {tag} on {st['backend']} chain {pre['chain']}  ({ntr} train / {len(Xte)} test points)")
    print(f"   readout calibrated {res['readout_cal_pct']}  measured {res['readout_meas_pct']}  (sick idx {sick} per job {res['readout_meas_per_job_sick_pct']})")
    print(f"   valid by criterion: {valid}")
    print("   Spearman vs noiseless (same obs): " + "  ".join(f"{kk} {v:.4f}" for kk, v in S.items()))
    print(f"   PRIMARY  Delta(W_H - W) = {delta:+.4f}  bootstrap 95 % [{lo:+.4f}, {hi:+.4f}]  (kept {k}, overlap {res['overlap_W_WH']})")
    print(f"   MECHANISM control q{ctrl}: X {cx:.2f}±{ex:.2f} Y {cy:.2f}±{ey:.2f} Z {cz:.2f}±{ez:.2f} -> {control_ok};  target side q{tgt}: " +
          (f"Z {tz:.2f}±{etz:.2f} X {tx:.2f}±{etx:.2f} -> {target_ok}" if target_ok is not None else "n/a") + f";  hit/unhit slope ratio {ratio if ratio is None else round(ratio, 3)}")
    print(f"   SECONDARY W_H >= best-4 qubits: {res['secondary_WH_ge_best4']}   scrambled fit r {r0:.2f} -> {r1:.2f}, d = {dfit:.2f}")
    print(f"   VERDICT: {verdict}\n   saved {out}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["scan", "preflight", "dry-run", "freeze", "fetch", "analyze"])
    ap.add_argument("--backends", nargs="*", default=DEFAULT_BACKENDS)
    ap.add_argument("--service-name", default=None, help="QiskitRuntimeService(name=...); default: the saved default account")
    ap.add_argument("--from-json", nargs="*", default=None, help="scan saved calibration dumps instead of pulling")
    ap.add_argument("--from-scan", action="store_true", help="freeze: take backend and chain from results/prospective_scan_latest.json (rev. 4: still needs a matching pre-flight)")
    ap.add_argument("--from-preflight", action="store_true", help="freeze: take backend and chain from results/prospective_preflight_latest.json (must be MATCH, today)")
    ap.add_argument("--max-preflights", type=int, default=MAX_PREFLIGHTS_PER_CALL)
    ap.add_argument("--backend", default=None); ap.add_argument("--chain", default=None, help="comma-separated physical qubits")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.mode == "scan":
        scan(a.backends, a.service_name, a.from_json)
    elif a.mode == "preflight":
        preflight(a.service_name, a.max_preflights)
    elif a.mode == "dry-run":
        ch = [int(x) for x in (a.chain or "89,90,91,92,93,94").split(",")]
        rec = preflight(None, 1, dry=True, dry_chain=ch)          # exercises the pre-flight path on the fake backend
        freeze("FakeMarrakesh", ch, None, dry=True, tag=a.tag, preflight_rec=rec)
    elif a.mode == "freeze":
        pf = json.load(open(RESULTS / "prospective_preflight_latest.json")) if (RESULTS / "prospective_preflight_latest.json").exists() else None
        if a.from_preflight:
            if pf is None or not pf.get("matched"):
                raise SystemExit("the latest pre-flight did not MATCH; do not run")
            backend, chain = pf["backend"], pf["chain"]
        elif a.from_scan:
            ch = json.load(open(RESULTS / "prospective_scan_latest.json"))["chosen"]
            if ch is None:
                raise SystemExit("the latest scan found no qualifying chain; do not run")
            backend, chain = ch["backend"], ch["chain"]
        else:
            if not (a.backend and a.chain):
                raise SystemExit("give --from-scan or --backend and --chain")
            backend, chain = a.backend, [int(x) for x in a.chain.split(",")]
        freeze(backend, chain, a.service_name, dry=False, tag=a.tag, preflight_rec=pf)
    elif a.mode == "fetch":
        if not a.tag:
            raise SystemExit("give --tag (printed by freeze)")
        B.fetch(dict(CFG, tag=a.tag, service_name=a.service_name, backend=json.load(open(RESULTS / f"basque_{a.tag}.json"))["backend"]))
    else:
        if not a.tag:
            raise SystemExit("give --tag")
        analyze(a.tag)
