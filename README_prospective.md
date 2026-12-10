# Prospective test of W_H on an IBM open-plan device — runbook (rev. 2, after expert audit 2026-12-10)

**Goal.** Test, on a chain nobody has analysed, the prediction of manuscript Sect. 5.6: using only the public
calibration of the day, the Heisenberg-aware selector W_H reproduces the noiseless sub-kernel better than the
readout weight W. Everything that makes it a test (chain, selections, validity criteria, outcome rules, mechanism
tests, baseline) is written to disk *before* any circuit is submitted.

**Cost.** One job: 64 Sonar points (56 train / 8 test) × 15 settings + 2 readout-check circuits = 962 circuits at
1,000 shots. Estimated 5.3 QPU minutes with the ×1.2 safety factor (about 4.4 minutes real). The open plan gives
10 minutes per **28-day rolling window**; the script reads the remaining allowance from the service (or asks you to
type it from the dashboard) and refuses to submit if the run does not fit. A VOID run therefore still leaves room for
one more attempt in the same window.

**Before the day.** From the repository root, pinned environment (`requirements_basque.txt`), IBM account saved as
the default (`QiskitRuntimeService.save_account(...)`, as for the October runs):

    python prospective_wh.py dry-run          # 1–2 min on the local simulator; must end with "VERDICT: VOID BY CRITERION"
                                              #   (the fake device has no sick qubit — that is the expected dry-run outcome)

**On the day (one sitting; pull the calibration and submit within the same hour).**

1. Scan the three Heron r2 open-plan devices (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`) and let the rule choose:

        python prospective_wh.py scan

   Rule (fixed, logged): exactly one qubit with calibrated readout ≥ 30 %, not at either end of the chain (index 2 or 3
   preferred), every other qubit < 5 %, every coupler < 5 %; cleanest background wins. It prints
   `CHOSEN by rule: <device> [qubits]`. If it prints "no chain qualifies today", stop and try another day. Never relax
   the rule or pick a chain by hand.

2. Freeze and submit (re-pulls the calibration, writes `results/prospective_<tag>_prereg.json`, checks the plan
   allowance, then asks YES):

        python prospective_wh.py freeze --from-scan

   Note the tag it prints (`prosp_<device>_<date>`). If the chain no longer satisfies the rule at this second pull, it
   refuses; go back to step 1.
   *If anything goes wrong after YES* (network error, job failed): run the same `freeze --from-scan` again with
   `--tag <the tag>`; it resumes the frozen design, resubmits only what is missing and never rewrites the
   pre-registration.

3. When the job is done (IBM dashboard; usually within the hour):

        python prospective_wh.py fetch --tag prosp_<device>_<date>
        python prospective_wh.py analyze --tag prosp_<device>_<date>

4. Send back (or commit) these files:

        results/basque_prosp_<device>_<date>.json              # raw counts, calibration snapshot, job id
        results/prospective_prosp_<device>_<date>_prereg.json   # the pre-registration
        results/prospective_prosp_<device>_<date>_analysis.json
        results/prospective_scan_<timestamp>.json               # full candidate log of the scan
        results/calibration_ibm_*.json                          # the dumps of that morning

**How to read the verdict** (printed by `analyze`; every outcome is usable in the paper):

- `CONFIRMED` — readout checks matched the pre-registered pattern, and Δ = Spearman(W_H) − Spearman(W) > 0.01 with the
  bootstrap lower bound above zero. (Under the model with the smallest scrambling seen so far, d = 0.35, the predicted
  Δ is ≥ 0.025 against a resolution of about 0.002.)
- `NOT CONFIRMED` — pattern matched, bootstrap upper bound below zero: the model is wrong on this chain.
- `NOT EXERCISED` — pattern matched but Δ is within noise: the sick qubit's readout fault did not come with scrambling
  (e.g. a resonator problem on a healthy qubit); the fitted d is reported. Neither confirms nor refutes.
- `VOID BY CRITERION` — the measured readout did not match the calibration (stale calibration): says nothing about the
  model; reported as a calibration-stability observation.

`analyze` also reports the pre-registered mechanism tests (control qubit X, Y below Z by > 3 s.e.; the qubit after
the sick one with Z below X; hit/unhit slope ratio), the secondary comparison with "all observables on the 4
best-readout qubits", and the one-parameter scrambled-qubit fit.

**Files for this test**: `prospective_wh.py` (scan / dry-run / freeze / fetch / analyze), `data/sonar.csv` (offline
copy of the UCI Sonar set; `dataset_loader.py` uses it when present — verified to reproduce the November points to
1e-15), this runbook. `basque_experiment.py` is untouched. Note that with 56/8 points the sample is not a subset of
the November 100/50 points (the paper will say so); preprocessing (PCA, scaling) is identical.
