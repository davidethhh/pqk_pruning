# Prospective test of W_H on an IBM open-plan device — runbook

**Goal.** Test, on a chain nobody has analysed, the prediction of manuscript Sect. 5.6: using only the public
calibration of the day, the Heisenberg-aware selector W_H reproduces the noiseless sub-kernel at least as well as
the readout weight W. Everything that makes it a test (chain, selections, validity criteria, success metric) is
written to disk *before* any circuit is submitted.

**Cost.** One stage: 72 Sonar points × 15 settings = 1,080 circuits (+ 4 readout-check circuits) at 1,000 shots,
two jobs. Estimated 7.6 QPU minutes with the ×1.5 safety factor (about 5 minutes real). Needs ≥ 8 minutes of open-plan
budget left this month; the script refuses to submit otherwise.

**Before the day.** From the repository root, with the pinned environment (`requirements_basque.txt`) and your
IBM account saved (`QiskitRuntimeService.save_account(...)`, same as the October runs):

    python prospective_wh.py dry-run          # ~3 min on the local simulator; must end with "VERDICT: VOID BY CRITERION"
                                              #   (the fake device has no sick qubit — that is the expected dry-run outcome)

**On the day (one sitting, ~20 minutes; do not pull the calibration on one day and submit on another).**

1. Scan the open-plan devices and let the rule pick the chain:

        python prospective_wh.py scan

   It prints every qualifying chain and `CHOSEN by rule: <device> [qubits]`. If it prints "no chain qualifies today",
   stop; try another day. Never edit the rule or pick a chain by hand.

2. Freeze and submit (pulls the calibration again, writes `results/prospective_<tag>_prereg.json`, then asks YES):

        python prospective_wh.py freeze --from-scan

   Note the tag it prints (`prosp_<device>_<date>`). If the chain no longer satisfies the rule at this second pull,
   it refuses; go back to step 1.

3. When the two jobs are done (IBM dashboard, usually within the hour on the open plan):

        python prospective_wh.py fetch --tag prosp_<device>_<date>
        python prospective_wh.py analyze --tag prosp_<device>_<date>

4. Send back (or commit) these files:

        results/basque_prosp_<device>_<date>.json            # raw counts, calibration snapshot, job ids
        results/prospective_prosp_<device>_<date>_prereg.json
        results/prospective_prosp_<device>_<date>_analysis.json
        results/prospective_scan_<timestamp>.json             # the full candidate log of the scan
        results/calibration_ibm_*.json                        # the dumps of that morning

**How to read the verdict** (printed by `analyze`, all three outcomes are usable in the paper):

- `CONFIRMED` — the readout checks matched the pre-registered pattern and W_H ≥ W on the pre-stated metric.
- `NOT CONFIRMED` — pattern matched, W_H < W: the model is wrong on this chain; reported as such.
- `VOID BY CRITERION` — the measured readout did not match the calibration (stale calibration): the run says nothing
  about the model and is reported as a calibration-stability observation.

The analysis also prints the control-qubit X/Y/Z slopes (the model predicts X and Y well below Z) and the
one-parameter scrambled-qubit fit, both post hoc diagnostics.

**Files added for this test**: `prospective_wh.py` (scan / dry-run / freeze / fetch / analyze), `data/sonar.csv`
(offline copy of the UCI Sonar set; `dataset_loader.py` now uses it when present — verified to reproduce the
November points to 1e-15, so nothing else changes), this runbook. `basque_experiment.py` is untouched.
