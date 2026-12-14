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

        python prospective_wh.py freeze --from-preflight   # rev. 4; --from-scan still needs a matching pre-flight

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

## Rev. 4 — attempt 2 protocol (written 2026-12-11 09:30 local, after attempt 1, before any further run)

Attempt 1 (`prosp_marrakesh_20261211`, job dce0ka8m0k8s738lr540, 264 QPU s) was VOID BY CRITERION: IBM's calibration of
06:55 listed the chain ends 126 and 145 at 0.6 % and 1.3 %; the check circuits at 08:35 measured 13.8 % and 18.1 %
(0->1 dominated, independent of the sick qubit's errors). It is reported in the Supplementary Information with its
numbers (Delta = +0.061 [+0.038, +0.082], all mechanism tests positive) labelled as a non-qualifying chain, not as the
test. Two additions to the protocol, fixed before attempt 2:

1. **Pre-flight.** After `scan`, `preflight` walks the candidates in the pre-stated order and runs the two readout-check
   circuits (1 000 shots, about 3 s of QPU) on the first admissible chain. The run proceeds only on MATCH (sick qubit
   >= 30 %, every other < 5 %, measured). On NO MATCH the violating qubits are excluded for the day and the next
   candidate is tried, at most 2 pre-flights per call.
2. **Control-qubit T2 >= 60 us** (chain index sick-1), so that dephasing of its X/Y cannot mimic the control-side
   scrambling signature (attempt 1's control qubit had T2 = 22 us; the test passed by > 10 s.e., but the condition
   removes the objection).
   Also: qubits measured outside the pattern in a void run that day are excluded (126, 145 on 2026-12-11); tags now
   carry the time, so a second attempt never resumes the first; the pre-registration records the attempt number, the
   previous attempts and the pre-flight record.

Daily sequence from now on:

    python prospective_wh.py scan
    python prospective_wh.py preflight              # prints MATCH / NO MATCH for the chain(s) it tried
    python prospective_wh.py freeze --from-preflight   # only after MATCH; asks YES; ~4.4 QPU min
    python prospective_wh.py fetch   --tag <tag printed by freeze>
    python prospective_wh.py analyze --tag <tag>

Budget on 2026-12-11 after attempt 1: 336 s left; the run needs 320 s (with x1.2 safety); each pre-flight ~3 s, so at
most two pre-flights fit before the run would be refused by the allowance gate. If no chain passes today, the next
window opens when the 28-day period rolls over (usage_period start 2026-11-13 -> check the dashboard).

### Rev. 4.1 (2026-12-12 10:30 local, after the second day of pre-flights, before any further run)

Day 2: IBM's table listed qubit 139 at 37.9 %; the check circuits measured 0.7 % and 0.4 % — a repaired qubit still listed
as broken (pre-flights dcen7tlorb1c738u5i00, dcen7vlorb1c738u5i2g, ~8 s). Two operational changes, neither of which touches
the validity criterion, the primary outcome or the mechanism tests:

1. `qpu_safety_factor` 1.2 -> 1.1. Attempt 1, the identical job, cost 264 s against an estimate of 267 s, so the factor
   now has an empirical basis; at 1.2 the allowance gate (322 s left vs 320 s needed) would have refused every further
   pre-flight. This decides only whether the script is allowed to submit.
2. An exclusion (qubit measured outside the pattern) now stays in force until IBM's calibrated value for that qubit
   changes, i.e. until the table is refreshed, at most 7 days — instead of lapsing at midnight. This decides only which
   chains are pre-flighted, and the pre-flight measures readout error alone (an input to the selectors); it never sees a
   kernel, a Delta or a slope, so no outcome-based selection is possible. Every pre-flight is logged (chain, job id,
   measured readout) and will be reported with the run.

What would compromise validity, for the record: moving the 30 % / 5 % thresholds, the Delta > 0.01 rule or the 3-s.e.
mechanism tests; choosing a chain by hand; running more than once and reporting once; looking at kernel data before
freezing. None of these is done. Scope note: a chain that passes pre-flight has a *stable* sick qubit by construction,
as the retrospective chains had; a chain whose readout moves within the hour is not a test of the selector at all.

### Rev. 4.2 (2026-12-13) — bug fix only
Day 3 (qubit 113 listed 30.2 %, measured 8.6 %; qubit 111 listed 1.9 %, measured 13.3 %; jobs dcfbfm7amn1s73asme2g,
dcfbfofamn1s73asme50): the second pre-flight of the call re-tested a chain containing qubits the first pre-flight had just
excluded, because the in-memory exclusion list was not updated within the call. Fixed; no rule change.

## Paper text (pre-registered, 2026-12-10, before any run)

The wording that will describe the outcome is fixed now, in `paper/add_prospective.py`, one paragraph per
verdict class (`CONFIRMED`, `NOT CONFIRMED`, `NOT EXERCISED`; `VOID` goes to Supplementary Information only).
After the run, only numbers are filled in; the sentence used is chosen by the verdict string that `analyze`
wrote, not by us. Steps once `analyze` has printed its verdict:

    python3 paper/add_prospective.py --tag prosp_<device>_<date>

This writes `paper/prospective_paragraph.tex` (the paragraph), appends the row "Prosp. <device> 6q" to
`paper/tables/tab_heiswh.tex` under a rule (non-void verdicts only) and rewrites that table's caption, and writes
`paper/data/prospective.json`, which `check_claims.py` asserts against (three extra checks activate automatically).
Then, by hand (these are the only edits made after the data):

1. `paper/main.tex`: add `\input{prospective_paragraph}` as the last paragraph of the Results subsection
   "Where the non-readout attenuation sits: one scrambled qubit", after `\input{tables/tab_heiswh}`.
2. `paper/main.tex`, Methods, "Hardware protocol": append the sentence
   *"The prospective test (last row of Table 3) used the same pipeline on David Ramos's IBM open-plan account:
   the chain was chosen by the rule in Supplementary Note (chain selection) from the calibration of that morning, the
   design, selections, validity criterion, primary outcome and mechanism tests were written to the state file
   before the job was submitted (`results/prospective_<tag>_prereg.json`, with the calibration timestamps and the
   code hashes), and the 56/8 Sonar points were a fresh seeded split, not a subset of the 100/50 of the
   retrospective run."*
3. `paper/supplement.tex`: add a Supplementary Note "Chain selection for the prospective test" with the rule
   (one interior qubit with calibrated readout ≥ 30 %, preferably chain index 2–3; all others < 5 %; all couplers
   < 5 %; ties by the cleanest background), the dates scanned and the number of qualifying chains per day
   (from `results/prospective_scan_*.json`), and — if the 10 % background relaxation was used — the date it was
   decided and that it was decided before the run. If the verdict was VOID, the run is reported here instead of
   in the main text (one paragraph with the calibration-vs-measured readout).
4. Re-run `python3 paper/check_claims.py` (expect 84 checks, 0 failed), recompile, and update the abstract only
   if the verdict is CONFIRMED or NOT CONFIRMED (one clause: "…which a pre-registered prospective run on a further
   chain confirmed / did not confirm"); for NOT EXERCISED the abstract is unchanged.

## Outcome (2026-12-14)

Attempt 2, `prosp_fez_20261214T1431` (ibm_fez 16-23-24-25-26-27, job dcfvs5dorb1c738vu460, 253 QPU s): VALID. Mechanism
tests all true (control X/Y 0.33/0.35 vs Z 0.91; target Z 0.33 vs X 0.87; hit/unhit 0.36; d = 0.66, r 0.52 -> 0.95);
secondary true (0.996 vs best-4 0.916); primary Delta = +0.0049 [+0.0021, +0.0085] < 0.01 -> **NOT EXERCISED** by the
pre-registered rule. Post-hoc diagnosis: W kept 16 scrambled observables (mean slope 0.29) that W_H replaced (0.82), but
rho(W) = 0.991 on this clean chain and would be 0.997 with those 16 features exact, so the attainable Delta was 0.006.
The effect-size prediction in the pre-registration (Delta >= 0.025 for d >= 0.35) was wrong for this regime.

Paper: `paper/add_prospective.py --tag prosp_fez_20261214T1431` produced Table 3's last row and `paper/prospective_paragraph.tex`
using a template written AFTER the data ("NOT EXERCISED (mechanism present)"), because the pre-written NOT EXERCISED text
assumed no scrambling. The paragraph and the Supplementary Note say so. Verdict class, thresholds and tests unchanged.
Abstract unchanged (rule: only CONFIRMED / NOT CONFIRMED change it). Budget: ~62 s left in this window; no further run.

Note on code version: the pre-registration of attempt 2 records prospective_wh.py hash 9ae4cf22a519 = the file at commit
fb35d7a (rev. 4.1). The rev. 4.2 fix (in-memory exclusion within one `preflight` call) was delivered on 13 Dec but the file
used on 14 Dec was 4.1; the fix affects only which chains a single call pre-flights, never a run. Rev. 4.2 is committed with v4.3.
