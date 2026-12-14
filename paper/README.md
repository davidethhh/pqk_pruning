# Manuscript: Scientific Reports (Springer Nature) — v4.3 (2026-12-14); QIP version kept as main_qip.tex

Files
- main.tex — Scientific Reports article (Introduction, Results, Discussion, Methods; 5 figures + 3 tables; abstract 200 words; Nature reference style sn-nature.bst).
- supplement.tex — Supplementary Information (Figs S1–S3 = figures/Fig2, Fig3, Fig7; Tables S1–S8).
- main_qip.tex — the previous Quantum Information Processing version (sn-mathphys-num), kept for reference.
- refs.bib — bibliography (54 entries, every one cited; DOIs checked online on 2026-11-25, second pass same day).
- sn-jnl.cls, sn-nature.bst, sn-mathphys-num.bst — Springer Nature class and reference styles (the same files Overleaf's
  "Springer Nature LaTeX Template" ships).
- figures/Fig2.pdf … Fig8.pdf — vector figures. Sci Rep numbering: main Fig. 1 = TikZ pipeline, Fig. 2 = Fig4.pdf, Fig. 3 = Fig5.pdf, Fig. 4 = Fig6.pdf, Fig. 5 = Fig8.pdf; Supplementary Fig. S1 = Fig2.pdf, S2 = Fig3.pdf, S3 = Fig7.pdf (rename copies at revision, when separate figure files are required).
- tables/*.tex — 12 tables generated from the result files (main: tab_basque, tab_baselines, tab_heiswh; the rest in the supplement).
- data/numbers.json, october_hardware.json, extended_weight.json, revision.json, heisenberg.json, readout_inversion.json —
  every quoted number, extracted from results/*.json.

Regenerate everything from the raw results (run from the repository root; environment: requirements_basque.txt —
qiskit 2.2.3, qiskit-aer 0.18.2, qiskit-ibm-runtime 0.43.1, scikit-learn 1.9.1; Python 3.12 or 3.13):
    python basque_experiment.py analyze        # results/basque_basque_analysis.json (frozen split, keep sweep, 50 repeated splits)
    python random_pruning_control.py 500       # results/basque_basque_random_control.json (500 draws per family; the script default is 300)
    python paper/extract_october.py            # re-analyses the October runs with the deterministic rule (reproduces October to 1e-6)
    python paper/revision_extras.py            # baselines (best-k qubits, W from measured readout, KTA only), Spearman vs the FULL noiseless
                                               #   kernel, flips vs the full classifier, paired repeated-split differences, shots per observable
    python paper/readout_inversion.py          # tensored confusion-matrix inversion baselines (PQK and fidelity kernel)
    python paper/heisenberg_model.py           # scrambled-qubit model through the Heisenberg support; W_H selector; tables tab_heis, tab_wh
    python paper/extended_weight.py            # post-hoc W' = W*G test -> data/extended_weight.json, tables/tab_wext.tex
    python paper/make_figures.py               # figures + data/numbers.json
    python paper/make_tables.py                # tables/*.tex (except tab_wext, tab_heis, tab_wh, tab_baselines, tab_heiswh, written by their scripts)
    python paper/make_sr_tables.py             # tables/tab_heiswh.tex (main Table 3)
    python paper/check_claims.py               # 79 assertions: every number in the text against the data (must print "0 failed")
    cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
    pdflatex supplement && bibtex supplement && pdflatex supplement && pdflatex supplement

Overleaf: upload the zip, set main.tex as the main document, compiler pdfLaTeX; compile supplement.tex the same way (Menu → Main document) for the Supplementary PDF.

Scientific Reports checklist (guidelines read 2026-12-10): title ≤ 20 words (11); abstract ≤ 200 words (200), no citations; main text ≤ 4,500 words ideal (Intro+Results+Discussion = 4.2k); ≤ 8 display items (5 figures + 3 tables); Methods after Discussion, no limit; Nature numbered references (54 ≤ 60); Data availability before References; Author contributions, Funding, Competing interests present; LLM use documented in Methods; line numbers on; Supplementary Information as one PDF ≤ 50 MB; first submission may be a single combined PDF ≤ 3 MB (main.pdf is ~1 MB), revision needs the LaTeX source and separate figure files; cover letter required at submission.

Revision history
- v1 (2026-11-25): first complete draft.  v2: references re-verified (Peters et al. co-author corrected), W' = W*G added.
- v4 (2026-12-10): journal changed to Scientific Reports (Q1 Scimago, ~50 % acceptance); manuscript restructured to Sci Rep format with a Supplementary Information file; no numbers or claims changed; merged Table 3 (mechanism + W_H, same-count values).
- v4.1 (2026-12-10): fixes from the internal Sci Rep editor/referee pass — abstract to 197 words with three statements corrected to match the body (three hardware processors; pruned-vs-full 0.68–0.72 on the worst chain; r = 0.95 qualified to the noisiest 6-qubit chains; W_H flagged post hoc); restored four QIP caveats (16-point fidelity kernel 0.995/0.983, rank-product repair also a hypothesis, 50 % keep fraction would be circular, KTA·W^β variant); Supplementary Tables S7–S9 now cited; KTA–corr² Spearman and γ added to revision.json and check_claims (81 assertions); Table 2 settings column caption corrected (min of greedy cover and CAN(2,k,3)); supplement captions self-contained, Notes unnumbered, empty References removed; seven reference entries fixed; figure legend/label collisions fixed (Fig. 2 'readout rescaled', Figs. 3–4 tick labels, Fig. 5 fit equations); Fig. 1 sans-serif. cover_letter_scirep.md and email_unai_v4.md added. Second independent review: Agliardi et al. corrected to npj Quantum Inf. 12, 12 (2026); preprints removed per the authors' rule (Schuld 2021 and McKay 2023 dropped — published papers at the same sites make the point; Garreau 2017 replaced by Gretton et al. JMLR 2012 for the median heuristic; the Qiskit software paper is the only preprint kept); Klimov 2018 / Carroll 2022 added for the TLS/short-T1 remark and Colbourn 2004 for covering arrays (55 refs); the 16-point fidelity sentence now points to Methods, not Table S3; Data/Code availability as Methods subsections; 'qualitative signature' in the abstract (198 words).
- v4.2 (2026-12-10): journal-fit pass against Scientific Reports' stated criteria (abstract and introduction 'intelligible to any scientist'). Plain-language opening paragraph of the Introduction; one defining clause at first use for Pauli observable, readout error/calibration, KTA, measurement setting, Spearman-of-kernels, readout dose, coupler, Heisenberg support, covering array; abstract rewritten non-technically (199 words, same numbers); Discussion opens with a three-sentence plain statement; practitioner recommendation added after the cost paragraph; 'calibration of the day' claims qualified to same-day readout errors (check circuits, or published calibration when current) in Intro, Discussion and abstract; W_H post-hoc flag added in the Discussion summary; Methods: PCA fitted on the whole dataset before the split (stated), seeds (42) for split, subsets, October points and random draws, pointer to Table S3 for October dates/qubits, Nadeau–Bengio rationale in words, 'no AI-generated images' in the LLM statement. Main text ≈4,930 words (recommendation 4,500; the excess is the requested definitions). Cover letter shortened to ~300 words with the required 'no prior EBM discussion' statement.
- v4.3 (2026-12-14): pre-registered prospective test folded in. Attempt 1 (ibm_marrakesh, 11 Dec) void by criterion; attempt 2 (ibm_fez 16-23-24-25-26-27, 14 Dec, job dcfvs5dorb1c738vu460) valid: all mechanism tests held (control X/Y 0.33/0.35 vs Z 0.91; d = 0.66; r 0.52→0.95), Δ = +0.005 [+0.002, +0.009] below the pre-registered 0.01 → NOT EXERCISED by rule; ceiling analysis shows the largest attainable Δ on that chain was 0.006. Table 3 gains the row 'Prosp. Fez 6q'; new last paragraph of Results (wording post hoc, verdict class not, disclosed); Methods 'Prospective test' paragraph; Discussion limitation updated; Supplementary Note on the prospective test with Table S10 (attempt-1 readout by direction) and the full pre-flight log; abstract unchanged per the pre-registration. add_prospective.py gained the 'NOT EXERCISED (mechanism present)' template and the ceiling computation; check_claims 86 assertions (counter now counts executed claims). Supplementary Tables S1–S3 changed from landscape (sidewaystable) to portrait at 6 pt; SI 10 pp. Literature check of the calibration-vs-measurement claim: IBM's own documentation (calibration ~daily, qubits drift faster, TLS can degrade a qubit after calibration, 'for a few qubits the reported value is far from the measured curve') cited in the Discussion and SI; Burnett 2019 (npj QI 5, 54) and Proctor 2020 (Nat. Commun. 11) added to the SI note, which now lists the four observations placing the discrepancy on the device side (same protocol as IBM's; agreement when fresh; both directions, reproducible, independent of the sick qubit). 56 refs; SI has its own 5-entry reference list. Final check: Basque sick qubit corrected to 36.6 % measured vs 40.8 % listed in the SI note; Methods device sentence now lists four processors incl. fez's prospective run; abstract 'four IBM Heron processors' (factual count, the only abstract change, 199 words); Discussion 'a pre-registered run on a fourth processor'; 'seven retrospective chains' wording unified; Data availability lists the prospective files; SI records the code hash/commit of the run.
- v3 (2026-11-26): after an internal three-referee audit (hardware, kernel theory, statistics/reproducibility):
  title and abstract no longer claim "restores the PQK" or "a quarter of the measurement cost"; abstract 248 words;
  Spearman against the full noiseless kernel and flips against the full classifier added (Table 5); baselines added
  (all observables on the k best qubits, W from measured readout, KTA only, tensored readout inversion, readout-corrected
  fidelity kernel); paired Nadeau–Bengio differences and the minimal detectable difference stated; Sect. 5.6 rewritten:
  the X/Y-not-Z attenuation sits on the control of the CX into the worst-readout qubit on all four noisy chains, a
  one-parameter scrambled-qubit model through the Heisenberg support explains the residuals (Kingston r 0.59 -> 0.93),
  and the calibration-only selector W_H raises Kingston 0.853 -> 0.967 (post hoc; Table 9); simulation section now
  states the gate noise, the routing term in the simulated W, the raw product in Fig. 2 and the 38-observable cut;
  protocol details added (Heron r2, CZ native, optimization_level 1, no DD/twirling, SamplerV2 batch, snapshot per
  stage, 226-shot check circuits in the fidelity stages, shots per observable); all figures and tables cited in order;
  "KTA (x) W" denotes the rank product everywhere; Ethics statement added; all 54 references cited.

Before submission
- Author list and affiliations of the Mondragon team (placeholders in main.tex), ORCIDs, funding, acknowledgements.
- Make the repository public or deposit it on Zenodo and put the DOI in Data availability.
- Agliardi et al. (npj Quantum Inf. 11, 2025): add the article number from the final version.
- Repo root requirements.txt lists other versions than requirements_basque.txt; the paper states the latter.
