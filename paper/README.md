# Manuscript: Scientific Reports (Springer Nature) — v4 (2026-12-10); QIP version kept as main_qip.tex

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
