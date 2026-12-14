# Cover letter — Scientific Reports

Dear Editors,

We submit the Article "Calibration-aware observable pruning for projected quantum kernels on noisy superconducting processors" for consideration in *Scientific Reports*.

Projected quantum kernels require a quantum processor to measure, for every data point, the expectation values of up to 153 local observables on six qubits, each degraded by the readout and gate errors of the specific qubits it involves. We ask a practical question: are the device's publicly posted calibration data enough to decide which observables are worth measuring? We answer it with noisy simulation and two hardware campaigns on three IBM Heron processors, including a 150-point classification run with a frozen design, per-job readout-check circuits, a fidelity-kernel baseline at equal measurement budget, a readout-mitigation baseline, 1,500 random-pruning controls and repeated-split statistics.

We find that the readout errors of the day identify the degraded observables; that keeping the best quarter yields a smaller kernel the hardware reproduces to rank correlation 0.997 in 9 rather than 15 circuits per point; that this kernel differs from the full one and the classification accuracy does not change within the data's resolution; and that the residual degradation traces to one faulty qubit acting through the entangling gates. The limits of each claim are stated in the text. All raw measurement counts, calibration snapshots, job identifiers and analysis scripts are released, and every reported number is regenerated from them. The use of a large language model in developing code and a first draft is documented in Methods.

The manuscript is not published or under consideration elsewhere; all authors approved it and declare no competing interests. We have had no prior discussions about this manuscript with a *Scientific Reports* Editorial Board Member. Suggested subject areas: Quantum information; Computer science. Suggested reviewers: [names, affiliations, e-mails].

Yours sincerely,

David Ramos (corresponding author), on behalf of all authors
School of Engineering and Sciences, Tecnológico de Monterrey, Monterrey, Mexico
A01281396@tec.mx

---
*Fill before submission:* suggested reviewers (3–5; exclude Tec and Mondragon staff and recent co-authors); funding statement if the form asks for it here; repository DOI if archived on Zenodo.
