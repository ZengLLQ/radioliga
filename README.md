# Radioliga

[![CI](https://github.com/ZengLLQ/radioliga/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/radioliga/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/ZengLLQ/radioliga)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Domain](https://img.shields.io/badge/domain-Radiopharmaceuticals%20%26%20Theranostics-purple.svg)](https://github.com/ZengLLQ/radioliga)

**Radioliga** is a comprehensive computational platform for **targeted radioligand therapy (RLT) drug discovery, bifunctional chelator coordination chemistry, nuclear decay & alpha-recoil microdosimetry, theranostic whole-body TMDD-PBPK modeling, automated hot-cell cassette radiosynthesis, formally verified IEC 61131-3 PLC safety interlocks, and USP \<825\> / FDA 21 CFR Part 11 GMP batch traceability**.

Designed around clinical therapeutic and diagnostic theranostic pairs — including $^{177}\text{Lu}$, $^{225}\text{Ac}$, $^{90}\text{Y}$, $^{161}\text{Tb}$, $^{212}\text{Pb}$, $^{68}\text{Ga}$, $^{64}\text{Cu}$, and $^{111}\text{In}$ — Radioliga connects molecular pharmacophore-linker-chelator design directly to cellular MIRD microdosimetry, recoiled-daughter physiological redistribution, hot-cell manufacturing automation, and global uncertainty quantification.

---

## Table of Contents

1. [System Architecture & Module Dependency Map](#1-system-architecture--module-dependency-map)
2. [Mathematical & Biophysical Formulations](#2-mathematical--biophysical-formulations)
3. [Subsystem-by-Subsystem Engineering Reference](#3-subsystem-by-subsystem-engineering-reference)
4. [Installation & Quick Start](#4-installation--quick-start)
5. [CLI Reference (9 Operational Subcommands)](#5-cli-reference-9-operational-subcommands)
6. [SDK Walkthroughs & Standalone Examples](#6-sdk-walkthroughs--standalone-examples)
7. [Quantitative Benchmarks & 8-Point Invariant Verification](#7-quantitative-benchmarks--8-point-invariant-verification)
8. [Sample 7-Bit ASCII Terminal Visualizers](#8-sample-7-bit-ascii-terminal-visualizers)
9. [Architectural Trade-Offs, Assumptions & Regulatory Disclaimers](#9-architectural-trade-offs-assumptions--regulatory-disclaimers)

---

## 1. System Architecture & Module Dependency Map

Radioliga is partitioned into **8 coupled computational subsystems** plus an end-to-end pipeline orchestrator, 7-bit ASCII visualizers, and a 9-subcommand CLI.

```mermaid
flowchart TD
    NUC["nuclides.py: Bateman Chains, Alpha Recoil, 68Ge/68Ga, Pb Shielding"]
    CHEL["chelators.py: Newton-Raphson pH Speciation, Arrhenius Kinetics, Radiolysis"]
    CONJ["conjugates.py: SMILES Graph, QSAR/ADME, Cold-Mass Kinetics, NSGA-II"]
    MICRO["microdosimetry.py: CSDA Stopping, DPK, Cellular MIRD, 3D Spheroid Cross-Fire"]
    PBPK["pbpk.py: 10-Compartment TMDD-PBPK, 213Bi Recoil, Organ BED & MTD"]
    RADCHEM["radiochemistry.py: Cassette Synthesizer Twin, Radio-HPLC EMG & USP <825> QC"]
    PLC["plc_control.py: IEC 61131-3 ST/LD Compiler, Formal Safety Verifier, OB1 Twin"]
    GMP["gmp_logistics.py: 21 CFR Part 11 Merkle EBR, PAT PCA SPC, ToC Decay Logistics"]
    UQ["calibration_uq.py: TRF + FIM PET Calibration, Morris/Sobol UQ, 8-Point Audit"]
    PIPE["pipeline.py: Integrated Discovery-to-GMP Orchestrator"]
    VIZ["ascii_viz.py: 7-Bit ASCII Terminal Visualizers"]
    CLI["cli.py: 9-Subcommand Operational CLI"]

    NUC --> CHEL
    NUC --> MICRO
    NUC --> PBPK
    NUC --> RADCHEM
    NUC --> GMP

    CONJ --> PBPK
    CONJ --> RADCHEM
    MICRO --> PBPK
    CHEL --> RADCHEM
    RADCHEM --> GMP

    NUC --> UQ
    CHEL --> UQ
    MICRO --> UQ
    PBPK --> UQ
    PLC --> UQ
    GMP --> UQ

    PBPK --> PIPE
    RADCHEM --> PIPE
    PLC --> PIPE
    GMP --> PIPE
    UQ --> PIPE

    PIPE --> CLI
    VIZ --> CLI
```

### Hot-Cell Cassette Synthesis & PLC Safety Interlock Control Loop

```mermaid
flowchart LR
    GEN["Nuclide Vial / 68Ge-68Ga Elution"] --> RXN["PID Thermal Reactor (25-95 C)"]
    RXN --> SPE["C18/HLB SPE Purification"]
    SPE --> FILT["0.22 um Sterile Filter + Bubble Point"]
    FILT --> QC["Dual UV/Gamma Radio-HPLC & Radio-TLC"]
    QC --> EBR["21 CFR Part 11 SHA-256 Merkle EBR"]
    EBR --> TOC["ToC Decay Logistics & IAEA Pb Cask"]

    SENSORS["Ion Chamber, Stack Monitor, HVAC dP, T/P, E-Stop"] --> PLC_OB1["IEC 61131-3 OB1 Scan Runtime (ST + LD)"]
    PLC_OB1 --> ACT["Heater SSR, Door Solenoid, Vent V9, Stack Damper"]
    ACT --> RXN
```

---

## 2. Mathematical & Biophysical Formulations

### 2.1 Exact Matrix-Exponential Bateman Decay & Van Loan Cumulative Integrals (`nuclides.py`)

For an arbitrary branched radionuclide decay network with atom-count vector $\mathbf{N}(t) \in \mathbb{R}_{\ge 0}^M$, the coupled Bateman equations are written in matrix form:

$$\frac{d\mathbf{N}}{dt} = \mathbf{L}\mathbf{N}(t), \qquad L_{ii} = -\lambda_i, \qquad L_{ji} = b_{i \to j}\lambda_i \quad (j \ne i)$$

where $\lambda_i = \ln(2)/t_{1/2,i}$ and $\sum_j b_{i \to j} = 1$ for every unstable species so every column of $\mathbf{L}$ sums identically to zero ($\mathbf{1}^\top \mathbf{L} = \mathbf{0}^\top$), guaranteeing exact atom conservation $\sum_i N_i(t) = \sum_i N_i(0)$.

To compute exact time-integrated nuclear transformations $\tilde{\mathbf{A}}(T) = \operatorname{diag}(\boldsymbol{\lambda}) \int_0^T \mathbf{N}(t)\,dt$ without subtraction cancellation across stiffness ratios spanning $10^{11}$ (e.g., $^{225}\text{Ac}$ $t_{1/2}=9.92\text{ d}$ paired with $^{213}\text{Po}$ $t_{1/2}=3.72\,\mu\text{s}$), Radioliga evaluates the Van Loan augmented $2M \times 2M$ block-matrix exponential:

$$\exp\!\begin{pmatrix} \mathbf{L}T & \mathbf{0} \\ \mathbf{I}T & \mathbf{0} \end{pmatrix} = \begin{pmatrix} \exp(\mathbf{L}T) & \mathbf{0} \\ \int_0^T \exp(\mathbf{L}s)\,ds & \mathbf{I} \end{pmatrix}$$

### 2.2 Alpha-Recoil Kinematics & Daughter Escape (`nuclides.py`)

By non-relativistic momentum conservation during $\alpha$-emission of energy $E_\alpha$, the heavy daughter nucleus of mass $m_R$ receives kinetic recoil energy:

$$E_R = E_\alpha \frac{m_\alpha}{m_R}$$

For $^{225}\text{Ac} \to {}^{221}\text{Fr}$ ($E_\alpha = 5.830\text{ MeV}$), $E_R = 105.6\text{ keV}$ — exceeding typical metal-chelator bond energies ($\sim 10\text{ eV}$) by $>10^4\times$ and guaranteeing chelator dissociation. The daughter ion traverses a Lindhard-Scharff-Schiott (LSS) nuclear-stopping range $R_{\text{LSS}} \approx 85\text{–}118\text{ nm}$ in tissue, with total cellular escape probability combining ballistic outward solid-angle exit and diffusion leakage scaled by the daughter half-life.

### 2.3 Multi-Species Chelator Speciation & Radiolabeling Kinetics (`chelators.py`)

With ligand protonation side-reaction coefficient $\alpha_L(\text{pH}) = 1 + \sum_{j=1}^p \beta_{H_j}[\text{H}^+]^j$ and aqueous metal hydrolysis side-reaction $\alpha_{M_i}(\text{pH}) = 1 + \sum_{n=1}^q \beta_{\text{OH},n}^{(i)}[\text{OH}^-]^n$, the conditional stability constant is:

$$\log K'_{ML}(\text{pH}) = \log K_{ML} - \log_{10}\alpha_L(\text{pH}) - \log_{10}\alpha_M(\text{pH})$$

Eliminating each competing metal concentration analytically via $[M_i] = [M_i]_T / (\alpha_{M_i} + K_{M_i L} L)$ yields a strictly monotone scalar equation in $x = \ln L$:

$$F(x) = \frac{1}{[L]_T}\left(e^x \alpha_L(\text{pH}) + \sum_i \frac{[M_i]_T K_{M_i L} e^x}{\alpha_{M_i}(\text{pH}) + K_{M_i L} e^x}\right) - 1 = 0$$

which Radioliga solves via safeguarded Newton-Raphson with analytic derivative $dF/dx$ to residual $<10^{-13}$, computing $\text{pM} = -\log_{10}[M_{\text{free}}]$. Complexation kinetics couple Arrhenius cage-entry barriers (incorporating harmonic cavity-size mismatch $\Delta E_{\text{cav}} = c_{\text{cav}}(r_M - r_{\text{cav}})^2$) with irreversible radiocolloid precipitation and ascorbate-scavenged self-radiolysis:

$$\text{RCP}(t) = \text{RCP}_0 \exp\!\left(-k_{\text{rad}}(C_{\text{asc}}) \int_0^t \dot{D}_{\text{vial}}(s)\,ds\right)$$

### 2.4 CSDA Radiation Transport, Cellular MIRD S-Values & 3D Spheroid Cross-Fire (`microdosimetry.py`)

Alpha-particle liquid-water stopping power $S_\alpha(E)$ follows a Ziegler-calibrated Bragg-peak parameterization with exact CSDA range $R_\alpha(E) = \int_0^E dE' / S_\alpha(E')$. Beta spectra use relativistic Fermi phase-space and Coulomb penetration factors $F(Z, W) = 2\pi\eta / (1 - e^{-2\pi\eta})$. Each emission's radial dose-point kernel $K(r)$ is normalized over its complete physical support so spherical energy conservation holds exactly:

$$\int_0^\infty 4\pi r^2 \rho\, K(r)\,dr = \sum_i y_i E_i$$

Cellular MIRD S-values integrate analytic concentric-sphere geometric reduction factors $\psi(r; T \leftarrow S)$ over radial energy deposition:

$$S(N \leftarrow S) = \frac{1}{m_N}\int_0^{2R_C} \psi(r; N \leftarrow S)\,\frac{dE}{dr}\,dr, \qquad S(N \leftarrow N) \ge S(N \leftarrow Cy) \ge S(N \leftarrow CS)$$

Inside an avascular tumor spheroid of radius $R$ with binding-site-barrier Thiele modulus $\phi$, ligand penetration follows $C(r)/C(R) = (R/r)\sinh(\phi r/R)/\sinh(\phi)$, and 3D cross-fire absorbed dose is computed via exact spherical-shell angular reduction:

$$D_{\text{cross}}(r) = \int_0^R A_v(r')\,\frac{2\pi r'}{r}\left[\int_{|r-r'|}^{r+r'} s\,K(s)\,ds\right] dr'$$

Radiobiological cell killing combines overkill-saturated $\text{RBE}(\text{LET})$, Lea-Catcheside protraction $G = \lambda_{\text{eff}}/(\lambda_{\text{eff}}+\mu_{\text{rep}})$, Linear-Quadratic survival, and Tumor Control Probability $\text{TCP} = \exp\!\left(-\sum_k N_k \cdot SF_k\right)$.

### 2.5 Coupled Parent + Recoiled-Daughter TMDD-PBPK & Organ BED (`pbpk.py`)

Radioliga integrates a 15-state stiff ODE system (`scipy.integrate.solve_ivp(..., method="Radau")`) tracking vascular plasma, tumor interstitial/bound/internalized TMDD compartments with finite molar-activity saturation ($R_{\text{free}} = B_{\max} - C_{\text{bound}}$), megalin-mediated renal cortex uptake with L-lysine/L-arginine nephroprotection, salivary glands, red marrow, liver, spleen, GI, rest-of-body, urinary excretion, exact decayed atom sink, and systemic/renal redistribution of recoiled $^{213}\text{Bi}$ daughters. Organ Biologically Effective Dose is:

$$\text{BED}_h = \text{RBE}\cdot D_h\left(1 + \frac{G_h D_h}{(\alpha/\beta)_h \cdot \text{RBE}}\right)$$

### 2.6 Multivariate PAT Chemometrics, Formal PLC Safety & FIM/Sobol UQ

- **PAT PCA SPC (`gmp_logistics.py`)**: SVD over standardized golden synthesis batches yields Hotelling's $T^2 = \sum_{a=1}^k t_a^2 / \lambda_a$ with exact $F$-distribution 99% UCL and squared prediction error $Q = \|\mathbf{z} - \hat{\mathbf{z}}\|_2^2$ with Jackson-Mudholkar 99% UCL.
- **Formal PLC Safety Verification (`plc_control.py`)**: Exhaustively evaluates all $2^4 \times 3 \times 2 \times 3 \times 2 \times 2 = 1{,}152$ reachable discrete hazard combinations of E-stop, synthesis phase, door request, heater demand, internal ion-chamber dose rate, stack radiation, hot-cell $\Delta P$, reactor temperature, and pressure to prove 0 counterexamples across all 5 safety invariants.
- **Calibration & Sobol UQ (`calibration_uq.py`)**: Bounded Trust-Region Reflective nonlinear least squares estimates patient $(B_{\max}, f_{\text{megalin}}, \text{GFR})$ with Fisher Information covariance $\boldsymbol{\Sigma} = s^2 (\mathbf{J}^\top \mathbf{J})^{-1}$, complemented by Morris Elementary Effects $(\mu^*, \sigma)$ and Jansen-Saltelli Sobol indices $(S_i, S_{Ti})$.

---

## 3. Subsystem-by-Subsystem Engineering Reference

| Module | Primary Classes / Functions | Core Invariants & Capabilities |
| :--- | :--- | :--- |
| `src/radioliga/nuclides.py` | `NuclideSpec`, `BatemanSolution`, `solve_bateman_chain`, `analyze_alpha_recoil`, `simulate_ge68_ga68_generator`, `compute_lead_shielding` | 8 clinical decay families (27 isotopes), exact column-zero Bateman conservation ($<10^{-14}$), Van Loan cumulative decays, LSS recoil escape, Pb broad-beam buildup & IAEA TI |
| `src/radioliga/chelators.py` | `ChelatorSpec`, `SpeciationResult`, `solve_aqueous_speciation`, `simulate_radiolabeling_kinetics`, `scan_ph_speciation_curve` | 7 clinical chelators (DOTA, DOTAGA, MACROPA, NOTA, PSC, HOPO, DTPA), exact Newton-Raphson speciation ($<10^{-13}$), room-temp MACROPA vs heated DOTA, serum challenge, ascorbate radiolysis |
| `src/radioliga/conjugates.py` | `MolGraph`, `RadioligandDesign`, `parse_smiles_graph`, `compute_descriptors`, `morgan_fingerprint`, `predict_conjugate_qsar`, `simulate_cellular_uptake`, `optimize_radioligand_nsga2` | Pure-Python SMILES graph & SSSR rings, $\log D_{7.4}$/TPSA/ECFP fingerprints, 5 clinical presets (PSMA-617, PSMA-EB-01, MACROPA-PSMA, DOTATATE, FAPI-46), cold-mass saturation ODE, 3-objective NSGA-II |
| `src/radioliga/microdosimetry.py` | `CellularMirdSValues`, `SpheroidMicrodosimetryResult`, `radial_dose_point_kernel`, `compute_cellular_mird_s_values`, `simulate_spheroid_microdosimetry`, `verify_kernel_energy_conservation` | Bragg-peak alpha CSDA, Fermi beta spectra, energy-conserving DPK ($<0.05\%$ error), MIRD geometric monotonicity, 3D spheroid Thiele binding-site barrier & cross-fire TCP |
| `src/radioliga/pbpk.py` | `PatientPhysiology`, `TheranosticPreset`, `PbpkSimulationResult`, `simulate_theranostic_pbpk`, `extrapolate_pet_to_rlt` | 15-state stiff Radau TMDD-PBPK, $^{213}\text{Bi}$ daughter renal redistribution, lysine/arginine nephroprotection, organ BED/MTD optimizer, exact atom balance ($<10^{-12}$) |
| `src/radioliga/radiochemistry.py` | `CassetteRecipeConfig`, `ChromatogramData`, `QcReleaseReport`, `simulate_cassette_synthesis`, `simulate_radio_hplc_and_tlc`, `evaluate_qc_release` | 5-phase cassette thermal/pressure/HVAC twin, SPE trapping, dual UV/gamma EMG Radio-HPLC with Poisson noise, Radio-TLC colloid deconvolution, USP \<825\> 8-spec QC gate |
| `src/radioliga/plc_control.py` | `StParser`, `TonTimer`, `CtuCounter`, `PidBlock`, `LadderRung`, `compile_st`, `verify_hotcell_safety_invariants`, `run_hotcell_plc_simulation` | Full IEC 61131-3 ST lexer/parser/evaluator + LD rungs, 1,152-state formal proof of 5 radiation/HVAC/thermal/E-stop invariants, 6 fault-injection stress modes |
| `src/radioliga/gmp_logistics.py` | `ElectronicBatchRecord`, `PatPcaModel`, `TocLogisticsPlan`, `build_gmp_batch_record`, `fit_pat_pca_model`, `score_pat_batch`, `plan_toc_decay_logistics` | FDA 21 CFR Part 11 SHA-256 hash chain & Merkle root with tamper rejection, SVD-PCA $T^2$/Q-residual SPC, exact ToC inverse-decay logistics ($<10^{-15}$) |
| `src/radioliga/calibration_uq.py` | `CalibrationResult`, `SensitivityUqResult`, `SystemInvariantAudit`, `calibrate_patient_pbpk_from_pet`, `run_sobol_and_morris_uq`, `run_system_invariant_audit` | Bounded TRF PET-to-RLT calibration + FIM covariance, Morris $(\mu^*, \sigma)$ & Jansen-Saltelli Sobol $(S_1, S_T)$ indices, 8-point cross-subsystem invariant audit |
| `src/radioliga/pipeline.py` & `ascii_viz.py` & `cli.py` | `run_integrated_theranostic_pipeline`, 8 pure 7-bit ASCII renderers, 9-subcommand `argparse` CLI | Headless cross-platform cp1252-safe ASCII visualizers and turnkey discovery-to-GMP execution |

---

## 4. Installation & Quick Start

Requires **Python 3.11+**, `numpy >= 1.26`, and `scipy >= 1.12` (zero native C++/CUDA extensions or platform-fragile binary wheels).

```bash
git clone https://github.com/ZengLLQ/radioliga.git
cd radioliga
pip install -e ".[dev]"

# Verify installation and full test suite
python -m compileall -q src
flake8 src tests examples --max-line-length=120 --extend-ignore=E203,W503
mypy src
pytest -v
```

---

## 5. CLI Reference (9 Operational Subcommands)

Invoke via the installed console script `radioliga` or `python -m radioliga.cli`:

```bash
# 1. Exact Bateman decay chain, alpha-recoil escape & Pb shielding
radioliga decay --nuclide Ac-225 --activity-gbq 0.01 --hours 240 --lead-mm 25

# 2. Chelator pH speciation titration, radiolabeling kinetics & radiolysis shelf-life
radioliga chelate --chelator MACROPA --nuclide Ac-225 --temp-c 25 --ph 5.5 --minutes 15

# 3. Radioligand molecular graph QSAR, cold-mass cellular kinetics & NSGA-II Pareto design
radioliga design --preset psma_617 --generations 8 --pop-size 16 --seed 7

# 4. Cellular MIRD S-values & 3D tumor spheroid cross-fire microdosimetry
radioliga microdose --nuclide Lu-177 --radius-um 250 --thiele 2.8

# 5. 10-compartment theranostic TMDD-PBPK, daughter recoil & organ BED/MTD optimization
radioliga pbpk --preset ac225_psma_617 --lysine-block 0.35

# 6. Automated cassette radiosynthesis twin, Radio-HPLC QC, 21 CFR Part 11 EBR & ToC logistics
radioliga synthesize --preset lu177_psma_617 --transit-h 36

# 7. IEC 61131-3 ST/LD compiler, 1,152-state formal safety proof & fault-injection audit
radioliga plc-audit --steps 80 --inject-fault door_override

# 8. PET-to-RLT TRF+FIM calibration, Morris/Sobol UQ & 8-point system invariant audit
radioliga uq --samples 16 --seed 7

# 9. Full end-to-end discovery-to-GMP-hot-cell pipeline demonstration
radioliga demo --preset ac225_psma_617 --seed 7
```

---

## 6. SDK Walkthroughs & Standalone Examples

### Example SDK Workflow

```python
from radioliga import (
    CONJUGATE_PRESETS,
    PatientPhysiology,
    extrapolate_pet_to_rlt,
    run_hotcell_plc_simulation,
    run_system_invariant_audit,
    simulate_radiolabeling_kinetics,
    simulate_theranostic_pbpk,
)

# Compare room-temperature Ac-225 labeling: MACROPA vs DOTA
mac = simulate_radiolabeling_kinetics("MACROPA", "Ac-225", temperature_c=25.0, ph=5.5, reaction_time_min=15.0)
print(f"MACROPA @ 25 C RCC = {mac.final_rcc * 100:.2f}%, 7d serum = {mac.serum_intact_7d * 100:.2f}%")

# Extrapolate diagnostic 68Ga-PSMA-617 PET scan to 8 MBq 225Ac therapy
phys = PatientPhysiology(tumor_bmax_nm=450.0, lysine_arginine_block_fraction=0.35)
pet = simulate_theranostic_pbpk(CONJUGATE_PRESETS["psma_617"], "Ga-68", 0.185, physiology=phys)
ac_rlt = extrapolate_pet_to_rlt(pet, therapy_nuclide="Ac-225", therapy_activity_gbq=0.008, physiology=phys)
print(f"Kidney recoil dose = {ac_rlt.organ_dosimetry['kidney_cortex'].daughter_recoil_dose_gy:.3f} Gy")

# Formally verify IEC 61131-3 hot-cell safety interlocks under fault injection
plc = run_hotcell_plc_simulation(steps=80, inject_fault="heater_runaway")
assert plc.verification_report.all_proved and plc.safety_violations == 0

# Run full 8-point physical/regulatory invariant audit
audit = run_system_invariant_audit()
assert audit.all_passed
```

### Included Standalone Example Scripts

1. `examples/run_decay_and_chelation.py` — $^{225}\text{Ac}$ Bateman cascade, alpha-recoil bond rupture, $^{68}\text{Ge}/^{68}\text{Ga}$ generator elution, MACROPA vs DOTA complexation, and $^{212}\text{Pb}$ lead shielding.
2. `examples/run_microdosimetry_and_pbpk.py` — $^{225}\text{Ac}$ / $^{177}\text{Lu}$ / $^{90}\text{Y}$ / $^{161}\text{Tb}$ 3D spheroid cross-fire comparison and diagnostic $^{68}\text{Ga}$ PET extrapolation to $^{177}\text{Lu}$ and $^{225}\text{Ac}$ therapy.
3. `examples/run_hotcell_plc_and_synthesis.py` — Automated cassette synthesis, Radio-HPLC QC release, 21 CFR Part 11 Merkle EBR, SVD-PCA PAT fault detection, ToC logistics, and 4 PLC fault-injection scenarios.
4. `examples/run_theranostic_calibration_uq.py` — NSGA-II multi-objective PSMA optimization, bounded TRF + FIM patient calibration, Sobol/Morris sensitivity, and 8-point invariant audit.

---

## 7. Quantitative Benchmarks & 8-Point Invariant Verification

### 7.1 Radionuclide Microdosimetry Benchmark ($R_{\text{spheroid}} = 250\,\mu\text{m}$, $\phi = 2.8$)

| Nuclide | Mode | $S(N \leftarrow N)$ [Gy/(Bq·s)] | RBE | Mean Spheroid Dose (Gy) | Center / Rim Ratio | Cross-Fire Share | TCP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ac-225** | $4\alpha + 2\beta^-$ | `3.55e-01` | `5.32` | `256.94` | `0.71` | `88.3%` | `1.000` |
| **Tb-161** | $\beta^- + \text{IC/Auger}$ | `2.04e-02` | `1.26` | `157.71` | `0.56` | `39.6%` | `1.000` |
| **Lu-177** | $\beta^- + \gamma$ | `1.02e-03` | `1.00` | `50.38` | `1.17` | `87.6%` | `0.997` |
| **Y-90** | High-$E\ \beta^-$ | `3.27e-04` | `1.00` | `43.25` | `1.30` | `94.8%` | `0.952` |

> Notice the emergent radiobiological physics captured from first principles: $^{161}\text{Tb}$ achieves a **20× higher nuclear self-dose** than $^{177}\text{Lu}$ via abundant short-range Auger/conversion electrons, whereas high-energy $^{90}\text{Y}$ achieves the highest cross-fire share (**94.8%**) and center-to-rim ratio (**1.30**) to overcome binding-site-barrier penetration limits in larger spheroids.

### 7.2 8-Point System Conservation & Regulatory Invariant Audit

| Invariant ID | Subsystem | Verified Metric | Threshold | Status |
| :--- | :--- | :---: | :--- | :---: |
| `INV_01_BATEMAN_ATOM_CONSERVATION` | `nuclides` | `2.369e-15` | `< 1e-10` rel err | PASS |
| `INV_02_CHELATOR_MASS_BALANCE` | `chelators` | `3.388e-16` | `< 1e-10` rel err | PASS |
| `INV_03_DPK_ENERGY_CONSERVATION` | `microdosimetry` | `3.593e-04` | `< 0.02` rel err | PASS |
| `INV_04_MIRD_GEOMETRIC_MONOTONICITY` | `microdosimetry` | `4.900e+01` | $S(N\!\leftarrow\!N)\ge S(N\!\leftarrow\!Cy)\ge S(N\!\leftarrow\!CS)$ | PASS |
| `INV_05_PBPK_MASS_CONSERVATION` | `pbpk` | `3.217e-13` | `< 1e-4` rel err | PASS |
| `INV_06_PLC_FORMAL_SAFETY_PROOFS` | `plc_control` | `0 / 1,152` | `0` counterexamples | PASS |
| `INV_07_21CFR11_MERKLE_INTEGRITY` | `gmp_logistics` | `1.000` | SHA-256 chain & Merkle verified | PASS |
| `INV_08_TOC_DECAY_REVERSIBILITY` | `gmp_logistics` | `1.200e-16` | `< 1e-12` rel err | PASS |

---

## 8. Sample 7-Bit ASCII Terminal Visualizers

All terminal visualizers strictly emit printable 7-bit ASCII (0x20–0x7E) for full Windows cp1252 and headless CI compatibility.

```text
=== 2D Tumor Spheroid Absorbed Dose Cross-Section: Lu-177 (R=250 um) ===
Mean Dose: 50.38 Gy | Center/Rim: 1.17 | Cross-fire: 87.6% | TCP: 0.997
  |                ######                |
  |          ##%%%%%%%%%%%%%%##          |
  |        %%%%@@@@@@@@@@@@@@%%%%        |
  |      %%@@@@@@@@@@@@@@@@@@@@@@%%      |
  |    %%@@@@@@@@@@@@@@@@@@@@@@@@@@%%    |
  |  ##%%@@@@@@@@@@@@@@@@@@@@@@@@@@%%##  |
  |  %%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%  |
  |  %%@@@@@@@@@@@@@@%%@@@@@@@@@@@@@@%%  |
  |##%%@@@@@@@@@@@@%%%%%%@@@@@@@@@@@@%%##|
  |##%%@@@@@@@@@@%%%%%%%%%%@@@@@@@@@@%%##|
  |##%%@@@@@@@@@@@@%%%%%%@@@@@@@@@@@@%%##|
  |  %%@@@@@@@@@@@@@@%%@@@@@@@@@@@@@@%%  |
  |  %%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%%  |
  |  ##%%@@@@@@@@@@@@@@@@@@@@@@@@@@%%##  |
  |    %%@@@@@@@@@@@@@@@@@@@@@@@@@@%%    |
  |      %%@@@@@@@@@@@@@@@@@@@@@@%%      |
  |        %%%%@@@@@@@@@@@@@@%%%%        |
  |          ##%%%%%%%%%%%%%%##          |
  |                ######                |
Scale: [ ] 0 Gy -> [@] 53.08 Gy  (palette: ' .:-=+*#%@')
```

```text
=== Hot-Cell IEC 61131-3 PLC Interlock Audit (fault=door_override) ===
Formal States Explored: 1152 | All 5 Invariants Proved: True | Runtime Safety Violations: 0

Ladder Logic Rungs:
  R01_SAFE_TRANSFER_PERMIT |-[ ESTOP_OK ]--[ SYNTH_ACTIVE ]--[/SYNTH_PAUSE]--[/ALARM_HVAC]--[/ALARM_RADIATION]--[/DOOR_UNLOCK_CMD]--(C:CASSETTE_VALVE_POWER)-|
  R02_LATCH_DECAY_HOLD     |-[ ALARM_RADIATION ]--(S:DECAY_TANK_DIVERT_LATCH)-|

Formal Safety Invariants:
  [PROVED] INV1_DOOR_RAD_LOCKOUT      (CE=0/1152) - Door solenoid locked whenever cell dose > 25 uSv/h or synthesis active
  [PROVED] INV2_HVAC_CONTAINMENT      (CE=0/1152) - HVAC dP excursion outside [-180, -40] Pa pauses synth and seals damper
  [PROVED] INV3_THERMAL_OVERPRESSURE  (CE=0/1152) - Reactor T > 115 C or P > 3.5 bar kills heater SSR and opens vent V9
  [PROVED] INV4_STACK_ALARA_SEAL      (CE=0/1152) - Stack exhaust > 10 uSv/h latches decay-tank diversion and damper seal
  [PROVED] INV5_ESTOP_DOMINANCE       (CE=0/1152) - Hardware E-Stop overrides every actuator to fail-safe de-energized state
```

---

## 9. Architectural Trade-Offs, Assumptions & Regulatory Disclaimers

- **Continuous Slowing-Down vs Event-by-Event Monte Carlo**: Microdosimetry employs CSDA stopping powers, analytic concentric-sphere geometric reduction factors, and 3D radial shell convolutions rather than full Geant4/TOPAS event-by-event secondary $\delta$-ray track-structure Monte Carlo. This enables millisecond-scale coupling inside PBPK and NSGA-II loops while conserving spherical energy to `< 0.04%`.
- **Whole-Body Organ S-Matrix vs Patient-Specific Voxel S-Values**: Organ cross-irradiation uses reference 70 kg adult organ masses and cross-organ gamma absorbed fractions rather than CT-segmented patient voxel phantoms.
- **Lumped Daughter Recoil Kinetics**: Recoiled $^{225}\text{Ac}$ daughters are modeled via a lumped $^{213}\text{Bi}$ systemic/renal redistribution compartment rather than separate vascular transit ODEs for every sub-second intermediate ($^{217}\text{At}$, $^{213}\text{Po}$).
- **Discrete Abstraction in Formal PLC Verification**: The exhaustive 1,152-state proof covers discrete threshold partitions across all interlock boundaries; continuous analog dynamics are validated separately via plant-in-the-loop fault-injection simulations.
- **Research & Simulation Scope Disclaimer**: Radioliga is a computational research, education, and hypothesis-generation software simulator. It is **not** an FDA/EMA-cleared clinical treatment-planning system, certified medical device, or validated GMP/GAMP 5 production PLC firmware.
