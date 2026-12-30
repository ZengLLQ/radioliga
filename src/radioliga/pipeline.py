"""End-to-end integrated theranostic discovery, microdosimetry, PBPK, synthesis, PLC, and GMP pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from radioliga.calibration_uq import (
    CalibrationResult,
    SensitivityUqResult,
    SystemInvariantAudit,
    calibrate_patient_pbpk_from_pet,
    run_sobol_and_morris_uq,
    run_system_invariant_audit,
)
from radioliga.chelators import (
    RadiolabelingResult,
    SpeciationResult,
    simulate_radiolabeling_kinetics,
    solve_aqueous_speciation,
)
from radioliga.conjugates import (
    CONJUGATE_PRESETS,
    CellularKineticsResult,
    ParetoCandidate,
    QsarAdmePrediction,
    optimize_radioligand_nsga2,
    predict_conjugate_qsar,
    simulate_cellular_uptake,
)
from radioliga.gmp_logistics import (
    ElectronicBatchRecord,
    PatBatchAudit,
    TocLogisticsPlan,
    build_gmp_batch_record,
    extract_pat_feature_vector,
    fit_pat_pca_model,
    plan_toc_decay_logistics,
    score_pat_batch,
)
from radioliga.microdosimetry import (
    CellularMirdSValues,
    SpheroidMicrodosimetryResult,
    compute_cellular_mird_s_values,
    simulate_spheroid_microdosimetry,
)
from radioliga.nuclides import AlphaRecoilReport, BatemanSolution, analyze_alpha_recoil, solve_bateman_chain
from radioliga.pbpk import PatientPhysiology, PbpkSimulationResult, THERANOSTIC_PRESETS, simulate_theranostic_pbpk
from radioliga.plc_control import PlcPlantSimulationResult, run_hotcell_plc_simulation
from radioliga.radiochemistry import SynthesisBatchResult, default_recipe_for_preset, simulate_cassette_synthesis


@dataclass(frozen=True)
class IntegratedTheranosticReport:
    """Complete end-to-end report spanning discovery, biophysics, PBPK, hot-cell PLC, GMP, and UQ."""

    preset_name: str
    nuclide: str
    chelator: str
    bateman: BatemanSolution
    alpha_recoil: List[AlphaRecoilReport]
    speciation: SpeciationResult
    radiolabeling: RadiolabelingResult
    qsar: QsarAdmePrediction
    cellular_kinetics: CellularKineticsResult
    pareto_top: List[ParetoCandidate]
    mird_cell: CellularMirdSValues
    spheroid: SpheroidMicrodosimetryResult
    pbpk: PbpkSimulationResult
    synthesis: SynthesisBatchResult
    plc_run: PlcPlantSimulationResult
    ebr: ElectronicBatchRecord
    ebr_verified: bool
    pat_audit: PatBatchAudit
    toc_plan: TocLogisticsPlan
    calibration: CalibrationResult
    uq: SensitivityUqResult
    invariant_audit: SystemInvariantAudit


def run_integrated_theranostic_pipeline(
    preset_name: str = "ac225_psma_617",
    transit_hours: float = 24.0,
    seed: int = 7,
) -> IntegratedTheranosticReport:
    """Execute the full discovery-to-GMP-hot-cell pipeline for a clinical theranostic preset."""
    if preset_name not in THERANOSTIC_PRESETS:
        raise ValueError(f"Unknown theranostic preset: {preset_name}")
    tp = THERANOSTIC_PRESETS[preset_name]
    conj = CONJUGATE_PRESETS[tp.conjugate_preset]

    # 1. Nuclear decay & alpha recoil
    times_s = np.linspace(0.0, 240.0 * 3600.0, 81)
    bateman = solve_bateman_chain(tp.nuclide, tp.injected_activity_gbq * 1.0e9, times_s)
    recoil = analyze_alpha_recoil(tp.nuclide, internalized_fraction=0.75)

    # 2. Chelator speciation & labeling kinetics
    recipe = default_recipe_for_preset(preset_name)
    spec = solve_aqueous_speciation(conj.chelator, tp.nuclide, ph=recipe.buffer_ph, competitor_metals_m={"Zn": 1.0e-6})
    labeling = simulate_radiolabeling_kinetics(
        chelator_name=conj.chelator,
        nuclide_symbol=tp.nuclide,
        temperature_c=recipe.reactor_setpoint_c,
        ph=recipe.buffer_ph,
        reaction_time_min=recipe.reaction_time_min,
        activity_gbq=recipe.starting_activity_gbq,
        precursor_nmol=recipe.precursor_nmol,
    )

    # 3. Conjugate QSAR, cellular uptake & NSGA-II design
    qsar = predict_conjugate_qsar(conj)
    cell_kin = simulate_cellular_uptake(conj, ligand_conc_nm=2.0, cold_competitor_nm=4.0)
    pareto = optimize_radioligand_nsga2(tp.conjugate_preset, generations=6, pop_size=12, seed=seed)[:5]

    # 4. Cellular MIRD S-values & 3D spheroid cross-fire microdosimetry
    mird_cell = compute_cellular_mird_s_values(tp.nuclide)
    cum_act_cell = 2.0e2 if tp.nuclide == "Ac-225" else 2.5e4
    spheroid = simulate_spheroid_microdosimetry(
        tp.nuclide,
        spheroid_radius_um=250.0,
        mean_cumulated_activity_bq_s_per_cell=cum_act_cell,
    )

    # 5. Theranostic 10-compartment TMDD-PBPK with lysine nephroprotection
    phys = PatientPhysiology(lysine_arginine_block_fraction=tp.lysine_block)
    pbpk = simulate_theranostic_pbpk(
        design=conj,
        nuclide_symbol=tp.nuclide,
        injected_activity_gbq=tp.injected_activity_gbq,
        molar_activity_gbq_per_umol=tp.molar_activity_gbq_per_umol,
        physiology=phys,
        preset_name=preset_name,
    )

    # 6. Automated hot-cell cassette synthesis + Radio-HPLC QC
    synthesis = simulate_cassette_synthesis(recipe, seed=seed)

    # 7. IEC 61131-3 hot-cell PLC verification + fault injection run
    plc_run = run_hotcell_plc_simulation(
        steps=80,
        scan_dt_s=0.5,
        setpoint_temp_c=recipe.reactor_setpoint_c,
        inject_fault="door_override",
    )

    # 8. GMP 21 CFR Part 11 EBR, PAT PCA SPC & ToC logistics
    ebr = build_gmp_batch_record(synthesis, batch_id=f"RL-{preset_name.upper()}-001")
    ebr_ok, _ = ebr.verify_integrity()

    # Build golden reference ensemble for PAT PCA control chart
    golden_vecs = [
        extract_pat_feature_vector(simulate_cassette_synthesis(recipe, seed=100 + idx))
        for idx in range(10)
    ]
    pat_model = fit_pat_pca_model(np.vstack(golden_vecs), n_components=3)
    pat_audit = score_pat_batch(pat_model, extract_pat_feature_vector(synthesis))

    toc_plan = plan_toc_decay_logistics(
        nuclide_symbol=tp.nuclide,
        dose_per_patient_toc_gbq=tp.injected_activity_gbq,
        patient_doses=4,
        transit_hours=transit_hours,
        rcp_shelf_life_h=max(labeling.rcp_shelf_life_h, 48.0),
    )

    # 9. Calibration, Sobol UQ & 8-point system invariant audit
    cal = calibrate_patient_pbpk_from_pet(conjugate_preset=tp.conjugate_preset, nuclide="Lu-177", seed=seed)
    uq = run_sobol_and_morris_uq(conjugate_preset=tp.conjugate_preset, nuclide="Lu-177", n_samples=10, seed=seed)
    inv_audit = run_system_invariant_audit()

    return IntegratedTheranosticReport(
        preset_name=preset_name,
        nuclide=tp.nuclide,
        chelator=conj.chelator,
        bateman=bateman,
        alpha_recoil=recoil,
        speciation=spec,
        radiolabeling=labeling,
        qsar=qsar,
        cellular_kinetics=cell_kin,
        pareto_top=pareto,
        mird_cell=mird_cell,
        spheroid=spheroid,
        pbpk=pbpk,
        synthesis=synthesis,
        plc_run=plc_run,
        ebr=ebr,
        ebr_verified=ebr_ok,
        pat_audit=pat_audit,
        toc_plan=toc_plan,
        calibration=cal,
        uq=uq,
        invariant_audit=inv_audit,
    )
