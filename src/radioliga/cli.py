"""Command-line interface for Radioliga (9 operational subcommands)."""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from radioliga.ascii_viz import (
    render_bateman_ascii,
    render_chromatogram_ascii,
    render_invariant_audit_ascii,
    render_pbpk_organ_dosimetry_ascii,
    render_ph_speciation_ascii,
    render_plc_ladder_and_trace_ascii,
    render_sobol_tornado_ascii,
    render_spheroid_heatmap_ascii,
)
from radioliga.calibration_uq import (
    calibrate_patient_pbpk_from_pet,
    run_sobol_and_morris_uq,
    run_system_invariant_audit,
)
from radioliga.chelators import (
    CHELATOR_LIBRARY,
    scan_ph_speciation_curve,
    simulate_radiolabeling_kinetics,
)
from radioliga.conjugates import (
    CONJUGATE_PRESETS,
    optimize_radioligand_nsga2,
    predict_conjugate_qsar,
    simulate_cellular_uptake,
)
from radioliga.gmp_logistics import build_gmp_batch_record, plan_toc_decay_logistics
from radioliga.microdosimetry import (
    compute_cellular_mird_s_values,
    simulate_spheroid_microdosimetry,
)
from radioliga.nuclides import (
    NUCLIDE_LIBRARY,
    analyze_alpha_recoil,
    compute_lead_shielding,
    solve_bateman_chain,
)
from radioliga.pbpk import PatientPhysiology, THERANOSTIC_PRESETS, simulate_theranostic_pbpk
from radioliga.pipeline import run_integrated_theranostic_pipeline
from radioliga.plc_control import run_hotcell_plc_simulation
from radioliga.radiochemistry import default_recipe_for_preset, simulate_cassette_synthesis


def _cmd_decay(args: argparse.Namespace) -> int:
    times_s = np.linspace(0.0, args.hours * 3600.0, 91)
    sol = solve_bateman_chain(args.nuclide, args.activity_gbq * 1.0e9, times_s)
    recoil = analyze_alpha_recoil(args.nuclide)
    shield = compute_lead_shielding(args.nuclide, args.activity_gbq, lead_thickness_mm=args.lead_mm)
    print(render_bateman_ascii(sol))
    print(f"Total ionizing energy over {args.hours:.1f} h: {sol.total_energy_released_j:.4e} J")
    if recoil:
        print("Alpha-Recoil Daughter Escape Analysis:")
        for r in recoil:
            print(
                f"  {r.parent} -> {r.daughter}: E_alpha={r.alpha_energy_mev:.2f} MeV | "
                f"E_recoil={r.recoil_energy_kev:.1f} keV | LSS={r.lss_range_nm:.1f} nm | "
                f"Cell Escape={r.cell_escape_probability * 100.0:.1f}%"
            )
    print(
        f"Pb Shielding ({shield.lead_thickness_mm:.1f} mm): {shield.unshielded_dose_rate_msv_h_at_1m:.4f} -> "
        f"{shield.shielded_dose_rate_msv_h_at_1m:.5f} mSv/h @ 1m | HVL={shield.effective_hvl_mm:.2f} mm | "
        f"TI={shield.transport_index:.3f} ({shield.iaea_label_category})"
    )
    return 0


def _cmd_chelate(args: argparse.Namespace) -> int:
    curve = scan_ph_speciation_curve(args.chelator, args.nuclide, np.linspace(2.0, 9.0, 15))
    lab = simulate_radiolabeling_kinetics(
        chelator_name=args.chelator,
        nuclide_symbol=args.nuclide,
        temperature_c=args.temp_c,
        ph=args.ph,
        reaction_time_min=args.minutes,
        activity_gbq=args.activity_gbq,
        precursor_nmol=args.precursor_nmol,
    )
    print(render_ph_speciation_ascii(curve))
    print(
        f"Radiolabeling ({args.temp_c:.1f} C, pH {args.ph:.1f}, {args.minutes:.1f} min): "
        f"RCC={lab.final_rcc * 100.0:.2f}% | Colloid={lab.colloid_fraction * 100.0:.2f}% | "
        f"Am={lab.molar_activity_gbq_per_umol:.2f} GBq/umol | 7d Serum={lab.serum_intact_7d * 100.0:.2f}% | "
        f"RCP Shelf-Life={lab.rcp_shelf_life_h:.1f} h"
    )
    return 0


def _cmd_design(args: argparse.Namespace) -> int:
    base = CONJUGATE_PRESETS[args.preset]
    qsar = predict_conjugate_qsar(base)
    cell = simulate_cellular_uptake(base, ligand_conc_nm=2.0, cold_competitor_nm=4.0)
    pareto = optimize_radioligand_nsga2(
        args.preset, generations=args.generations, pop_size=args.pop_size, seed=args.seed
    )
    print(f"=== Radioligand QSAR & NSGA-II Multi-Objective Design: {args.preset} ({base.target_receptor}) ===")
    print(
        f"Baseline: MW={qsar.descriptors.molecular_weight_da:.1f} Da | logD7.4={qsar.descriptors.logd_74:.2f} | "
        f"TPSA={qsar.descriptors.tpsa_a2:.1f} A^2 | Kd={qsar.predicted_kd_nm:.2f} nM | "
        f"fu={qsar.plasma_unbound_fraction:.3f} | Megalin={qsar.renal_megalin_uptake_index:.2f}"
    )
    print(
        f"Cellular Uptake (4h): Internalized Frac={cell.internalized_fraction_at_4h * 100.0:.1f}% | "
        f"Cold-Mass Retention Factor={cell.specific_activity_penalty_factor:.3f}"
    )
    print("Top Pareto Front Candidates:")
    print("Rank | Candidate         | Chelator | Albumin    |  Kd(nM) | Megalin | HepFrac | T/K Index")
    print("-----+-------------------+----------+------------+---------+---------+---------+----------")
    for cand in pareto[:6]:
        print(
            f"  {cand.pareto_rank:2d} | {cand.design.name:17s} | {cand.design.chelator:8s} | "
            f"{cand.design.albumin_binder:10s} | {cand.qsar.predicted_kd_nm:7.2f} | "
            f"{cand.qsar.renal_megalin_uptake_index:7.2f} | {cand.qsar.hepatobiliary_fraction:7.3f} | "
            f"{cand.qsar.tumor_to_kidney_qsar_index:9.2f}"
        )
    return 0


def _cmd_microdose(args: argparse.Namespace) -> int:
    mird = compute_cellular_mird_s_values(args.nuclide, cell_radius_um=8.0, nucleus_radius_um=5.0)
    cum_act = 2.0e2 if args.nuclide == "Ac-225" else 2.5e4
    sph = simulate_spheroid_microdosimetry(
        args.nuclide,
        spheroid_radius_um=args.radius_um,
        mean_cumulated_activity_bq_s_per_cell=cum_act,
        thiele_modulus=args.thiele,
    )
    print(
        f"Cellular MIRD S-Values ({args.nuclide}): S(N<-N)={mird.s_n_from_n:.3e} | "
        f"S(N<-Cy)={mird.s_n_from_cy:.3e} | S(N<-CS)={mird.s_n_from_cs:.3e} Gy/(Bq s) | "
        f"LET={mird.mean_let_kev_um:.1f} keV/um | RBE={mird.rbe_estimated:.2f}"
    )
    print(render_spheroid_heatmap_ascii(sph))
    return 0


def _cmd_pbpk(args: argparse.Namespace) -> int:
    tp = THERANOSTIC_PRESETS[args.preset]
    conj = CONJUGATE_PRESETS[tp.conjugate_preset]
    act = args.activity_gbq if args.activity_gbq is not None else tp.injected_activity_gbq
    phys = PatientPhysiology(lysine_arginine_block_fraction=args.lysine_block)
    res = simulate_theranostic_pbpk(
        design=conj,
        nuclide_symbol=tp.nuclide,
        injected_activity_gbq=act,
        molar_activity_gbq_per_umol=tp.molar_activity_gbq_per_umol,
        physiology=phys,
        preset_name=args.preset,
    )
    print(render_pbpk_organ_dosimetry_ascii(res))
    return 0


def _cmd_synthesize(args: argparse.Namespace) -> int:
    recipe = default_recipe_for_preset(args.preset)
    batch = simulate_cassette_synthesis(recipe, seed=args.seed)
    ebr = build_gmp_batch_record(batch)
    ebr_ok, ebr_msg = ebr.verify_integrity()
    toc = plan_toc_decay_logistics(
        recipe.nuclide,
        dose_per_patient_toc_gbq=THERANOSTIC_PRESETS[args.preset].injected_activity_gbq,
        patient_doses=4,
        transit_hours=args.transit_h,
    )
    print(render_chromatogram_ascii(batch.chromatogram))
    print(
        f"Synthesis Batch ({args.preset}): DC-RCY={batch.decay_corrected_rcy_pct:.1f}% | "
        f"NDC-RCY={batch.non_decay_corrected_rcy_pct:.1f}% | EoS={batch.product_vial_activity_gbq:.4f} GBq | "
        f"QC={batch.qc_report.release_disposition}"
    )
    print(f"21 CFR Part 11 EBR: {ebr_msg} (ok={ebr_ok})")
    print(
        f"ToC Logistics ({args.transit_h:.1f} h transit, 4 doses): "
        f"Req EoS={toc.required_eos_activity_gbq:.4f} GBq | "
        f"IAEA={toc.shielding.iaea_label_category} (TI={toc.shielding.transport_index:.3f})"
    )
    return 0


def _cmd_plc_audit(args: argparse.Namespace) -> int:
    sim = run_hotcell_plc_simulation(steps=args.steps, inject_fault=args.inject_fault)
    print(render_plc_ladder_and_trace_ascii(sim))
    return 0


def _cmd_uq(args: argparse.Namespace) -> int:
    cal = calibrate_patient_pbpk_from_pet(seed=args.seed)
    uq = run_sobol_and_morris_uq(n_samples=args.samples, seed=args.seed)
    inv = run_system_invariant_audit()
    print("=== PET-to-RLT Bounded TRF + Fisher Information Calibration ===")
    for name, tr, est, se, err in zip(
        cal.parameter_names, cal.true_values, cal.estimated_values, cal.std_errors_fim, cal.relative_errors_pct
    ):
        print(f"  {name:16s}: true={tr:7.3f} | est={est:7.3f} +/- {se:6.3f} (err={err:4.1f}%)")
    print(f"  RMSE={cal.rmse_pct_id:.4f} %ID | FIM cond={cal.fim_condition_number:.2e} | converged={cal.converged}")
    print()
    print(render_sobol_tornado_ascii(uq))
    print()
    print(render_invariant_audit_ascii(inv))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    rep = run_integrated_theranostic_pipeline(preset_name=args.preset, seed=args.seed)
    print(f"================ RADIOLIGA END-TO-END DEMO: {rep.preset_name} ================")
    print(render_bateman_ascii(rep.bateman))
    print()
    print(render_spheroid_heatmap_ascii(rep.spheroid))
    print()
    print(render_pbpk_organ_dosimetry_ascii(rep.pbpk))
    print()
    print(render_chromatogram_ascii(rep.synthesis.chromatogram))
    print()
    print(render_plc_ladder_and_trace_ascii(rep.plc_run))
    print()
    print(render_sobol_tornado_ascii(rep.uq))
    print()
    print(render_invariant_audit_ascii(rep.invariant_audit))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the 9-subcommand Radioliga CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="radioliga",
        description="Targeted radioligand discovery, microdosimetry, theranostic PBPK, and hot-cell PLC twin.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dec = sub.add_parser("decay", help="Bateman decay-chain kinetics, alpha-recoil, and Pb shielding")
    p_dec.add_argument("--nuclide", default="Ac-225", choices=sorted(NUCLIDE_LIBRARY.keys()))
    p_dec.add_argument("--activity-gbq", type=float, default=0.01)
    p_dec.add_argument("--hours", type=float, default=240.0)
    p_dec.add_argument("--lead-mm", type=float, default=25.0)
    p_dec.set_defaults(func=_cmd_decay)

    p_ch = sub.add_parser("chelate", help="Chelator pH speciation, radiolabeling kinetics, and serum stability")
    p_ch.add_argument("--chelator", default="DOTA", choices=sorted(CHELATOR_LIBRARY.keys()))
    p_ch.add_argument("--nuclide", default="Lu-177", choices=sorted(NUCLIDE_LIBRARY.keys()))
    p_ch.add_argument("--temp-c", type=float, default=95.0)
    p_ch.add_argument("--ph", type=float, default=4.5)
    p_ch.add_argument("--minutes", type=float, default=25.0)
    p_ch.add_argument("--activity-gbq", type=float, default=7.4)
    p_ch.add_argument("--precursor-nmol", type=float, default=250.0)
    p_ch.set_defaults(func=_cmd_chelate)

    p_des = sub.add_parser("design", help="Radioligand QSAR descriptors, cellular uptake, and NSGA-II design")
    p_des.add_argument("--preset", default="psma_617", choices=sorted(CONJUGATE_PRESETS.keys()))
    p_des.add_argument("--generations", type=int, default=8)
    p_des.add_argument("--pop-size", type=int, default=16)
    p_des.add_argument("--seed", type=int, default=7)
    p_des.set_defaults(func=_cmd_design)

    p_mic = sub.add_parser("microdose", help="Cellular MIRD S-values and 3D tumor spheroid cross-fire dosimetry")
    p_mic.add_argument("--nuclide", default="Lu-177", choices=sorted(NUCLIDE_LIBRARY.keys()))
    p_mic.add_argument("--radius-um", type=float, default=250.0)
    p_mic.add_argument("--thiele", type=float, default=2.8)
    p_mic.set_defaults(func=_cmd_microdose)

    p_pb = sub.add_parser("pbpk", help="10-compartment theranostic TMDD-PBPK and organ BED/MTD dosimetry")
    p_pb.add_argument("--preset", default="lu177_psma_617", choices=sorted(THERANOSTIC_PRESETS.keys()))
    p_pb.add_argument("--activity-gbq", type=float, default=None)
    p_pb.add_argument("--lysine-block", type=float, default=0.35)
    p_pb.set_defaults(func=_cmd_pbpk)

    p_syn = sub.add_parser("synthesize", help="Hot-cell cassette radiosynthesizer twin, Radio-HPLC QC, and ToC")
    p_syn.add_argument("--preset", default="lu177_psma_617", choices=sorted(THERANOSTIC_PRESETS.keys()))
    p_syn.add_argument("--transit-h", type=float, default=24.0)
    p_syn.add_argument("--seed", type=int, default=11)
    p_syn.set_defaults(func=_cmd_synthesize)

    p_plc = sub.add_parser("plc-audit", help="Compile & formally verify IEC 61131-3 hot-cell safety interlocks")
    p_plc.add_argument("--steps", type=int, default=80)
    p_plc.add_argument(
        "--inject-fault",
        default="door_override",
        choices=("none", "door_override", "hvac_loss", "heater_runaway", "stack_spike", "estop"),
    )
    p_plc.set_defaults(func=_cmd_plc_audit)

    p_uq = sub.add_parser("uq", help="PET-to-RLT FIM calibration, Sobol UQ, and 8-point invariant audit")
    p_uq.add_argument("--samples", type=int, default=16)
    p_uq.add_argument("--seed", type=int, default=7)
    p_uq.set_defaults(func=_cmd_uq)

    p_demo = sub.add_parser("demo", help="Run full integrated discovery-to-GMP-hot-cell pipeline demo")
    p_demo.add_argument("--preset", default="ac225_psma_617", choices=sorted(THERANOSTIC_PRESETS.keys()))
    p_demo.add_argument("--seed", type=int, default=7)
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
