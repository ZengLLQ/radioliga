"""Example 4: PET-to-RLT Fisher Information calibration, NSGA-II conjugate design, Sobol UQ, and 8-point audit."""

from __future__ import annotations

from radioliga.ascii_viz import render_invariant_audit_ascii, render_sobol_tornado_ascii
from radioliga.calibration_uq import (
    calibrate_patient_pbpk_from_pet,
    run_sobol_and_morris_uq,
    run_system_invariant_audit,
)
from radioliga.conjugates import optimize_radioligand_nsga2


def main() -> None:
    print("=== NSGA-II Multi-Objective Radioligand Optimization (PSMA Scaffold) ===")
    pareto = optimize_radioligand_nsga2("psma_617", generations=8, pop_size=14, seed=7)
    for c in pareto[:5]:
        print(
            f"  Rank {c.pareto_rank}: {c.design.chelator:8s} + {c.design.albumin_binder:10s} "
            f"(q={c.design.net_charge_74:+.0f}) -> Kd={c.qsar.predicted_kd_nm:.2f} nM | "
            f"Megalin={c.qsar.renal_megalin_uptake_index:.2f} | T/K={c.qsar.tumor_to_kidney_qsar_index:.2f}"
        )

    print("\n=== Patient PBPK Calibration (Bounded TRF + Fisher Information Matrix) ===")
    cal = calibrate_patient_pbpk_from_pet("psma_617", "Lu-177", seed=7)
    for name, tr, est, se, err in zip(
        cal.parameter_names, cal.true_values, cal.estimated_values, cal.std_errors_fim, cal.relative_errors_pct
    ):
        print(f"  {name:16s}: true={tr:7.3f} | est={est:7.3f} +/- {se:6.3f} (err={err:4.1f}%)")
    print(f"  RMSE={cal.rmse_pct_id:.4f} %ID | FIM cond={cal.fim_condition_number:.2e}")

    print()
    uq = run_sobol_and_morris_uq("psma_617", "Lu-177", n_samples=16, seed=7)
    print(render_sobol_tornado_ascii(uq))

    print()
    audit = run_system_invariant_audit()
    print(render_invariant_audit_ascii(audit))


if __name__ == "__main__":
    main()
