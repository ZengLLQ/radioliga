"""Unit tests for radioliga.calibration_uq (TRF/FIM calibration, Morris/Sobol UQ, and 8-point invariant audit)."""

from __future__ import annotations

from radioliga.calibration_uq import (
    calibrate_patient_pbpk_from_pet,
    run_sobol_and_morris_uq,
    run_system_invariant_audit,
)


def test_pet_to_rlt_bounded_trf_calibration_and_fim() -> None:
    cal = calibrate_patient_pbpk_from_pet("psma_617", "Lu-177", seed=7)
    assert cal.converged is True
    assert cal.rmse_pct_id < 0.25
    assert all(err < 25.0 for err in cal.relative_errors_pct)
    assert all(se > 0.0 for se in cal.std_errors_fim)
    assert cal.fim_condition_number > 1.0


def test_sobol_and_morris_global_sensitivity() -> None:
    uq = run_sobol_and_morris_uq("psma_617", "Lu-177", n_samples=10, seed=7)
    assert len(uq.parameter_names) == 4
    assert all(0.0 <= s <= 1.0 for s in uq.sobol_first_order)
    assert all(0.0 <= st <= 1.0 for st in uq.sobol_total_order)
    assert max(uq.sobol_total_order) > 0.20
    assert uq.ti_ci95[0] < uq.ti_mean < uq.ti_ci95[1]


def test_eight_point_system_invariant_audit_all_pass() -> None:
    audit = run_system_invariant_audit()
    assert audit.total_count == 8
    assert audit.passed_count == 8
    assert audit.all_passed is True
