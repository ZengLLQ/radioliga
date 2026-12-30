"""Unit and physiological-conservation tests for radioliga.pbpk."""

from __future__ import annotations

from radioliga.conjugates import CONJUGATE_PRESETS
from radioliga.pbpk import (
    PatientPhysiology,
    extrapolate_pet_to_rlt,
    simulate_theranostic_pbpk,
)


def test_pbpk_exact_mass_conservation_and_positive_doses() -> None:
    res = simulate_theranostic_pbpk(CONJUGATE_PRESETS["psma_617"], "Lu-177", 7.4)
    assert res.mass_conservation_max_error < 1e-4
    assert res.organ_dosimetry["tumor"].total_absorbed_dose_gy > 0.0
    assert res.organ_dosimetry["kidney_cortex"].bed_gy > 0.0
    assert res.max_tolerated_activity_gbq > 0.0
    assert res.dose_limiting_organ in ("kidney_cortex", "red_marrow", "salivary")


def test_lysine_arginine_block_reduces_renal_bed() -> None:
    no_block = simulate_theranostic_pbpk(
        CONJUGATE_PRESETS["dotatate"],
        "Lu-177",
        7.4,
        physiology=PatientPhysiology(lysine_arginine_block_fraction=0.0),
    )
    with_block = simulate_theranostic_pbpk(
        CONJUGATE_PRESETS["dotatate"],
        "Lu-177",
        7.4,
        physiology=PatientPhysiology(lysine_arginine_block_fraction=0.50),
    )
    assert with_block.organ_dosimetry["kidney_cortex"].bed_gy < no_block.organ_dosimetry["kidney_cortex"].bed_gy
    assert with_block.tumor_to_kidney_bed_ratio > no_block.tumor_to_kidney_bed_ratio


def test_ac225_daughter_recoil_contributes_renal_dose() -> None:
    ac = simulate_theranostic_pbpk(CONJUGATE_PRESETS["psma_617"], "Ac-225", 0.008)
    lu = simulate_theranostic_pbpk(CONJUGATE_PRESETS["psma_617"], "Lu-177", 7.4)
    assert ac.organ_dosimetry["kidney_cortex"].daughter_recoil_dose_gy > 0.0
    assert lu.organ_dosimetry["kidney_cortex"].daughter_recoil_dose_gy == 0.0
    assert ac.mass_conservation_max_error < 1e-4


def test_pet_to_rlt_extrapolation() -> None:
    phys = PatientPhysiology(tumor_bmax_nm=500.0)
    pet = simulate_theranostic_pbpk(CONJUGATE_PRESETS["psma_617"], "Ga-68", 0.185, physiology=phys)
    rlt = extrapolate_pet_to_rlt(pet, therapy_nuclide="Lu-177", therapy_activity_gbq=7.4, physiology=phys)
    assert rlt.nuclide == "Lu-177"
    assert rlt.conjugate_name == "psma_617"
    assert rlt.organ_dosimetry["tumor"].total_absorbed_dose_gy > pet.organ_dosimetry["tumor"].total_absorbed_dose_gy
