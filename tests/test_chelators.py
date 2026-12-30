"""Unit and thermodynamic mass-balance tests for radioliga.chelators."""

from __future__ import annotations

import numpy as np
import pytest

from radioliga.chelators import (
    scan_ph_speciation_curve,
    simulate_radiolabeling_kinetics,
    solve_aqueous_speciation,
)


def test_speciation_mass_balance_precision_and_fractions() -> None:
    res = solve_aqueous_speciation(
        "DOTA",
        "Lu-177",
        ph=4.5,
        total_metal_m=1.0e-6,
        total_ligand_m=1.0e-5,
        competitor_metals_m={"Zn": 2.0e-6, "Ca": 1.0e-4},
    )
    assert res.mass_balance_residual < 1e-11
    frac_sum = res.complexed_fraction + res.hydrolyzed_fraction + res.free_aqua_fraction
    assert abs(frac_sum - 1.0) < 1e-10
    assert res.complexed_fraction > 0.99
    assert res.pm_value > 12.0


def test_macropa_vs_dota_room_temperature_ac225_selectivity() -> None:
    # MACROPA labels Ac-225 rapidly at 25 C whereas DOTA requires ~95 C heating
    macropa_rt = simulate_radiolabeling_kinetics(
        "MACROPA", "Ac-225", temperature_c=25.0, ph=5.5, reaction_time_min=15.0, activity_gbq=0.01, precursor_nmol=80.0
    )
    dota_rt = simulate_radiolabeling_kinetics(
        "DOTA", "Ac-225", temperature_c=25.0, ph=5.5, reaction_time_min=15.0, activity_gbq=0.01, precursor_nmol=80.0
    )
    dota_hot = simulate_radiolabeling_kinetics(
        "DOTA", "Ac-225", temperature_c=95.0, ph=5.5, reaction_time_min=20.0, activity_gbq=0.01, precursor_nmol=80.0
    )
    assert macropa_rt.final_rcc > 0.95
    assert macropa_rt.final_rcc > dota_rt.final_rcc + 0.5
    assert dota_hot.final_rcc > 0.95


def test_macrocyclic_vs_acyclic_serum_stability() -> None:
    dota_lu = simulate_radiolabeling_kinetics("DOTA", "Lu-177", temperature_c=95.0, ph=4.5)
    dtpa_lu = simulate_radiolabeling_kinetics("DTPA", "Lu-177", temperature_c=37.0, ph=5.0)
    assert dota_lu.serum_intact_7d > 0.95
    assert dota_lu.serum_intact_7d > dtpa_lu.serum_intact_7d


def test_ascorbate_scavenger_improves_radiolysis_shelf_life() -> None:
    no_scav = simulate_radiolabeling_kinetics(
        "DOTA", "Lu-177", temperature_c=95.0, ph=4.5, activity_gbq=25.0, scavenger_ascorbate_mg_ml=0.0
    )
    with_scav = simulate_radiolabeling_kinetics(
        "DOTA", "Lu-177", temperature_c=95.0, ph=4.5, activity_gbq=25.0, scavenger_ascorbate_mg_ml=25.0
    )
    assert with_scav.radiolysis_rcp_24h > no_scav.radiolysis_rcp_24h
    assert with_scav.rcp_shelf_life_h >= no_scav.rcp_shelf_life_h


def test_ph_titration_curve_and_invalid_inputs() -> None:
    curve = scan_ph_speciation_curve("NOTA", "Ga-68", np.linspace(1.5, 9.5, 9))
    assert len(curve) == 9
    assert all(r.mass_balance_residual < 1e-10 for r in curve)
    with pytest.raises(ValueError):
        solve_aqueous_speciation("UNKNOWN", "Lu-177", ph=4.5)
