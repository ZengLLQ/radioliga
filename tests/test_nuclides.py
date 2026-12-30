"""Unit and conservation-law tests for radioliga.nuclides."""

from __future__ import annotations

import math

import numpy as np
import pytest

from radioliga.nuclides import (
    NUCLIDE_LIBRARY,
    analyze_alpha_recoil,
    build_bateman_matrix,
    compute_lead_shielding,
    extract_decay_chain_members,
    simulate_ge68_ga68_generator,
    solve_bateman_chain,
)


def test_bateman_matrix_column_conservation() -> None:
    members = extract_decay_chain_members("Ac-225")
    assert len(members) == 8
    assert members[0] == "Ac-225"
    assert "Bi-209" in members
    l_mat = build_bateman_matrix(members)
    col_sums = np.sum(l_mat, axis=0)
    assert np.allclose(col_sums, 0.0, atol=1e-14)


def test_ac225_bateman_atom_conservation_and_secular_equilibrium() -> None:
    times_s = np.linspace(0.0, 20.0 * 86400.0, 81)
    sol = solve_bateman_chain("Ac-225", 1.0e7, times_s)
    assert sol.max_atom_conservation_error < 1e-11
    # After 24 h (>> Bi-213 t_1/2 = 45.6 min), Bi-213 activity should match Ac-225 secularly
    idx_24h = int(np.argmin(np.abs(times_s - 24.0 * 3600.0)))
    idx_bi = sol.members.index("Bi-213")
    ratio = sol.activities_bq[idx_24h, idx_bi] / sol.activities_bq[idx_24h, 0]
    assert 0.99 < ratio < 1.01
    # Cumulative decays of parent match analytic (N0 * (1 - exp(-lambda * T)))
    lam_ac = NUCLIDE_LIBRARY["Ac-225"].decay_constant_s
    n0 = 1.0e7 / lam_ac
    expected_parent_decays = n0 * (1.0 - math.exp(-lam_ac * times_s[-1]))
    assert math.isclose(sol.cumulative_decays[0], expected_parent_decays, rel_tol=1e-7)
    assert sol.total_energy_released_j > 0.0


def test_pb212_branched_decay_chain() -> None:
    times_s = np.linspace(0.0, 48.0 * 3600.0, 49)
    sol = solve_bateman_chain("Pb-212", 5.0e8, times_s)
    assert sol.max_atom_conservation_error < 1e-11
    assert "Tl-208" in sol.members and "Po-212" in sol.members and "Pb-208" in sol.members


def test_alpha_recoil_kinematics_exceeds_chelator_bond() -> None:
    reports = analyze_alpha_recoil("Ac-225", internalized_fraction=0.75)
    assert len(reports) >= 4
    first = reports[0]
    assert first.parent == "Ac-225" and first.daughter == "Fr-221"
    # 5.83 MeV * (4 / 221) ~ 105.5 keV
    assert 100.0 < first.recoil_energy_kev < 112.0
    assert first.bond_rupture_ratio > 5000.0
    assert first.chelator_escape_probability > 0.999
    # Surface-bound cells lose more recoiled daughters than internalized cells
    rep_surf = analyze_alpha_recoil("Ac-225", internalized_fraction=0.0)[0]
    rep_int = analyze_alpha_recoil("Ac-225", internalized_fraction=1.0)[0]
    assert rep_surf.cell_escape_probability > rep_int.cell_escape_probability


def test_ge68_ga68_generator_buildup_and_breakthrough() -> None:
    el_1h = simulate_ge68_ga68_generator(1850.0, hours_since_last_elution=1.0)
    el_8h = simulate_ge68_ga68_generator(1850.0, hours_since_last_elution=8.0)
    assert el_8h.eluted_ga68_mbq > el_1h.eluted_ga68_mbq
    assert el_8h.passes_pheur_breakthrough_limit is True
    assert el_8h.ge68_breakthrough_pct <= 0.001


def test_lead_shielding_monotonicity_and_validation() -> None:
    s0 = compute_lead_shielding("Lu-177", 7.4, lead_thickness_mm=0.0)
    s20 = compute_lead_shielding("Lu-177", 7.4, lead_thickness_mm=20.0)
    s50 = compute_lead_shielding("Lu-177", 7.4, lead_thickness_mm=50.0)
    assert s0.shielded_dose_rate_msv_h_at_1m > s20.shielded_dose_rate_msv_h_at_1m > s50.shielded_dose_rate_msv_h_at_1m
    assert s50.iaea_label_category in ("I-WHITE", "II-YELLOW")
    with pytest.raises(ValueError):
        solve_bateman_chain("Unknown-999", 1.0e6, np.array([0.0, 10.0]))
