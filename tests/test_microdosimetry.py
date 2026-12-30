"""Unit and physics-conservation tests for radioliga.microdosimetry."""

from __future__ import annotations

import numpy as np

from radioliga.microdosimetry import (
    alpha_csda_range_um,
    alpha_stopping_power_kev_um,
    compute_cellular_mird_s_values,
    electron_csda_range_um,
    fermi_beta_spectrum,
    simulate_spheroid_microdosimetry,
    verify_kernel_energy_conservation,
)


def test_alpha_stopping_power_bragg_peak_and_csda_range() -> None:
    s_bragg = alpha_stopping_power_kev_um(0.75)
    s_high = alpha_stopping_power_kev_um(5.83)
    assert s_bragg > s_high > 50.0
    r_ac = alpha_csda_range_um(5.83)
    r_po = alpha_csda_range_um(8.38)
    # ICRU-49 ranges in water: ~48 um for 5.83 MeV, ~83 um for 8.38 MeV
    assert 35.0 < r_ac < 65.0
    assert r_po > r_ac


def test_fermi_beta_spectrum_normalization_and_electron_range() -> None:
    e_grid, pdf = fermi_beta_spectrum(0.498, atomic_number_daughter=72)
    area = float(np.trapezoid(pdf, e_grid))
    assert abs(area - 1.0) < 1e-3
    assert electron_csda_range_um(0.005) < 2.0 < electron_csda_range_um(0.50) < electron_csda_range_um(2.28)


def test_radial_dose_point_kernel_energy_conservation() -> None:
    for nuc in ("Lu-177", "Y-90", "Ac-225", "Tb-161"):
        exp_mev, int_mev, rel_err = verify_kernel_energy_conservation(nuc)
        assert exp_mev > 0.0 and int_mev > 0.0
        assert rel_err < 0.02


def test_cellular_mird_geometric_monotonicity_and_rbe() -> None:
    m_ac = compute_cellular_mird_s_values("Ac-225")
    m_lu = compute_cellular_mird_s_values("Lu-177")
    m_tb = compute_cellular_mird_s_values("Tb-161")
    for m in (m_ac, m_lu, m_tb):
        assert m.s_n_from_n >= m.s_n_from_cy >= m.s_n_from_cs > 0.0
    assert m_ac.rbe_estimated > 3.5
    assert m_lu.rbe_estimated < 1.5
    # Tb-161 has much higher nuclear Auger self-dose than Lu-177
    assert m_tb.s_n_from_n > m_lu.s_n_from_n


def test_spheroid_crossfire_penetration_y90_vs_ac225() -> None:
    sph_y90 = simulate_spheroid_microdosimetry("Y-90", spheroid_radius_um=250.0, thiele_modulus=4.0)
    sph_ac = simulate_spheroid_microdosimetry(
        "Ac-225", spheroid_radius_um=250.0, mean_cumulated_activity_bq_s_per_cell=200.0, thiele_modulus=4.0
    )
    # High-energy Y-90 beta penetrates deeply into poorly perfused spheroid center via cross-fire
    assert sph_y90.center_to_rim_dose_ratio > sph_ac.center_to_rim_dose_ratio
    assert sph_y90.crossfire_fraction > 0.70
    assert 0.0 <= sph_y90.tumor_control_probability <= 1.0
    assert 0.0 <= sph_ac.tumor_control_probability <= 1.0
