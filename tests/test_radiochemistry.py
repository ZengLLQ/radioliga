"""Unit tests for radioliga.radiochemistry automated cassette synthesis and QC release."""

from __future__ import annotations

from radioliga.radiochemistry import (
    default_recipe_for_preset,
    evaluate_qc_release,
    simulate_cassette_synthesis,
    simulate_radio_hplc_and_tlc,
)


def test_lu177_and_macropa_cassette_synthesis_pass_qc() -> None:
    rec_lu = default_recipe_for_preset("lu177_psma_617")
    assert rec_lu.reactor_setpoint_c == 95.0
    b_lu = simulate_cassette_synthesis(rec_lu, seed=11)
    assert b_lu.decay_corrected_rcy_pct >= b_lu.non_decay_corrected_rcy_pct > 75.0
    assert b_lu.qc_report.all_passed is True
    assert b_lu.qc_report.release_disposition == "APPROVED_FOR_CLINICAL_RELEASE"

    rec_mac = default_recipe_for_preset("ac225_macropa_psma")
    assert rec_mac.reactor_setpoint_c == 35.0
    b_mac = simulate_cassette_synthesis(rec_mac, seed=11)
    assert b_mac.qc_report.all_passed is True


def test_spe_purification_improves_hplc_rcp_and_oos_quarantine() -> None:
    crude = simulate_radio_hplc_and_tlc(0.84, 0.14, 0.02, product_activity_gbq=5.0, spe_purified=False, seed=3)
    purified = simulate_radio_hplc_and_tlc(0.84, 0.14, 0.02, product_activity_gbq=5.0, spe_purified=True, seed=3)
    assert purified.integrated_rcp_pct > crude.integrated_rcp_pct
    assert purified.integrated_free_metal_pct < crude.integrated_free_metal_pct

    # Trigger deliberate OOS quarantine on failed filter bubble point & low RCP
    qc_fail = evaluate_qc_release(
        chromatogram=crude,
        final_ph=5.5,
        residual_ethanol_pct=5.0,
        filter_bubble_point_bar=2.10,
        endotoxin_eu_ml=0.5,
        molar_activity_gbq_per_umol=30.0,
    )
    assert qc_fail.all_passed is False
    assert qc_fail.release_disposition == "QUARANTINED_OOS_INVESTIGATION"
    assert "filter_bubble_point_bar" in qc_fail.failed_specs
    assert "radio_hplc_rcp_pct" in qc_fail.failed_specs
