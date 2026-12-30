"""Unit tests for radioliga.gmp_logistics (21 CFR Part 11 EBR, PAT PCA SPC, and ToC decay logistics)."""

from __future__ import annotations

import math

import numpy as np

from radioliga.gmp_logistics import (
    AuditRecordEntry,
    build_gmp_batch_record,
    extract_pat_feature_vector,
    fit_pat_pca_model,
    plan_toc_decay_logistics,
    score_pat_batch,
)
from radioliga.nuclides import NUCLIDE_LIBRARY
from radioliga.radiochemistry import default_recipe_for_preset, simulate_cassette_synthesis


def test_21cfr11_ebr_hash_chain_and_tamper_detection() -> None:
    batch = simulate_cassette_synthesis(default_recipe_for_preset("lu177_psma_617"), seed=7)
    ebr = build_gmp_batch_record(batch, batch_id="RL-TEST-001")
    ok, msg = ebr.verify_integrity()
    assert ok is True
    assert "VERIFIED" in msg
    assert len(ebr.merkle_root) == 64

    # Tamper directly with entry payload and verify cryptographic rejection
    orig = ebr._entries[2]
    tampered_payload = dict(orig.payload)
    tampered_payload["radio_hplc_rcp_pct"] = 99.999
    ebr._entries[2] = AuditRecordEntry(
        seq=orig.seq,
        timestamp_utc=orig.timestamp_utc,
        actor_id=orig.actor_id,
        event_type=orig.event_type,
        payload=tampered_payload,
        prev_hash=orig.prev_hash,
        entry_hash=orig.entry_hash,
    )
    ok_bad, msg_bad = ebr.verify_integrity()
    assert ok_bad is False
    assert "tamper" in msg_bad.lower()


def test_pat_pca_detects_anomalous_batch() -> None:
    recipe = default_recipe_for_preset("lu177_psma_617")
    golden = np.vstack(
        [extract_pat_feature_vector(simulate_cassette_synthesis(recipe, seed=50 + i)) for i in range(10)]
    )
    model = fit_pat_pca_model(golden, n_components=3)

    nom = extract_pat_feature_vector(simulate_cassette_synthesis(recipe, seed=99))
    nom_audit = score_pat_batch(model, nom)
    assert nom_audit.in_statistical_control is True

    anomalous = nom.copy()
    anomalous[3] -= 30.0  # major yield drop
    anomalous[4] -= 18.0  # major RCP drop
    bad_audit = score_pat_batch(model, anomalous)
    assert bad_audit.in_statistical_control is False
    assert bad_audit.t2_stat > model.t2_limit_99 or bad_audit.q_residual > model.q_limit_99


def test_toc_decay_logistics_exact_reversibility() -> None:
    plan_12 = plan_toc_decay_logistics("Lu-177", 7.4, patient_doses=4, transit_hours=12.0)
    plan_48 = plan_toc_decay_logistics("Lu-177", 7.4, patient_doses=4, transit_hours=48.0)
    assert plan_48.required_eos_activity_gbq > plan_12.required_eos_activity_gbq > plan_12.total_toc_activity_gbq

    lam_h = NUCLIDE_LIBRARY["Lu-177"].decay_constant_s * 3600.0
    back = plan_48.required_eos_activity_gbq * math.exp(-lam_h * 48.0)
    assert math.isclose(back, plan_48.total_toc_activity_gbq, rel_tol=1e-12)
