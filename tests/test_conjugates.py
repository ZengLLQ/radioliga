"""Unit tests for radioliga.conjugates molecular graphs, QSAR, cellular uptake, and NSGA-II."""

from __future__ import annotations

from radioliga.conjugates import (
    CONJUGATE_PRESETS,
    compute_descriptors,
    morgan_fingerprint,
    optimize_radioligand_nsga2,
    parse_smiles_graph,
    predict_conjugate_qsar,
    simulate_cellular_uptake,
    tanimoto_similarity,
)


def test_smiles_parser_and_descriptors_for_benzene_and_psma() -> None:
    benz = parse_smiles_graph("c1ccccc1")
    assert len(benz.atoms) == 6
    assert len(benz.bonds) == 6
    desc_b = compute_descriptors(benz, net_charge_74=0.0)
    assert desc_b.ring_count == 1
    assert desc_b.aromatic_atoms == 6
    assert 76.0 < desc_b.molecular_weight_da < 80.0

    psma_graph = parse_smiles_graph(CONJUGATE_PRESETS["psma_617"].full_smiles)
    desc_p = compute_descriptors(psma_graph, net_charge_74=-3.0)
    assert desc_p.ring_count >= 3
    assert desc_p.logd_74 < desc_p.logp


def test_morgan_fingerprint_and_tanimoto_metrics() -> None:
    g1 = parse_smiles_graph(CONJUGATE_PRESETS["psma_617"].full_smiles)
    g2 = parse_smiles_graph(CONJUGATE_PRESETS["psma_eb_01"].full_smiles)
    g3 = parse_smiles_graph(CONJUGATE_PRESETS["fapi_46"].full_smiles)
    fp1 = morgan_fingerprint(g1)
    fp2 = morgan_fingerprint(g2)
    fp3 = morgan_fingerprint(g3)
    assert tanimoto_similarity(fp1, fp1) == 1.0
    # PSMA-EB-01 shares pharmacophore+linker with PSMA-617 -> higher similarity than FAPI-46
    assert tanimoto_similarity(fp1, fp2) > tanimoto_similarity(fp1, fp3)


def test_albumin_binder_reduces_unbound_fraction_and_megalin() -> None:
    q_std = predict_conjugate_qsar(CONJUGATE_PRESETS["psma_617"])
    q_eb = predict_conjugate_qsar(CONJUGATE_PRESETS["psma_eb_01"])
    assert q_eb.plasma_unbound_fraction < q_std.plasma_unbound_fraction
    assert q_eb.renal_megalin_uptake_index < q_std.renal_megalin_uptake_index


def test_cellular_uptake_cold_mass_competition_penalty() -> None:
    psma = CONJUGATE_PRESETS["psma_617"]
    high_am = simulate_cellular_uptake(psma, ligand_conc_nm=2.0, cold_competitor_nm=0.0)
    low_am = simulate_cellular_uptake(psma, ligand_conc_nm=2.0, cold_competitor_nm=80.0)
    assert high_am.specific_activity_penalty_factor == 1.0
    assert low_am.specific_activity_penalty_factor < 0.75
    assert high_am.total_cell_uptake_pct[-1] > low_am.total_cell_uptake_pct[-1]
    assert 0.0 < high_am.internalized_fraction_at_4h <= 1.0


def test_nsga2_multi_objective_pareto_optimization() -> None:
    cands = optimize_radioligand_nsga2("psma_617", generations=6, pop_size=12, seed=7)
    assert len(cands) >= 3
    assert cands[0].pareto_rank == 0
    # Determinism check
    cands_repeat = optimize_radioligand_nsga2("psma_617", generations=6, pop_size=12, seed=7)
    assert [c.objectives for c in cands] == [c.objectives for c in cands_repeat]
