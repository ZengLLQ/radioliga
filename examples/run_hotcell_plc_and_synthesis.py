"""Example 3: Automated hot-cell cassette synthesis, Radio-HPLC QC, IEC 61131-3 PLC verification, and GMP EBR."""

from __future__ import annotations

import numpy as np

from radioliga.ascii_viz import render_chromatogram_ascii, render_plc_ladder_and_trace_ascii
from radioliga.gmp_logistics import (
    build_gmp_batch_record,
    extract_pat_feature_vector,
    fit_pat_pca_model,
    plan_toc_decay_logistics,
    score_pat_batch,
)
from radioliga.plc_control import run_hotcell_plc_simulation
from radioliga.radiochemistry import default_recipe_for_preset, simulate_cassette_synthesis


def main() -> None:
    recipe = default_recipe_for_preset("lu177_psma_617")
    batch = simulate_cassette_synthesis(recipe, seed=11)
    print(render_chromatogram_ascii(batch.chromatogram))
    print(
        f"\nBatch Release: {batch.qc_report.release_disposition} | "
        f"DC-RCY={batch.decay_corrected_rcy_pct:.1f}% | EoS={batch.product_vial_activity_gbq:.3f} GBq"
    )

    ebr = build_gmp_batch_record(batch, batch_id="RL-LU177-2026-042")
    ok, msg = ebr.verify_integrity()
    print(f"21 CFR Part 11 Electronic Batch Record: {msg} (valid={ok})")

    # Multivariate PAT PCA SPC model on 10 golden batches + anomalous batch check
    golden = np.vstack(
        [extract_pat_feature_vector(simulate_cassette_synthesis(recipe, seed=20 + i)) for i in range(10)]
    )
    pat_model = fit_pat_pca_model(golden, n_components=3)
    good_score = score_pat_batch(pat_model, extract_pat_feature_vector(batch))
    bad_vec = extract_pat_feature_vector(batch).copy()
    bad_vec[3] -= 28.0  # simulated SPE failure yield drop
    bad_vec[4] -= 15.0  # simulated RCP drop
    bad_score = score_pat_batch(pat_model, bad_vec)
    print(
        f"PAT PCA Audit -> Nominal batch in_control={good_score.in_statistical_control} "
        f"(T2={good_score.t2_stat:.2f}/{good_score.t2_limit_99:.2f}, "
        f"Q={good_score.q_residual:.2f}/{good_score.q_limit_99:.2f})"
    )
    print(
        f"PAT PCA Audit -> Faulted batch in_control={bad_score.in_statistical_control} "
        f"(T2={bad_score.t2_stat:.2f}/{bad_score.t2_limit_99:.2f}, "
        f"Q={bad_score.q_residual:.2f}/{bad_score.q_limit_99:.2f})"
    )

    toc = plan_toc_decay_logistics("Lu-177", dose_per_patient_toc_gbq=7.4, patient_doses=4, transit_hours=36.0)
    print(
        f"ToC Logistics (36 h transit, 4x 7.4 GBq): Req EoS={toc.required_eos_activity_gbq:.2f} GBq | "
        f"IAEA={toc.shielding.iaea_label_category} (TI={toc.shielding.transport_index:.3f})"
    )

    print()
    for fault in ("door_override", "hvac_loss", "heater_runaway", "stack_spike"):
        sim = run_hotcell_plc_simulation(steps=60, inject_fault=fault)
        print(
            f"PLC Fault Injection [{fault:14s}] -> violations={sim.safety_violations} | "
            f"door_unlocks={int(np.sum(sim.door_unlock_cmd))} | vent_trips={int(np.sum(sim.vent_valve_open))} | "
            f"stack_seals={int(np.sum(sim.stack_damper_sealed))}"
        )

    print("\n" + render_plc_ladder_and_trace_ascii(run_hotcell_plc_simulation(steps=80, inject_fault="door_override")))


if __name__ == "__main__":
    main()
