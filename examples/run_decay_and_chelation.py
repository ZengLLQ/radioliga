"""Example 1: Ac-225 Bateman decay chain, alpha-recoil escape, Ge-68/Ga-68 generator, and DOTA vs MACROPA chelation."""

from __future__ import annotations

import numpy as np

from radioliga.ascii_viz import render_bateman_ascii, render_ph_speciation_ascii
from radioliga.chelators import scan_ph_speciation_curve, simulate_radiolabeling_kinetics
from radioliga.nuclides import (
    analyze_alpha_recoil,
    compute_lead_shielding,
    simulate_ge68_ga68_generator,
    solve_bateman_chain,
)


def main() -> None:
    times_s = np.linspace(0.0, 240.0 * 3600.0, 81)
    bateman = solve_bateman_chain("Ac-225", 1.0e7, times_s)
    print(render_bateman_ascii(bateman))

    print("\n--- Alpha-Recoil Bond-Rupture Escape Kinematics (Ac-225) ---")
    for rep in analyze_alpha_recoil("Ac-225", internalized_fraction=0.80):
        print(
            f"  {rep.parent} -> {rep.daughter}: E_recoil={rep.recoil_energy_kev:.1f} keV "
            f"(ratio={rep.bond_rupture_ratio:.0f}x bond), LSS={rep.lss_range_nm:.1f} nm, "
            f"cell escape={rep.cell_escape_probability * 100.0:.1f}%"
        )

    gen = simulate_ge68_ga68_generator(ge68_activity_mbq=1850.0, hours_since_last_elution=4.0)
    print(
        f"\n--- 68Ge/68Ga Generator Elution (4 h buildup) ---\n"
        f"  Eluted Ga-68: {gen.eluted_ga68_mbq:.1f} MBq | 68Ge breakthrough: {gen.ge68_breakthrough_pct:.5f}% "
        f"(Ph. Eur. pass={gen.passes_pheur_breakthrough_limit})"
    )

    curve_macropa = scan_ph_speciation_curve("MACROPA", "Ac-225", np.linspace(2.0, 9.0, 12))
    print("\n" + render_ph_speciation_ascii(curve_macropa))

    for chel, temp_c in [("DOTA", 25.0), ("DOTA", 95.0), ("MACROPA", 25.0)]:
        lab = simulate_radiolabeling_kinetics(
            chelator_name=chel,
            nuclide_symbol="Ac-225",
            temperature_c=temp_c,
            ph=5.5,
            reaction_time_min=15.0,
            activity_gbq=0.015,
            precursor_nmol=80.0,
        )
        print(
            f"  {chel:8s} @ {temp_c:4.1f} C -> RCC={lab.final_rcc * 100.0:6.2f}% | "
            f"7d serum intact={lab.serum_intact_7d * 100.0:5.2f}%"
        )

    shield = compute_lead_shielding("Pb-212", activity_gbq=0.5, lead_thickness_mm=50.0)
    print(
        f"\nPb-212 (500 MBq, 50 mm Pb): {shield.unshielded_dose_rate_msv_h_at_1m:.3f} -> "
        f"{shield.shielded_dose_rate_msv_h_at_1m:.4f} mSv/h @ 1m (IAEA {shield.iaea_label_category})"
    )


if __name__ == "__main__":
    main()
