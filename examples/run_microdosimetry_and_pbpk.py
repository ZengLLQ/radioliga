"""Example 2: Alpha vs Beta vs Auger 3D spheroid microdosimetry and theranostic PET-to-RLT PBPK."""

from __future__ import annotations

from radioliga.ascii_viz import render_pbpk_organ_dosimetry_ascii, render_spheroid_heatmap_ascii
from radioliga.conjugates import CONJUGATE_PRESETS
from radioliga.microdosimetry import compute_cellular_mird_s_values, simulate_spheroid_microdosimetry
from radioliga.pbpk import PatientPhysiology, extrapolate_pet_to_rlt, simulate_theranostic_pbpk


def main() -> None:
    print("=== Cellular MIRD S-Values & 3D Spheroid Cross-Fire Comparison (R=250 um) ===")
    for nuc, act_cell in [("Ac-225", 220.0), ("Lu-177", 2.5e4), ("Y-90", 1.8e4), ("Tb-161", 2.5e4)]:
        mird = compute_cellular_mird_s_values(nuc)
        sph = simulate_spheroid_microdosimetry(
            nuc, spheroid_radius_um=250.0, mean_cumulated_activity_bq_s_per_cell=act_cell
        )
        print(
            f"  {nuc:6s}: S(N<-N)={mird.s_n_from_n:.2e} | RBE={mird.rbe_estimated:.2f} | "
            f"MeanD={sph.mean_dose_gy:6.2f} Gy | Center/Rim={sph.center_to_rim_dose_ratio:.2f} | "
            f"Cross-fire={sph.crossfire_fraction * 100.0:5.1f}% | TCP={sph.tumor_control_probability:.3f}"
        )

    sph_lu = simulate_spheroid_microdosimetry(
        "Lu-177", spheroid_radius_um=250.0, mean_cumulated_activity_bq_s_per_cell=2.5e4
    )
    print("\n" + render_spheroid_heatmap_ascii(sph_lu))

    print("\n=== Diagnostic 68Ga-PSMA-617 PET Extrapolation to 177Lu and 225Ac Therapy ===")
    phys = PatientPhysiology(tumor_bmax_nm=450.0, lysine_arginine_block_fraction=0.35)
    pet = simulate_theranostic_pbpk(
        CONJUGATE_PRESETS["psma_617"], "Ga-68", 0.185, physiology=phys, preset_name="ga68_pet"
    )
    lu_rlt = extrapolate_pet_to_rlt(pet, therapy_nuclide="Lu-177", therapy_activity_gbq=7.4, physiology=phys)
    ac_rlt = extrapolate_pet_to_rlt(pet, therapy_nuclide="Ac-225", therapy_activity_gbq=0.008, physiology=phys)

    print(render_pbpk_organ_dosimetry_ascii(lu_rlt))
    print("\n" + render_pbpk_organ_dosimetry_ascii(ac_rlt))


if __name__ == "__main__":
    main()
