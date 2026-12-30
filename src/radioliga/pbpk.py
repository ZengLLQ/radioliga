"""Theranostic 10-compartment TMDD-PBPK, alpha-recoil daughter redistribution, MIRD organ BED, and MTD optimization.

Implements:
- Whole-body physiological 10-compartment Target-Mediated Drug Disposition (TMDD) PBPK model
  tailored to targeted radioligands (plasma, tumor interstitial/bound/internalized, kidney cortex
  with megalin reabsorption + L-lysine/L-arginine nephroprotection, salivary glands, red marrow,
  liver, spleen, GI tract, rest-of-body, and urinary excretion).
- Coupled parent + recoiled daughter radioactive transport (explicitly tracking unchelated
  213Bi redistribution to renal cortex following 225Ac alpha recoil).
- Organ-level MIRD self + cross-organ gamma dosimetry, RBE-weighted dose, Lea-Catcheside BED,
  clinical Maximum Tolerated Activity (MTD) window optimization, and diagnostic 68Ga PET SUV
  extrapolation to therapeutic 177Lu / 225Ac dosing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from radioliga.conjugates import CONJUGATE_PRESETS, RadioligandDesign, predict_conjugate_qsar
from radioliga.microdosimetry import compute_cellular_mird_s_values
from radioliga.nuclides import MEV_TO_JOULE, NUCLIDE_LIBRARY, analyze_alpha_recoil

ORGAN_NAMES: Tuple[str, ...] = (
    "tumor",
    "kidney_cortex",
    "salivary",
    "red_marrow",
    "liver",
    "spleen",
    "gi",
    "rest",
)

# Reference adult 70 kg physiological organ masses (kg) and LQ alpha/beta ratios (Gy)
ORGAN_MASS_KG: Dict[str, float] = {
    "tumor": 0.050,          # 50 g index metastatic tumor burden
    "kidney_cortex": 0.310,  # paired kidneys
    "salivary": 0.085,       # parotid + submandibular glands
    "red_marrow": 1.170,     # active hematopoietic marrow
    "liver": 1.800,
    "spleen": 0.150,
    "gi": 1.200,
    "rest": 62.000,
}

ORGAN_ALPHA_BETA_GY: Dict[str, float] = {
    "tumor": 10.0,
    "kidney_cortex": 2.6,
    "salivary": 3.0,
    "red_marrow": 10.0,
    "liver": 2.5,
    "spleen": 3.0,
    "gi": 5.0,
    "rest": 3.0,
}

ORGAN_REPAIR_RATE_H: Dict[str, float] = {
    "tumor": 0.46,
    "kidney_cortex": 0.25,
    "salivary": 0.35,
    "red_marrow": 0.60,
    "liver": 0.28,
    "spleen": 0.40,
    "gi": 0.45,
    "rest": 0.30,
}

# Clinical organ absorbed/BED safety ceilings (Gy or Sv_RBE equivalent)
ORGAN_DOSE_LIMITS_GY: Dict[str, float] = {
    "kidney_cortex": 28.0,  # BED limit for nephrotoxicity (conservative single/cumulative benchmark)
    "red_marrow": 2.0,      # Hematologic toxicity ceiling
    "salivary": 20.0,       # Xerostomia ceiling (critical for 225Ac-PSMA)
}


@dataclass(frozen=True)
class PatientPhysiology:
    """Patient-specific physiology and receptor expression parameters for theranostic PBPK."""

    body_weight_kg: float = 70.0
    plasma_volume_l: float = 3.1
    gfr_l_per_h: float = 6.2
    tumor_mass_kg: float = 0.050
    tumor_bmax_nm: float = 420.0
    salivary_bmax_nm: float = 65.0
    kidney_megalin_reabsorption: float = 0.14
    lysine_arginine_block_fraction: float = 0.0
    marrow_perfusion_l_per_h: float = 3.5


@dataclass(frozen=True)
class TheranosticPreset:
    """Paired radioligand + radionuclide + clinical activity regimen."""

    name: str
    conjugate_preset: str
    nuclide: str
    injected_activity_gbq: float
    molar_activity_gbq_per_umol: float
    lysine_block: float
    description: str


def build_theranostic_presets() -> Dict[str, TheranosticPreset]:
    """Return benchmark clinical theranostic regimens (177Lu, 225Ac, 161Tb, 68Ga)."""
    presets = [
        TheranosticPreset(
            name="lu177_psma_617",
            conjugate_preset="psma_617",
            nuclide="Lu-177",
            injected_activity_gbq=7.4,
            molar_activity_gbq_per_umol=55.0,
            lysine_block=0.0,
            description="Standard 7.4 GBq [177Lu]Lu-PSMA-617 mCRPC beta-therapy cycle",
        ),
        TheranosticPreset(
            name="ac225_psma_617",
            conjugate_preset="psma_617",
            nuclide="Ac-225",
            injected_activity_gbq=0.008,  # 8 MBq standard Ac-225 clinical cycle
            molar_activity_gbq_per_umol=1.8,
            lysine_block=0.25,
            description="8 MBq [225Ac]Ac-PSMA-617 targeted alpha-therapy cycle with recoil tracking",
        ),
        TheranosticPreset(
            name="ac225_macropa_psma",
            conjugate_preset="macropa_psma",
            nuclide="Ac-225",
            injected_activity_gbq=0.008,
            molar_activity_gbq_per_umol=2.2,
            lysine_block=0.35,
            description="8 MBq [225Ac]Ac-MACROPA-PSMA albumin-modulated alpha-therapy cycle",
        ),
        TheranosticPreset(
            name="lu177_dotatate",
            conjugate_preset="dotatate",
            nuclide="Lu-177",
            injected_activity_gbq=7.4,
            molar_activity_gbq_per_umol=48.0,
            lysine_block=0.45,
            description="7.4 GBq [177Lu]Lu-DOTATATE NET therapy with L-lysine/L-arginine nephroprotection",
        ),
        TheranosticPreset(
            name="tb161_psma_eb",
            conjugate_preset="psma_eb_01",
            nuclide="Tb-161",
            injected_activity_gbq=5.5,
            molar_activity_gbq_per_umol=42.0,
            lysine_block=0.30,
            description="5.5 GBq [161Tb]Tb-PSMA-EB albumin-extended Auger+beta cycle",
        ),
        TheranosticPreset(
            name="ga68_psma_617",
            conjugate_preset="psma_617",
            nuclide="Ga-68",
            injected_activity_gbq=0.185,
            molar_activity_gbq_per_umol=35.0,
            lysine_block=0.0,
            description="185 MBq [68Ga]Ga-PSMA-617 diagnostic PET staging scan",
        ),
    ]
    return {p.name: p for p in presets}


THERANOSTIC_PRESETS: Dict[str, TheranosticPreset] = build_theranostic_presets()


@dataclass(frozen=True)
class OrganDosimetrySummary:
    """Absorbed dose, RBE-weighted dose, BED, and TIAC for a single organ."""

    organ: str
    mass_kg: float
    tiac_h: float
    parent_dose_gy: float
    daughter_recoil_dose_gy: float
    total_absorbed_dose_gy: float
    rbe_equivalent_dose_sv: float
    bed_gy: float
    dose_per_gbq_gy: float
    lea_catcheside_g: float


@dataclass(frozen=True)
class PbpkSimulationResult:
    """Full 10-compartment theranostic PBPK trajectory, organ dosimetry, MTD window, and conservation check."""

    preset_name: str
    nuclide: str
    conjugate_name: str
    injected_activity_gbq: float
    times_h: NDArray[np.float64]
    plasma_activity_pct_id: NDArray[np.float64]
    organ_activity_pct_id: Dict[str, NDArray[np.float64]]
    daughter_kidney_pct_id: NDArray[np.float64]
    urine_cumulative_pct_id: NDArray[np.float64]
    organ_dosimetry: Dict[str, OrganDosimetrySummary]
    tumor_to_kidney_bed_ratio: float
    tumor_to_marrow_dose_ratio: float
    max_tolerated_activity_gbq: float
    dose_limiting_organ: str
    mass_conservation_max_error: float


def _organ_cross_gamma_fraction(source: str, target: str) -> float:
    """Approximate MIRD gamma photon cross-organ absorbed fraction phi(target <- source)."""
    if source == target:
        return 0.085
    adjacent_pairs = {
        ("liver", "kidney_cortex"),
        ("kidney_cortex", "liver"),
        ("spleen", "kidney_cortex"),
        ("kidney_cortex", "spleen"),
        ("gi", "kidney_cortex"),
        ("kidney_cortex", "gi"),
        ("rest", "red_marrow"),
        ("liver", "gi"),
        ("gi", "liver"),
    }
    if (source, target) in adjacent_pairs:
        return 0.018
    return 0.004


def simulate_theranostic_pbpk(
    design: RadioligandDesign,
    nuclide_symbol: str,
    injected_activity_gbq: float,
    molar_activity_gbq_per_umol: float = 50.0,
    physiology: PatientPhysiology | None = None,
    duration_h: float = 240.0,
    preset_name: str = "custom",
) -> PbpkSimulationResult:
    """Simulate coupled parent radioligand + recoiled daughter TMDD-PBPK and MIRD organ dosimetry.

    State vector (15 coupled ODE states, all tracked in fraction of injected radioligand atoms
    so that exact total-atom conservation ``sum(active_parent + decayed_sink) == 1.0`` holds):
        0:  Plasma parent (vascular)
        1:  Tumor interstitial free parent
        2:  Tumor receptor-bound parent
        3:  Tumor internalized parent
        4:  Kidney cortex retained parent (megalin-mediated)
        5:  Salivary gland bound/retained parent
        6:  Red marrow vascular + interstitial parent
        7:  Liver parent
        8:  Spleen parent
        9:  GI tract parent
        10: Rest of body parent
        11: Urinary excreted parent (alive)
        12: Decayed parent atom sink (for exact atom-balance audit)
        13: Recoiled free daughter in systemic plasma (active Bi-213/Fr-221 proxy for alpha chains)
        14: Recoiled daughter accumulated in kidney cortex
    """
    if injected_activity_gbq <= 0.0 or molar_activity_gbq_per_umol <= 0.0 or duration_h <= 0.0:
        raise ValueError("injected_activity_gbq, molar_activity_gbq_per_umol, and duration_h must be positive")
    if nuclide_symbol not in NUCLIDE_LIBRARY:
        raise ValueError(f"Unknown nuclide: {nuclide_symbol}")

    phys = physiology if physiology is not None else PatientPhysiology()
    nuc = NUCLIDE_LIBRARY[nuclide_symbol]
    qsar = predict_conjugate_qsar(design)
    mird_cell = compute_cellular_mird_s_values(nuclide_symbol)
    recoil_reports = analyze_alpha_recoil(nuclide_symbol, internalized_fraction=0.75)

    lam_parent_h = nuc.decay_constant_s * 3600.0
    has_recoil_chain = len(recoil_reports) > 0
    # Effective daughter decay constant (Bi-213 t_1/2 = 45.6 min for Ac-225; Bi-212 60.6 min for Pb-212)
    if nuclide_symbol == "Ac-225":
        lam_daughter_h = NUCLIDE_LIBRARY["Bi-213"].decay_constant_s * 3600.0
        f_recoil_escape = float(np.mean([r.cell_escape_probability for r in recoil_reports]))
    elif nuclide_symbol == "Pb-212":
        lam_daughter_h = NUCLIDE_LIBRARY["Bi-212"].decay_constant_s * 3600.0
        f_recoil_escape = 0.36
    else:
        lam_daughter_h = 1.0
        f_recoil_escape = 0.0

    # Total injected ligand moles (nmol) determine receptor saturation in TMDD
    total_ligand_nmol = (injected_activity_gbq / molar_activity_gbq_per_umol) * 1000.0
    v_plasma = phys.plasma_volume_l
    v_tumor = max(phys.tumor_mass_kg, 0.005)  # L (~kg)
    v_sal = ORGAN_MASS_KG["salivary"]
    fu = qsar.plasma_unbound_fraction

    # Clearance & tissue exchange rate constants (h^-1) scaled by fu, QSAR megalin, and hepatic fraction
    cl_renal_h = phys.gfr_l_per_h * fu * (1.0 - 0.5 * qsar.hepatobiliary_fraction)
    k_filt = cl_renal_h / v_plasma
    megalin_eff = (
        phys.kidney_megalin_reabsorption
        * qsar.renal_megalin_uptake_index
        * (1.0 - float(np.clip(phys.lysine_arginine_block_fraction, 0.0, 0.85)))
    )
    f_kid_retain = float(np.clip(megalin_eff, 0.015, 0.65))
    k_kid_clear = 0.032 * (0.7 + 0.5 * fu)  # lysosomal clearance from proximal tubules (h^-1)

    # Tumor perfusion & TMDD binding parameters
    k_pt_tum = (0.28 * (phys.tumor_mass_kg / 0.050)) * (0.55 + 0.45 * fu)
    k_tp_tum = 0.85
    k_on_tum = design.k_on_m_inv_s * 1.0e-9 * 3600.0  # nM^-1 h^-1
    k_off_tum = k_on_tum * qsar.predicted_kd_nm
    k_int_tum = design.k_int_per_h
    k_eff_tum = design.k_efflux_per_h

    # Salivary gland receptor-mediated uptake (high for PSMA, negligible for DOTATATE/FAP)
    sal_scale = 1.0 if design.target_receptor == "PSMA" else 0.12
    k_psal = 0.065 * sal_scale * (0.5 + 0.5 * fu)
    k_salp = 0.055

    # Red marrow, liver, spleen, GI, rest distribution rates (h^-1)
    k_pmar = 0.048 * (1.15 - 0.5 * fu)  # albumin binders increase marrow vascular residence
    k_marp = 0.38
    k_pliv = (0.14 + 0.55 * qsar.hepatobiliary_fraction) * (0.6 + 0.4 * fu)
    k_livp = 0.18
    k_pspl = 0.035 * (0.7 + 0.5 * (1.0 if design.target_receptor == "SSTR2" else 0.4))
    k_splp = 0.14
    k_pgi = 0.045 + 0.12 * qsar.hepatobiliary_fraction
    k_gip = 0.15
    k_prest = 0.65 * (0.5 + 0.5 * fu)
    k_restp = 0.32

    # Recoiled daughter (Bi-213) redistribution kinetics: rapid renal uptake (k_d_kid = 1.8 h^-1)
    k_d_kid = 1.8
    k_d_uri = 0.65

    def rhs(_t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        yp = np.maximum(y[:12], 0.0)
        p, tf, tb, ti, kid, sal, mar, liv, spl, gi, rst, uri = yp
        d_pla = max(y[13], 0.0)
        d_kid = max(y[14], 0.0)

        # Tumor TMDD with cold-mass receptor saturation (all expressed in fraction-of-ID space)
        tb_nm = (tb * total_ligand_nmol) / v_tumor
        tf_nm = (tf * total_ligand_nmol) / v_tumor
        r_free_nm = max(phys.tumor_bmax_nm - tb_nm, 0.0)
        rate_bind_frac = (k_on_tum * tf_nm * r_free_nm) * (v_tumor / max(total_ligand_nmol, 1e-12))
        rate_unbind_frac = k_off_tum * tb

        # Salivary saturable binding
        sal_nm = (sal * total_ligand_nmol) / v_sal
        sal_sat = max(1.0 - sal_nm / max(phys.salivary_bmax_nm, 1.0), 0.05)

        dp = (
            -(k_filt + k_pt_tum + k_psal * sal_sat + k_pmar + k_pliv + k_pspl + k_pgi + k_prest + lam_parent_h) * p
            + k_tp_tum * tf
            + k_salp * sal
            + k_marp * mar
            + k_livp * liv
            + k_splp * spl
            + k_gip * gi
            + k_restp * rst
        )
        dtf = k_pt_tum * p - k_tp_tum * tf - rate_bind_frac + rate_unbind_frac + k_eff_tum * ti - lam_parent_h * tf
        dtb = rate_bind_frac - rate_unbind_frac - k_int_tum * tb - lam_parent_h * tb
        dti = k_int_tum * tb - k_eff_tum * ti - lam_parent_h * ti
        dkid = f_kid_retain * k_filt * p - (k_kid_clear + lam_parent_h) * kid
        dsal = k_psal * sal_sat * p - (k_salp + lam_parent_h) * sal
        dmar = k_pmar * p - (k_marp + lam_parent_h) * mar
        dliv = k_pliv * p - (k_livp + lam_parent_h) * liv
        dspl = k_pspl * p - (k_splp + lam_parent_h) * spl
        dgi = k_pgi * p - (k_gip + lam_parent_h) * gi
        drst = k_prest * p - (k_restp + lam_parent_h) * rst
        duri = (1.0 - f_kid_retain) * k_filt * p + k_kid_clear * kid - lam_parent_h * uri
        d_decayed = lam_parent_h * float(np.sum(yp))

        # Recoiled daughter production into systemic circulation from non-urine tissues
        if has_recoil_chain:
            escaping_prod = lam_parent_h * f_recoil_escape * (p + tf + tb + 0.55 * ti + sal + liv + spl + mar + rst)
            dd_pla = escaping_prod - (k_d_kid + k_d_uri + lam_daughter_h) * d_pla
            dd_kid = k_d_kid * d_pla - lam_daughter_h * d_kid
        else:
            dd_pla = 0.0
            dd_kid = 0.0

        return np.array(
            [dp, dtf, dtb, dti, dkid, dsal, dmar, dliv, dspl, dgi, drst, duri, d_decayed, dd_pla, dd_kid],
            dtype=np.float64,
        )

    y0 = np.zeros(15, dtype=np.float64)
    y0[0] = 1.0
    t_eval = np.linspace(0.0, duration_h, 121)
    sol = solve_ivp(rhs, (0.0, duration_h), y0, method="Radau", t_eval=t_eval, rtol=1e-7, atol=1e-10)
    y_mat = np.maximum(sol.y, 0.0)

    # Atom conservation audit across all 12 active parent states + decayed sink
    total_mass_track = np.sum(y_mat[:13, :], axis=0)
    mass_err = float(np.max(np.abs(total_mass_track - 1.0)))

    organ_trajs: Dict[str, NDArray[np.float64]] = {
        "tumor": (y_mat[1] + y_mat[2] + y_mat[3]) * 100.0,
        "kidney_cortex": y_mat[4] * 100.0,
        "salivary": y_mat[5] * 100.0,
        "red_marrow": (y_mat[6] + 0.045 * y_mat[0]) * 100.0,  # includes circulating blood marrow self-irradiation
        "liver": y_mat[7] * 100.0,
        "spleen": y_mat[8] * 100.0,
        "gi": y_mat[9] * 100.0,
        "rest": y_mat[10] * 100.0,
    }
    daughter_kid_pct = y_mat[14] * 100.0

    # Time-Integrated Activity Coefficients (TIAC, h) = int_0^T a_h(t) dt + tail extrapolation
    tiac_h: Dict[str, float] = {}
    for org in ORGAN_NAMES:
        frac_curve = organ_trajs[org] / 100.0
        auc = float(np.trapezoid(frac_curve, t_eval))
        tail = float(frac_curve[-1]) / max(lam_parent_h, 1e-6)
        tiac_h[org] = auc + tail

    # Daughter kidney TIAC (in parent-activity-equivalent hours of Bi-213/Po-213 decays)
    d_kid_auc = float(np.trapezoid(y_mat[14], t_eval))
    d_kid_tiac_h = d_kid_auc * (lam_daughter_h / max(lam_parent_h, 1e-9)) if has_recoil_chain else 0.0

    # Emitted particulate & gamma energies per parent decay (MeV)
    e_part_parent_mev = nuc.mean_energy_per_decay_mev(("alpha", "beta_minus", "beta_plus", "auger", "ic"))
    e_gamma_parent_mev = nuc.mean_energy_per_decay_mev(("gamma",))
    if nuclide_symbol == "Ac-225":
        # Retained daughters deposit remaining 3 alphas (~21.7 MeV) locally; escaped fraction shifts to kidney
        e_daughters_total_mev = 22.1
        e_part_local_mev = e_part_parent_mev + (1.0 - f_recoil_escape) * e_daughters_total_mev
        e_daughter_bi213_mev = 8.80
    elif nuclide_symbol == "Pb-212":
        e_part_local_mev = e_part_parent_mev + (1.0 - f_recoil_escape) * 7.80
        e_daughter_bi213_mev = 7.80
    else:
        e_part_local_mev = e_part_parent_mev
        e_daughter_bi213_mev = 0.0

    a0_bq = injected_activity_gbq * 1.0e9
    masses = dict(ORGAN_MASS_KG)
    masses["tumor"] = phys.tumor_mass_kg

    dosimetry: Dict[str, OrganDosimetrySummary] = {}
    for org in ORGAN_NAMES:
        m_kg = masses[org]
        cum_decays = a0_bq * tiac_h[org] * 3600.0
        # Local particulate self-dose
        self_gy = (cum_decays * e_part_local_mev * MEV_TO_JOULE) / m_kg
        # Cross-organ + self gamma photon contribution
        gamma_gy = 0.0
        for src in ORGAN_NAMES:
            src_decays = a0_bq * tiac_h[src] * 3600.0
            phi_g = _organ_cross_gamma_fraction(src, org)
            gamma_gy += (src_decays * e_gamma_parent_mev * MEV_TO_JOULE * phi_g) / m_kg
        parent_gy = self_gy + gamma_gy

        # Additional absorbed dose in kidney cortex from recoiled redistributed daughters
        d_recoil_gy = 0.0
        if org == "kidney_cortex" and has_recoil_chain:
            d_decays = a0_bq * d_kid_tiac_h * 3600.0
            d_recoil_gy = (d_decays * e_daughter_bi213_mev * MEV_TO_JOULE) / m_kg

        tot_gy = parent_gy + d_recoil_gy
        rbe_sv = tot_gy * mird_cell.rbe_estimated

        # Effective organ clearance rate for Lea-Catcheside protraction factor G
        peak_frac = float(np.max(organ_trajs[org]) / 100.0)
        lam_eff_org = peak_frac / max(tiac_h[org], 0.5)
        mu_rep = ORGAN_REPAIR_RATE_H[org]
        g_factor = lam_eff_org / (lam_eff_org + mu_rep)
        ab_ratio = ORGAN_ALPHA_BETA_GY[org]
        # For high-LET alpha emitters, quadratic beta term is suppressed by 1/RBE
        bed = rbe_sv * (1.0 + (g_factor * tot_gy) / (ab_ratio * mird_cell.rbe_estimated))

        dosimetry[org] = OrganDosimetrySummary(
            organ=org,
            mass_kg=m_kg,
            tiac_h=tiac_h[org],
            parent_dose_gy=parent_gy,
            daughter_recoil_dose_gy=d_recoil_gy,
            total_absorbed_dose_gy=tot_gy,
            rbe_equivalent_dose_sv=rbe_sv,
            bed_gy=bed,
            dose_per_gbq_gy=tot_gy / injected_activity_gbq,
            lea_catcheside_g=g_factor,
        )

    # Determine dose-limiting organ and Maximum Tolerated Activity (MTD)
    mtd_candidates: List[Tuple[float, str]] = []
    for org, limit_gy in ORGAN_DOSE_LIMITS_GY.items():
        d_org = dosimetry[org]
        # Use BED for kidney/salivary and absorbed/RBE dose for marrow
        metric = d_org.bed_gy if org in ("kidney_cortex", "salivary") else d_org.rbe_equivalent_dose_sv
        scale = limit_gy / max(metric, 1e-12)
        mtd_candidates.append((injected_activity_gbq * scale, org))
    mtd_candidates.sort(key=lambda pair: pair[0])
    mtd_gbq, limiting_organ = mtd_candidates[0]

    tk_bed = dosimetry["tumor"].bed_gy / max(dosimetry["kidney_cortex"].bed_gy, 1e-9)
    tm_dose = dosimetry["tumor"].rbe_equivalent_dose_sv / max(dosimetry["red_marrow"].rbe_equivalent_dose_sv, 1e-9)

    return PbpkSimulationResult(
        preset_name=preset_name,
        nuclide=nuclide_symbol,
        conjugate_name=design.name,
        injected_activity_gbq=injected_activity_gbq,
        times_h=t_eval,
        plasma_activity_pct_id=y_mat[0] * 100.0,
        organ_activity_pct_id=organ_trajs,
        daughter_kidney_pct_id=daughter_kid_pct,
        urine_cumulative_pct_id=y_mat[11] * 100.0,
        organ_dosimetry=dosimetry,
        tumor_to_kidney_bed_ratio=tk_bed,
        tumor_to_marrow_dose_ratio=tm_dose,
        max_tolerated_activity_gbq=mtd_gbq,
        dose_limiting_organ=limiting_organ,
        mass_conservation_max_error=mass_err,
    )


def extrapolate_pet_to_rlt(
    pet_result: PbpkSimulationResult,
    therapy_nuclide: str = "Lu-177",
    therapy_activity_gbq: float = 7.4,
    physiology: PatientPhysiology | None = None,
) -> PbpkSimulationResult:
    """Extrapolate a diagnostic PET scan (e.g., 68Ga) into predicted therapeutic RLT organ doses.

    Preserves the identical targeting conjugate and patient physiology while swapping in the
    therapeutic radionuclide half-life, emission energy, RBE, and alpha-recoil kinetics.
    """
    design = CONJUGATE_PRESETS[pet_result.conjugate_name]
    return simulate_theranostic_pbpk(
        design=design,
        nuclide_symbol=therapy_nuclide,
        injected_activity_gbq=therapy_activity_gbq,
        physiology=physiology,
        preset_name=f"pet_extrap_{pet_result.nuclide}_to_{therapy_nuclide}",
    )
