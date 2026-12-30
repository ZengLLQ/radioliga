"""Automated GMP cassette radiosynthesizer digital twin and Radio-HPLC / Radio-TLC QC analytics.

Implements:
- End-to-end physical and chemical digital twin of a commercial single-use cassette synthesizer
  (elution/transfer -> PID-heated reactor complexation -> C18/HLB SPE cartridge purification ->
  ascorbate formulation + 0.22 um sterile filtration bubble-point test -> final product dispensing).
- Dual-channel UV (220 nm) + NaI(Tl) gamma radiometric HPLC chromatogram generator with
  exponentially modified Gaussian (EMG) peak shapes, baseline drift, Poisson counting statistics,
  and automated peak-area deconvolution for radiochemical purity (RCP).
- Radio-TLC colloidal hydroxide vs intact complex strip deconvolution and Pharmacopeial
  USP <825> / Ph. Eur. automated QC release gate verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from radioliga.chelators import simulate_radiolabeling_kinetics
from radioliga.conjugates import CONJUGATE_PRESETS
from radioliga.nuclides import NUCLIDE_LIBRARY
from radioliga.pbpk import THERANOSTIC_PRESETS


@dataclass(frozen=True)
class CassetteRecipeConfig:
    """Automated radiosynthesizer cassette process setpoints."""

    preset_name: str
    nuclide: str
    chelator: str
    starting_activity_gbq: float
    precursor_nmol: float
    reactor_setpoint_c: float
    reaction_time_min: float
    buffer_ph: float
    spe_wash_ml: float = 8.0
    ethanol_elution_ml: float = 1.2
    formulation_volume_ml: float = 12.0
    ascorbate_mg_ml: float = 18.0
    filter_bubble_point_bar: float = 3.85
    hotcell_dp_setpoint_pa: float = -120.0


@dataclass(frozen=True)
class ChromatogramData:
    """Simulated dual-channel UV + Gamma Radio-HPLC chromatogram and integrated purity metrics."""

    retention_time_min: NDArray[np.float64]
    radio_cps: NDArray[np.float64]
    uv_mau: NDArray[np.float64]
    free_metal_rt_min: float
    product_rt_min: float
    radiolysis_impurity_rt_min: float
    integrated_rcp_pct: float
    integrated_free_metal_pct: float
    integrated_radiolysis_pct: float
    tlc_colloid_pct: float
    tlc_intact_pct: float
    signal_to_noise_ratio: float


@dataclass(frozen=True)
class QcReleaseReport:
    """USP <825> / Ph. Eur. pharmacopeial QC release evaluation."""

    checks: Dict[str, Tuple[float, str, bool]]
    all_passed: bool
    failed_specs: Tuple[str, ...]
    release_disposition: str


@dataclass(frozen=True)
class SynthesisBatchResult:
    """Complete automated cassette synthesis run telemetry, yields, chromatogram, and QC report."""

    config: CassetteRecipeConfig
    times_min: NDArray[np.float64]
    reactor_temp_c: NDArray[np.float64]
    reactor_pressure_bar: NDArray[np.float64]
    hotcell_dp_pa: NDArray[np.float64]
    reactor_activity_gbq: NDArray[np.float64]
    product_vial_activity_gbq: float
    decay_corrected_rcy_pct: float
    non_decay_corrected_rcy_pct: float
    molar_activity_gbq_per_umol: float
    residual_ethanol_pct: float
    final_ph: float
    endotoxin_eu_ml: float
    total_synthesis_time_min: float
    chromatogram: ChromatogramData
    qc_report: QcReleaseReport


def default_recipe_for_preset(preset_name: str) -> CassetteRecipeConfig:
    """Build standard clinical synthesis cassette parameters for a theranostic preset."""
    if preset_name not in THERANOSTIC_PRESETS:
        raise ValueError(f"Unknown theranostic preset: {preset_name}")
    tp = THERANOSTIC_PRESETS[preset_name]
    conj = CONJUGATE_PRESETS[tp.conjugate_preset]
    is_rt_chelator = conj.chelator in ("MACROPA", "NOTA", "HOPO")
    temp_c = 35.0 if is_rt_chelator else 95.0
    rxn_min = 12.0 if is_rt_chelator else 22.0
    ph = 5.5 if conj.chelator == "MACROPA" else 4.5
    # Start with ~1.4x activity to cover synthesis decay + transfer/SPE losses
    start_act = tp.injected_activity_gbq * 1.45
    precursor = max(45.0, (start_act / max(tp.molar_activity_gbq_per_umol, 1.0)) * 1000.0 * 1.15)
    return CassetteRecipeConfig(
        preset_name=preset_name,
        nuclide=tp.nuclide,
        chelator=conj.chelator,
        starting_activity_gbq=start_act,
        precursor_nmol=precursor,
        reactor_setpoint_c=temp_c,
        reaction_time_min=rxn_min,
        buffer_ph=ph,
    )


def _emg_peak(
    t: NDArray[np.float64],
    mu: float,
    sigma: float,
    tau: float,
    area: float,
) -> NDArray[np.float64]:
    """Evaluate a normalized exponentially modified Gaussian (EMG) chromatographic peak."""
    from scipy.special import erfc

    inv_tau = 1.0 / max(tau, 1e-4)
    arg_exp = 0.5 * (sigma * inv_tau) ** 2 - (t - mu) * inv_tau
    arg_erfc = (sigma * inv_tau - (t - mu) / max(sigma, 1e-4)) / math.sqrt(2.0)
    # Numerically stable evaluation preventing overflow in exp(arg_exp) * erfc(arg_erfc)
    out = np.zeros_like(t, dtype=np.float64)
    safe = arg_exp < 50.0
    out[safe] = area * 0.5 * inv_tau * np.exp(arg_exp[safe]) * erfc(arg_erfc[safe])
    return np.maximum(out, 0.0)


def simulate_radio_hplc_and_tlc(
    rcc_fraction: float,
    free_metal_fraction: float,
    colloid_fraction: float,
    product_activity_gbq: float,
    spe_purified: bool = True,
    seed: int = 11,
) -> ChromatogramData:
    """Simulate dual-channel UV + Radio-HPLC and Radio-TLC chromatograms and deconvolve RCP.

    SPE C18/HLB cartridge purification removes ~92% of hydrophilic free radiometal and ~90% of
    colloidal hydroxides trapped on the cartridge frit, leaving a trace radiolytic side-peak
    plus the dominant intact radioligand peak around t_R = 8.4 min.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 15.0, 601)

    if spe_purified:
        free_post = free_metal_fraction * 0.08
        colloid_post = colloid_fraction * 0.12
    else:
        free_post = free_metal_fraction
        colloid_post = colloid_fraction
    rad_imp = min(0.035, 0.006 + 0.0012 * product_activity_gbq)
    intact_raw = max(rcc_fraction - rad_imp, 0.05)

    # HPLC detects soluble species (free metal + intact + radiolytic impurity); colloids stay on guard column
    hplc_tot = max(intact_raw + free_post + rad_imp, 1e-9)
    w_free = free_post / hplc_tot
    w_intact = intact_raw / hplc_tot
    w_rad = rad_imp / hplc_tot

    total_counts = 4.5e4
    rt_free = 1.85
    rt_rad = 6.95
    rt_prod = 8.40

    peak_free = _emg_peak(t, rt_free, 0.11, 0.14, total_counts * w_free)
    peak_rad = _emg_peak(t, rt_rad, 0.14, 0.16, total_counts * w_rad)
    peak_prod = _emg_peak(t, rt_prod, 0.15, 0.18, total_counts * w_intact)

    baseline_cps = 18.0 + 0.4 * t
    ideal_cps = baseline_cps + peak_free + peak_rad + peak_prod
    noisy_cps = rng.poisson(np.maximum(ideal_cps, 1.0)).astype(np.float64)

    # UV 220 nm channel shows ascorbate buffer front + cold precursor/product co-elution
    uv_signal = (
        4.0
        + 0.15 * t
        + _emg_peak(t, 1.60, 0.14, 0.22, 180.0)
        + _emg_peak(t, rt_prod - 0.12, 0.14, 0.15, 95.0)
        + rng.normal(0.0, 0.35, size=t.size)
    )

    # Automated baseline-subtracted trapezoidal integration across retention windows
    bg_est = float(np.median(noisy_cps[(t >= 12.0) & (t <= 14.5)]))
    corr_cps = np.maximum(noisy_cps - bg_est, 0.0)

    def window_area(lo: float, hi: float) -> float:
        mask = (t >= lo) & (t <= hi)
        return float(np.trapezoid(corr_cps[mask], t[mask]))

    a_free = window_area(1.2, 3.0)
    a_rad = window_area(6.1, 7.6)
    a_prod = window_area(7.6, 10.2)
    a_sum = max(a_free + a_rad + a_prod, 1e-9)

    rcp_pct = 100.0 * a_prod / a_sum
    free_pct = 100.0 * a_free / a_sum
    rad_pct = 100.0 * a_rad / a_sum

    tlc_tot = max(intact_raw + colloid_post + free_post, 1e-9)
    tlc_colloid_pct = 100.0 * (colloid_post / tlc_tot)
    tlc_intact_pct = 100.0 - tlc_colloid_pct

    noise_std = float(np.std(noisy_cps[(t >= 12.0) & (t <= 14.5)]))
    snr = float((np.max(noisy_cps) - bg_est) / max(noise_std, 1e-6))

    return ChromatogramData(
        retention_time_min=t,
        radio_cps=noisy_cps,
        uv_mau=uv_signal,
        free_metal_rt_min=rt_free,
        product_rt_min=rt_prod,
        radiolysis_impurity_rt_min=rt_rad,
        integrated_rcp_pct=rcp_pct,
        integrated_free_metal_pct=free_pct,
        integrated_radiolysis_pct=rad_pct,
        tlc_colloid_pct=tlc_colloid_pct,
        tlc_intact_pct=tlc_intact_pct,
        signal_to_noise_ratio=snr,
    )


def evaluate_qc_release(
    chromatogram: ChromatogramData,
    final_ph: float,
    residual_ethanol_pct: float,
    filter_bubble_point_bar: float,
    endotoxin_eu_ml: float,
    molar_activity_gbq_per_umol: float,
    min_molar_activity_gbq_per_umol: float = 0.5,
) -> QcReleaseReport:
    """Evaluate USP <825> / Ph. Eur. radiopharmaceutical release criteria."""
    checks: Dict[str, Tuple[float, str, bool]] = {
        "radio_hplc_rcp_pct": (chromatogram.integrated_rcp_pct, ">= 95.0 %", chromatogram.integrated_rcp_pct >= 95.0),
        "free_radiometal_pct": (
            chromatogram.integrated_free_metal_pct,
            "<= 2.5 %",
            chromatogram.integrated_free_metal_pct <= 2.5,
        ),
        "radio_tlc_colloid_pct": (chromatogram.tlc_colloid_pct, "<= 2.0 %", chromatogram.tlc_colloid_pct <= 2.0),
        "final_ph": (final_ph, "4.5 - 7.5", 4.5 <= final_ph <= 7.5),
        "residual_ethanol_pct": (residual_ethanol_pct, "<= 10.0 % v/v", residual_ethanol_pct <= 10.0),
        "filter_bubble_point_bar": (filter_bubble_point_bar, ">= 3.45 bar", filter_bubble_point_bar >= 3.45),
        "endotoxin_eu_ml": (endotoxin_eu_ml, "< 17.5 EU/mL", endotoxin_eu_ml < 17.5),
        "molar_activity_gbq_umol": (
            molar_activity_gbq_per_umol,
            f">= {min_molar_activity_gbq_per_umol:.2f} GBq/umol",
            molar_activity_gbq_per_umol >= min_molar_activity_gbq_per_umol,
        ),
    }
    failed = tuple(k for k, (_, _, ok) in checks.items() if not ok)
    passed = len(failed) == 0
    disposition = "APPROVED_FOR_CLINICAL_RELEASE" if passed else "QUARANTINED_OOS_INVESTIGATION"
    return QcReleaseReport(
        checks=checks,
        all_passed=passed,
        failed_specs=failed,
        release_disposition=disposition,
    )


def simulate_cassette_synthesis(
    config: CassetteRecipeConfig,
    seed: int = 11,
) -> SynthesisBatchResult:
    """Run complete dynamic automated cassette synthesis twin and analytical QC release.

    Phases modeled on a 0.25-min time grid:
      1. Transfer & Precursor Load (0 - 4 min)
      2. PID-Controlled Reactor Complexation (4 - 4 + reaction_time_min)
      3. Active Air Cooling (4 min)
      4. C18/HLB SPE Trapping, Wash & EtOH Elution (6 min)
      5. Ascorbate Dilution, 0.22 um Sterile Filtration & Dispensing (4 min)
    """
    if config.nuclide not in NUCLIDE_LIBRARY:
        raise ValueError(f"Unknown nuclide: {config.nuclide}")
    nuc = NUCLIDE_LIBRARY[config.nuclide]
    lam_min = nuc.decay_constant_s * 60.0

    t_load = 4.0
    t_rxn = config.reaction_time_min
    t_cool = 4.0
    t_spe = 6.0
    t_disp = 4.0
    total_min = t_load + t_rxn + t_cool + t_spe + t_disp

    n_pts = int(round(total_min * 4.0)) + 1
    times = np.linspace(0.0, total_min, n_pts)
    dt = float(times[1] - times[0])

    temp = np.zeros(n_pts, dtype=np.float64)
    pres = np.zeros(n_pts, dtype=np.float64)
    dp = np.zeros(n_pts, dtype=np.float64)
    act_reactor = np.zeros(n_pts, dtype=np.float64)

    curr_t = 22.0
    curr_p = 1.01
    curr_dp = config.hotcell_dp_setpoint_pa
    integ_err = 0.0
    rng = np.random.default_rng(seed)

    # First-order reactor thermal + headspace vapor-pressure + negative-pressure hot-cell dynamics
    for idx, tm in enumerate(times):
        if tm < t_load:
            sp_t = 25.0
            act_frac = min(tm / t_load, 1.0) * 0.96
        elif tm < t_load + t_rxn:
            sp_t = config.reactor_setpoint_c
            act_frac = 0.96
        elif tm < t_load + t_rxn + t_cool:
            sp_t = 32.0
            act_frac = 0.96
        elif tm < t_load + t_rxn + t_cool + t_spe:
            sp_t = 24.0
            prog = (tm - (t_load + t_rxn + t_cool)) / t_spe
            act_frac = 0.96 * max(1.0 - prog, 0.04)
        else:
            sp_t = 22.0
            act_frac = 0.04

        err = sp_t - curr_t
        integ_err = float(np.clip(integ_err + err * dt, -35.0, 35.0))
        u_heat = float(np.clip(0.55 * err + 0.14 * integ_err, -18.0, 32.0))
        # Thermal ODE: dT/dt = u_heat - 0.18*(T - 22)
        curr_t += (u_heat - 0.18 * (curr_t - 22.0)) * dt
        # Antoine-like aqueous headspace pressure (bar)
        p_vap = 1.01 + 0.00018 * max(curr_t - 22.0, 0.0) ** 1.75
        curr_p += (p_vap - curr_p) * min(1.0, 1.4 * dt)
        # Hot-cell HEPA cascade pressure stability (-120 +/- 3 Pa)
        curr_dp = config.hotcell_dp_setpoint_pa + float(rng.normal(0.0, 1.8))

        temp[idx] = curr_t
        pres[idx] = curr_p
        dp[idx] = curr_dp
        act_reactor[idx] = config.starting_activity_gbq * act_frac * math.exp(-lam_min * tm)

    # Effective reaction temperature during hold window
    rxn_mask = (times >= t_load + 1.5) & (times <= t_load + t_rxn)
    eff_temp_c = float(np.mean(temp[rxn_mask])) if np.any(rxn_mask) else config.reactor_setpoint_c

    label_res = simulate_radiolabeling_kinetics(
        chelator_name=config.chelator,
        nuclide_symbol=config.nuclide,
        temperature_c=eff_temp_c,
        ph=config.buffer_ph,
        reaction_time_min=config.reaction_time_min,
        activity_gbq=config.starting_activity_gbq * 0.96,
        precursor_nmol=config.precursor_nmol,
        scavenger_ascorbate_mg_ml=config.ascorbate_mg_ml,
    )

    # Mechanical transfer (96%), SPE recovery (93.5%), sterile filter hold-up (97.5%)
    mech_recovery = 0.96 * 0.935 * 0.975
    dc_rcy = label_res.final_rcc * mech_recovery
    decay_factor = math.exp(-lam_min * total_min)
    ndc_rcy = dc_rcy * decay_factor
    product_act_gbq = config.starting_activity_gbq * ndc_rcy
    molar_act = product_act_gbq / (config.precursor_nmol * 1.0e-3)

    # Final diluted ethanol % v/v (50% EtOH eluent diluted into formulation volume)
    etoh_pct = (0.50 * config.ethanol_elution_ml / config.formulation_volume_ml) * 100.0
    final_ph = float(np.clip(0.35 * config.buffer_ph + 0.65 * 6.0, 4.0, 7.8))
    endotoxin = 0.45

    chrom = simulate_radio_hplc_and_tlc(
        rcc_fraction=label_res.final_rcc,
        free_metal_fraction=label_res.free_metal_fraction,
        colloid_fraction=label_res.colloid_fraction,
        product_activity_gbq=product_act_gbq,
        spe_purified=True,
        seed=seed,
    )

    qc = evaluate_qc_release(
        chromatogram=chrom,
        final_ph=final_ph,
        residual_ethanol_pct=etoh_pct,
        filter_bubble_point_bar=config.filter_bubble_point_bar,
        endotoxin_eu_ml=endotoxin,
        molar_activity_gbq_per_umol=molar_act,
        min_molar_activity_gbq_per_umol=0.05 if config.nuclide == "Ac-225" else 5.0,
    )

    return SynthesisBatchResult(
        config=config,
        times_min=times,
        reactor_temp_c=temp,
        reactor_pressure_bar=pres,
        hotcell_dp_pa=dp,
        reactor_activity_gbq=act_reactor,
        product_vial_activity_gbq=product_act_gbq,
        decay_corrected_rcy_pct=dc_rcy * 100.0,
        non_decay_corrected_rcy_pct=ndc_rcy * 100.0,
        molar_activity_gbq_per_umol=molar_act,
        residual_ethanol_pct=etoh_pct,
        final_ph=final_ph,
        endotoxin_eu_ml=endotoxin,
        total_synthesis_time_min=total_min,
        chromatogram=chrom,
        qc_report=qc,
    )
