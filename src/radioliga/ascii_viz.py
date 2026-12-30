"""Pure 7-bit ASCII terminal visualizers for nuclear decay, speciation, microdosimetry, PBPK, HPLC, PLC, and UQ.

All emitted characters strictly obey 7-bit printable ASCII (codes 32..126 plus newline) so
Windows cp1252 terminals and headless CI logs render cleanly without UnicodeEncodeError.
"""

from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from radioliga.calibration_uq import SensitivityUqResult, SystemInvariantAudit
from radioliga.chelators import SpeciationResult
from radioliga.microdosimetry import SpheroidMicrodosimetryResult
from radioliga.nuclides import BatemanSolution
from radioliga.pbpk import ORGAN_DOSE_LIMITS_GY, PbpkSimulationResult
from radioliga.plc_control import HOTCELL_LADDER_RUNGS, PlcPlantSimulationResult
from radioliga.radiochemistry import ChromatogramData


def _ensure_ascii(text: str) -> str:
    """Guarantee strict 7-bit ASCII output."""
    return text.encode("ascii", errors="replace").decode("ascii")


def render_bateman_ascii(solution: BatemanSolution, width: int = 56, height: int = 12) -> str:
    """Render log-scaled multi-nuclide Bateman activity trajectories as a 7-bit ASCII plot."""
    t_h = solution.times_s / 3600.0
    max_act = float(np.max(solution.activities_bq))
    if max_act <= 0.0:
        return "[No active radionuclides to plot]"

    # Select up to 4 active species (non-zero max activity)
    active_idxs = [i for i in range(len(solution.members)) if float(np.max(solution.activities_bq[:, i])) > 0.0][:4]
    symbols = ["*", "+", "o", "x"]
    grid = [[" " for _ in range(width)] for _ in range(height)]

    log_max = math.log10(max_act)
    log_min = log_max - 4.0

    for s_idx, mem_idx in enumerate(active_idxs):
        ch = symbols[s_idx % len(symbols)]
        acts = solution.activities_bq[:, mem_idx]
        for col in range(width):
            pos = int(round(col * (len(t_h) - 1) / max(width - 1, 1)))
            val = float(acts[pos])
            if val <= 0.0:
                continue
            lv = math.log10(val)
            if lv < log_min:
                continue
            row = height - 1 - int(round((lv - log_min) / max(log_max - log_min, 1e-9) * (height - 1)))
            row = max(0, min(height - 1, row))
            grid[row][col] = ch

    lines: List[str] = [
        f"=== Bateman Decay Chain Activity (log10 Bq): {solution.members[0]} ===",
        f"Range: 0.0 h .. {t_h[-1]:.1f} h | Atom conservation err: {solution.max_atom_conservation_error:.2e}",
    ]
    for r in range(height):
        y_log = log_max - (r / max(height - 1, 1)) * (log_max - log_min)
        label = f"1e{y_log:4.1f} |"
        lines.append(label + "".join(grid[r]))
    lines.append("       +" + "-" * width)
    lines.append(f"        0.0 h{' ' * max(1, width - 16)}{t_h[-1]:6.1f} h")
    legend = "  ".join(f"[{symbols[i]}] {solution.members[idx]}" for i, idx in enumerate(active_idxs))
    lines.append(f"Legend: {legend}")
    return _ensure_ascii("\n".join(lines))


def render_ph_speciation_ascii(curve: Sequence[SpeciationResult], bar_width: int = 34) -> str:
    """Render pH-dependent complexation vs hydrolysis stacked ASCII bar table."""
    if not curve:
        return "[Empty speciation curve]"
    head = curve[0]
    lines = [
        f"=== Chelator Speciation vs pH: {head.chelator} + {head.nuclide} (log K_ML={head.log_k_ml_thermo:.1f}) ===",
        " pH  | Complexed (#) / Hydrolyzed (~) / Free (.)      |  ML%   |  pM   | logK'",
        "-----+------------------------------------------------+--------+-------+------",
    ]
    for res in curve:
        n_ml = int(round(res.complexed_fraction * bar_width))
        n_hy = int(round(res.hydrolyzed_fraction * bar_width))
        n_fr = max(0, bar_width - n_ml - n_hy)
        bar = ("#" * n_ml + "~" * n_hy + "." * n_fr)[:bar_width].ljust(bar_width)
        lines.append(
            f"{res.ph:4.1f} | [{bar}] | {res.complexed_fraction * 100.0:5.1f}% | "
            f"{res.pm_value:5.1f} | {res.log_k_ml_conditional:5.1f}"
        )
    return _ensure_ascii("\n".join(lines))


def render_spheroid_heatmap_ascii(result: SpheroidMicrodosimetryResult, grid_size: int = 19) -> str:
    """Render 2D equatorial cross-section absorbed dose heatmap of a 3D tumor spheroid."""
    palette = " .:-=+*#%@"
    r_max = result.spheroid_radius_um
    d_max = max(float(np.max(result.total_dose_gy)), 1e-12)
    half = grid_size // 2
    lines = [
        f"=== 2D Tumor Spheroid Absorbed Dose Cross-Section: {result.nuclide} (R={r_max:.0f} um) ===",
        f"Mean Dose: {result.mean_dose_gy:.2f} Gy | Center/Rim: {result.center_to_rim_dose_ratio:.2f} | "
        f"Cross-fire: {result.crossfire_fraction * 100.0:.1f}% | TCP: {result.tumor_control_probability:.3f}",
    ]
    for iy in range(grid_size):
        row_chars: List[str] = []
        y_um = ((iy - half) / max(half, 1)) * r_max
        for ix in range(grid_size):
            x_um = ((ix - half) / max(half, 1)) * r_max
            rad = math.hypot(x_um, y_um)
            if rad > r_max * 1.02:
                row_chars.append("  ")
            else:
                dose = float(np.interp(rad, result.radii_um, result.total_dose_gy))
                lvl = int(round((dose / d_max) * (len(palette) - 1)))
                lvl = max(0, min(len(palette) - 1, lvl))
                ch = palette[lvl]
                row_chars.append(ch + ch)
        lines.append("  |" + "".join(row_chars) + "|")
    lines.append(f"Scale: [ ] 0 Gy -> [@] {d_max:.2f} Gy  (palette: '{palette}')")
    return _ensure_ascii("\n".join(lines))


def render_pbpk_organ_dosimetry_ascii(pbpk: PbpkSimulationResult, bar_width: int = 32) -> str:
    """Render theranostic PBPK organ absorbed doses, RBE doses, BED, and MTD limits."""
    max_bed = max((d.bed_gy for d in pbpk.organ_dosimetry.values()), default=1.0)
    lines = [
        f"=== Theranostic PBPK: {pbpk.preset_name} ({pbpk.nuclide}, {pbpk.injected_activity_gbq:.4g} GBq) ===",
        f"Tumor/Kidney BED: {pbpk.tumor_to_kidney_bed_ratio:.2f} | MTD: {pbpk.max_tolerated_activity_gbq:.4g} GBq "
        f"(Limiter: {pbpk.dose_limiting_organ}) | Mass Err: {pbpk.mass_conservation_max_error:.2e}",
        "Organ          | TIAC(h) | Dose(Gy) | Recoil | RBE(Sv) | BED(Gy) | Profile",
        "---------------+---------+----------+--------+---------+---------+----------------------------------",
    ]
    for org, d in pbpk.organ_dosimetry.items():
        n_fill = int(round((d.bed_gy / max(max_bed, 1e-9)) * bar_width))
        lim = ORGAN_DOSE_LIMITS_GY.get(org)
        flag = ""
        if lim is not None:
            metric = d.bed_gy if org in ("kidney_cortex", "salivary") else d.rbe_equivalent_dose_sv
            flag = " [>LIM]" if metric > lim else " [OK]"
        bar = "#" * max(0, min(bar_width, n_fill))
        lines.append(
            f"{org:14s} | {d.tiac_h:7.2f} | {d.total_absorbed_dose_gy:8.3f} | {d.daughter_recoil_dose_gy:6.3f} | "
            f"{d.rbe_equivalent_dose_sv:7.2f} | {d.bed_gy:7.2f} | {bar}{flag}"
        )
    return _ensure_ascii("\n".join(lines))


def render_chromatogram_ascii(chrom: ChromatogramData, width: int = 56, height: int = 10) -> str:
    """Render Radio-HPLC gamma chromatogram trace in pure 7-bit ASCII."""
    t = chrom.retention_time_min
    y = chrom.radio_cps
    y_max = max(float(np.max(y)), 1.0)
    grid = [[" " for _ in range(width)] for _ in range(height)]

    for col in range(width):
        idx = int(round(col * (len(t) - 1) / max(width - 1, 1)))
        row_top = height - 1 - int(round((float(y[idx]) / y_max) * (height - 1)))
        row_top = max(0, min(height - 1, row_top))
        for r in range(row_top, height):
            grid[r][col] = "|" if r > row_top else "*"

    lines = [
        f"=== Radio-HPLC Trace (RCP={chrom.integrated_rcp_pct:.2f}%, Free={chrom.integrated_free_metal_pct:.2f}%, "
        f"TLC Colloid={chrom.tlc_colloid_pct:.2f}%) ===",
    ]
    for r in range(height):
        val = y_max * (1.0 - r / max(height - 1, 1))
        lines.append(f"{val:6.0f} |" + "".join(grid[r]))
    lines.append("       +" + "-" * width)
    lines.append(
        f"        0 min   [Free {chrom.free_metal_rt_min:.1f}m]      [Imp {chrom.radiolysis_impurity_rt_min:.1f}m] "
        f"[Prod {chrom.product_rt_min:.1f}m]   {t[-1]:.0f} min"
    )
    return _ensure_ascii("\n".join(lines))


def render_plc_ladder_and_trace_ascii(sim: PlcPlantSimulationResult) -> str:
    """Render hot-cell PLC Ladder Logic rungs, formal proof table, and fault-injection summary."""
    lines = [
        f"=== Hot-Cell IEC 61131-3 PLC Interlock Audit (fault={sim.fault_injected}) ===",
        f"Formal States Explored: {sim.verification_report.total_states_explored} | "
        f"All 5 Invariants Proved: {sim.verification_report.all_proved} | "
        f"Runtime Safety Violations: {sim.safety_violations}",
        "",
        "Ladder Logic Rungs:",
    ]
    for rung in HOTCELL_LADDER_RUNGS:
        contacts_str = "--".join(
            f"[/{c.tag}]" if c.normally_closed else f"[ {c.tag} ]" for c in rung.contacts
        )
        coil = f"({rung.coil_mode[0]}:{rung.coil_tag})"
        lines.append(f"  {rung.name:24s} |-{contacts_str}--{coil}-|")

    lines.append("")
    lines.append("Formal Safety Invariants:")
    for p in sim.verification_report.proofs:
        status = "PROVED" if p.proved else "FAILED"
        lines.append(f"  [{status}] {p.invariant_id:26s} (CE={p.counterexamples}/{p.states_checked}) - {p.description}")

    lines.append("")
    lines.append(
        f"Plant Telemetry: Peak T={float(np.max(sim.reactor_temp_c)):.1f} C | "
        f"Max dP={float(np.max(sim.hotcell_dp_pa)):.1f} Pa | "
        f"Door Unlocks={int(np.sum(sim.door_unlock_cmd))} | "
        f"Vent Trips={int(np.sum(sim.vent_valve_open))} | "
        f"Stack Seals={int(np.sum(sim.stack_damper_sealed))}"
    )
    return _ensure_ascii("\n".join(lines))


def render_sobol_tornado_ascii(uq: SensitivityUqResult, bar_width: int = 30) -> str:
    """Render Jansen-Saltelli Sobol S1/ST sensitivity tornado chart in 7-bit ASCII."""
    lines = [
        f"=== Global Sensitivity (Sobol & Morris) on Tumor/Kidney BED TI (N={uq.n_base_samples}) ===",
        f"TI Mean: {uq.ti_mean:.2f} +/- {uq.ti_std:.2f} | 95% CI: [{uq.ti_ci95[0]:.2f}, {uq.ti_ci95[1]:.2f}]",
        "Parameter       |  S1   |  ST   | Morris mu* | Total-Order Bar (ST)",
        "----------------+-------+-------+------------+-------------------------------",
    ]
    order = sorted(range(len(uq.parameter_names)), key=lambda i: uq.sobol_total_order[i], reverse=True)
    for idx in order:
        st = uq.sobol_total_order[idx]
        s1 = uq.sobol_first_order[idx]
        mu = uq.morris_mu_star[idx]
        n_s1 = int(round(min(s1, 1.0) * bar_width))
        n_st = int(round(min(st, 1.0) * bar_width))
        bar = "#" * n_s1 + "+" * max(0, n_st - n_s1)
        lines.append(f"{uq.parameter_names[idx]:15s} | {s1:5.3f} | {st:5.3f} | {mu:10.3f} | {bar}")
    return _ensure_ascii("\n".join(lines))


def render_invariant_audit_ascii(audit: SystemInvariantAudit) -> str:
    """Render the 8-point physical, chemical, radiological, and regulatory invariant audit table."""
    lines = [
        f"=== 8-Point Radioliga System Invariant Audit ({audit.passed_count}/{audit.total_count} PASSED) ===",
        "Status | Invariant ID                       | Subsystem      | Value        | Requirement",
        "-------+------------------------------------+----------------+--------------+-----------------------------",
    ]
    for c in audit.checks:
        st = "PASS" if c.passed else "FAIL"
        lines.append(
            f" {st:4s}  | {c.check_id:34s} | {c.subsystem:14s} | {c.metric_value:12.3e} | {c.threshold_desc}"
        )
    return _ensure_ascii("\n".join(lines))
