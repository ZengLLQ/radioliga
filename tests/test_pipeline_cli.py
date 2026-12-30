"""Integration tests for radioliga.pipeline, pure 7-bit ASCII visualizers, and all 9 CLI subcommands."""

from __future__ import annotations

import numpy as np
import pytest

from radioliga.ascii_viz import (
    render_bateman_ascii,
    render_chromatogram_ascii,
    render_invariant_audit_ascii,
    render_pbpk_organ_dosimetry_ascii,
    render_ph_speciation_ascii,
    render_plc_ladder_and_trace_ascii,
    render_sobol_tornado_ascii,
    render_spheroid_heatmap_ascii,
)
from radioliga.chelators import scan_ph_speciation_curve
from radioliga.cli import main as cli_main
from radioliga.pipeline import run_integrated_theranostic_pipeline


def _assert_pure_ascii(text: str) -> None:
    assert len(text) > 20
    assert all(ord(ch) < 128 for ch in text)


def test_integrated_pipeline_and_all_ascii_visualizers() -> None:
    rep = run_integrated_theranostic_pipeline("ac225_psma_617", transit_hours=24.0, seed=7)
    assert rep.ebr_verified is True
    assert rep.plc_run.safety_violations == 0
    assert rep.plc_run.verification_report.all_proved is True
    assert rep.invariant_audit.all_passed is True

    curve = scan_ph_speciation_curve("DOTA", "Ac-225", np.linspace(2.0, 8.0, 7))
    rendered = [
        render_bateman_ascii(rep.bateman),
        render_ph_speciation_ascii(curve),
        render_spheroid_heatmap_ascii(rep.spheroid),
        render_pbpk_organ_dosimetry_ascii(rep.pbpk),
        render_chromatogram_ascii(rep.synthesis.chromatogram),
        render_plc_ladder_and_trace_ascii(rep.plc_run),
        render_sobol_tornado_ascii(rep.uq),
        render_invariant_audit_ascii(rep.invariant_audit),
    ]
    for block in rendered:
        _assert_pure_ascii(block)


@pytest.mark.parametrize(
    "argv",
    [
        ["decay", "--nuclide", "Ac-225", "--hours", "120"],
        ["chelate", "--chelator", "MACROPA", "--nuclide", "Ac-225", "--temp-c", "25"],
        ["design", "--preset", "psma_617", "--generations", "4", "--pop-size", "10", "--seed", "7"],
        ["microdose", "--nuclide", "Lu-177", "--radius-um", "200"],
        ["pbpk", "--preset", "lu177_psma_617", "--activity-gbq", "7.4"],
        ["synthesize", "--preset", "lu177_psma_617", "--transit-h", "24"],
        ["plc-audit", "--steps", "40", "--inject-fault", "door_override"],
        ["uq", "--samples", "8", "--seed", "7"],
        ["demo", "--preset", "lu177_psma_617", "--seed", "7"],
    ],
)
def test_cli_subcommands_execute_cleanly(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(argv)
    assert rc == 0
    captured = capsys.readouterr()
    _assert_pure_ascii(captured.out)
