"""Unit, formal-verification, and fault-injection tests for radioliga.plc_control."""

from __future__ import annotations

import numpy as np
import pytest

from radioliga.plc_control import (
    CtuCounter,
    HOTCELL_INTERLOCK_ST,
    PidBlock,
    TonTimer,
    compile_st,
    run_hotcell_plc_simulation,
    verify_hotcell_safety_invariants,
)


def test_st_compiler_and_function_blocks() -> None:
    prog = compile_st(HOTCELL_INTERLOCK_ST)
    assert len(prog.declarations) == 17
    assert len(prog.statements) >= 6

    ton = TonTimer(pt_s=1.0)
    assert ton.step(True, 0.4) is False
    assert ton.step(True, 0.7) is True
    assert ton.step(False, 0.1) is False

    ctu = CtuCounter(pv=2)
    assert ctu.step(True) is False
    assert ctu.step(True) is False  # same high level does not re-trigger
    assert ctu.step(False) is False
    assert ctu.step(True) is True
    assert ctu.step(False, reset=True) is False

    pid = PidBlock(kp=2.0, ki=0.5, kd=0.1, out_min=0.0, out_max=100.0)
    out = pid.step(95.0, 25.0, 0.5, enable=True)
    assert 0.0 < out <= 100.0
    assert pid.step(95.0, 25.0, 0.5, enable=False) == 0.0

    with pytest.raises(SyntaxError):
        compile_st("VAR X : UNKNOWN_TYPE; END_VAR")


def test_exhaustive_formal_verification_proves_all_five_invariants() -> None:
    report = verify_hotcell_safety_invariants()
    assert report.total_states_explored == 1152
    assert report.all_proved is True
    assert all(p.counterexamples == 0 for p in report.proofs)


def test_formal_verifier_catches_unsafe_door_interlock_bug() -> None:
    # Remove radiation dose-rate guard from door unlock condition and confirm verifier catches it
    buggy_st = HOTCELL_INTERLOCK_ST.replace(
        "AND (CELL_DOSE_RATE_USV_H <= 25.0)",
        "",
    )
    buggy_prog = compile_st(buggy_st)
    report = verify_hotcell_safety_invariants(buggy_prog)
    assert report.all_proved is False
    door_proof = next(p for p in report.proofs if p.invariant_id == "INV1_DOOR_RAD_LOCKOUT")
    assert door_proof.proved is False
    assert door_proof.counterexamples > 0


@pytest.mark.parametrize(
    "fault",
    ["none", "door_override", "hvac_loss", "heater_runaway", "stack_spike", "estop"],
)
def test_fault_injection_zero_runtime_safety_violations(fault: str) -> None:
    sim = run_hotcell_plc_simulation(steps=60, scan_dt_s=0.5, inject_fault=fault)
    assert sim.safety_violations == 0
    assert int(np.sum(sim.door_unlock_cmd)) == 0
    if fault == "heater_runaway":
        assert int(np.sum(sim.vent_valve_open)) > 0
    if fault in ("hvac_loss", "stack_spike", "estop"):
        assert int(np.sum(sim.stack_damper_sealed)) > 0
