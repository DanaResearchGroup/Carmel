"""Case-1 contract revision 3: every OH* ignition row is scored at its d/dt max.

The appended FFCM-1 OH*/CH* chemistry has reversible quenching (OH* + M <=> OH + M), so after
ignition OH* settles on a flat equilibrium plateau. The global maximum of that plateau is set by
integrator-level wiggles, so the stored Shen 2009 ``max`` criterion picks a time 38-1384x after
the main ignition. Revision 3 scores every OH* row by the steepest rise instead, and records the
stored criterion beside the applied one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from carmel.benchmarks import cantera_worker as worker
from carmel.benchmarks import n_heptane
from carmel.benchmarks.holdout_intervals import idt_separation
from carmel.benchmarks.revision import verify_revision
from carmel.benchmarks.schema import validate_contract_json

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "benchmarks" / "n-heptane-low-t" / "contract.json"
CRITERIA = ["max", "d/dt max", "1/2 max", "d/dt max extrapolated"]
OLD_CRITERION = "exact_target_and_source_definition_t3_v1"
NEW_CRITERION = "exact_target_and_source_definition_t3_v2_ohstar_ddt"
# Byte SHA-256 of the revision-2 contract file that revision 3 replaces.
REV2_FILE_SHA256 = "8aa0c73cbfc59731655fcf5322cdd6b5ed119f8ab25a603b14557683933250d2"
REV1_FILE_SHA256 = "7cd90d0594f645257b4d268c0b6c21a74429a8e32e80686c2894e20d394c94e5"
REV2_SECONDARY_IDT = (
    "Mean over scored holdout IDT points of abs(log10(tau_sim/tau_exp)); both delays finite and strictly "
    "positive in identical units and using the stored ignition definition. Smaller is better. Weight points "
    "equally; never histories or duplicated reaction entries."
)
MAIN_RISE_S = 5e-4
LATE_WIGGLE_S = 0.4


def _group_a_trace() -> tuple[list[float], list[float]]:
    """A main OH* rise at 0.5 ms, then a flat plateau to 1 s whose highest wiggle sits at 0.4 s."""
    times = [i * 1e-6 for i in range(1000)] + [1e-3 + i * (1.0 - 1e-3) / 2000 for i in range(1, 2001)]
    values = []
    for t in times:
        rise = 1e-6 / (1 + math.exp(-(t - MAIN_RISE_S) / 1e-5))
        wiggle = 1e-4 * math.sin(t * 977.0) * math.exp(-t)  # sub-0.01 % integrator-level noise
        bump = 3e-4 * math.exp(-(((t - LATE_WIGGLE_S) / 2e-3) ** 2))  # the highest wiggle, late
        values.append(rise * (1 + (wiggle + bump if t > 2e-3 else 0.0)))
    return times, values


def _stub_row(monkeypatch: pytest.MonkeyPatch, times: list[float], values: list[float]) -> None:
    gas = SimpleNamespace(species_names=["OH*", "CH*", "OH", "H2"], TPX=None)
    monkeypatch.setitem(sys.modules, "cantera", SimpleNamespace(Solution=lambda _: gas))
    monkeypatch.setattr(worker, "integrate_idt_trace", lambda *a: (times, values, [800.0, 3000.0], 100))
    monkeypatch.setattr(worker, "resolve_ignition_target", lambda target, names: target)


def _row(target: str, criterion: str) -> dict[str, Any]:
    return {
        "row_id": "n-heptane/Shen 2009/st_shen_2009-6.yaml:0",
        "temperature_k": 788.0,
        "pressure_pa": 5.0e6,
        "composition": {"NC7H16": 0.01874, "O2": 0.2062, "N2": 0.77506},
        "ignition_target": target,
        "ignition_type": criterion,
    }


def test_group_a_plateau_trace_picks_steep_rise_for_ohstar(monkeypatch: pytest.MonkeyPatch) -> None:
    times, values = _group_a_trace()
    # Today's fault, documented: the stored `max` lands on the late plateau wiggle.
    assert worker.source_defined_idt(times, values, "max") == pytest.approx(LATE_WIGGLE_S, abs=5e-3)
    assert worker.source_defined_idt(times, values, "d/dt max") == pytest.approx(MAIN_RISE_S, abs=2e-6)
    _stub_row(monkeypatch, times, values)
    scope, result = worker._simulate_idt_row("fake.yaml", _row("OH*", "max"))
    assert scope == "row"
    assert result["status"] == "ok", result
    assert result["ignition_delay_s"] == pytest.approx(MAIN_RISE_S, abs=2e-6)
    assert result["source_ignition_type"] == "max"
    assert result["applied_ignition_type"] == "d/dt max"


@pytest.mark.parametrize("target", ["OH*", "OHV"])
@pytest.mark.parametrize("criterion", CRITERIA)
def test_ohstar_any_stored_criterion_is_scored_by_ddt_max(
    monkeypatch: pytest.MonkeyPatch, target: str, criterion: str
) -> None:
    assert worker.applied_ignition_type(target, criterion) == "d/dt max"
    times, values = _group_a_trace()
    _stub_row(monkeypatch, times, values)
    _, result = worker._simulate_idt_row("fake.yaml", _row(target, criterion))
    assert result["status"] == "ok", result
    assert result["source_ignition_type"] == criterion
    assert result["applied_ignition_type"] == "d/dt max"
    assert result["ignition_delay_s"] == worker.source_defined_idt(times, values, "d/dt max")


@pytest.mark.parametrize("target", ["OH", "pressure", "temperature", "CH*", "CHV", "H2"])
@pytest.mark.parametrize("criterion", CRITERIA)
def test_non_ohstar_targets_keep_stored_criterion(monkeypatch: pytest.MonkeyPatch, target: str, criterion: str) -> None:
    assert worker.applied_ignition_type(target, criterion) == criterion
    times = [i / 10 for i in range(10)]
    values = [0.0, 0.0, 0.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0]
    _stub_row(monkeypatch, times, values)
    _, result = worker._simulate_idt_row("fake.yaml", _row(target, criterion))
    assert result["status"] == "ok", result
    assert result["source_ignition_type"] == criterion
    assert result["applied_ignition_type"] == criterion
    assert result["ignition_delay_s"] == worker.source_defined_idt(times, values, criterion)


def test_lock_carries_new_criterion_name() -> None:
    lock = worker.simulation_lock(3600, "test")
    assert worker.IDT_CRITERION == NEW_CRITERION
    assert lock["idt"]["criterion"] == NEW_CRITERION
    assert lock["idt"]["criterion_by_target"] == {"OH*": "d/dt max"}
    assert worker.IDT_CRITERION_BY_TARGET == {"OH*": "d/dt max"}


def _old_lock() -> dict[str, Any]:
    lock = worker.simulation_lock(3600, "test")
    lock["idt"]["criterion"] = OLD_CRITERION
    lock["idt"].pop("criterion_by_target", None)
    return lock


def _sha(document: Any) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _old_report_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """A deterministic pre-revision report pair in the saved t3_v1 shape (no applied criterion)."""
    lock = _old_lock()
    reports = []
    for mechanism, factor in (("v_old", 1.9), ("v_new", 1.2)):
        rows = []
        for i in range(24):
            target = "pressure" if i < 6 else "OH*" if i < 14 else "CH*"
            rows.append(
                {
                    "row_id": f"r{i}",
                    "ignition_target": target,
                    "ignition_type": "max" if target == "OH*" else "d/dt max",
                    "experimental_s": 1e-3 * (1 + i / 7),
                    "ignition_delay_s": None if i == 20 else 1e-3 * (1 + i / 7) * factor ** math.sin(i + factor),
                    "temperature_k": 700.0 + 15 * i,
                    "temperature_band": "below_750" if i < 4 else "750_to_900" if i < 14 else "above_900",
                    "group": "RCM-ideal" if i < 6 else "shock-tube",
                    "reason": "source_delay_outside_horizon" if i == 20 else None,
                }
            )
        reports.append(
            {
                "mechanism_key": mechanism,
                "simulation_lock": lock,
                "simulation_lock_sha256": _sha(lock),
                "holdout_fingerprint": {"sha256": "frozen"},
                "row_results": rows,
            }
        )
    return reports[0], reports[1]


# idt_separation(*_old_report_pair()) computed by the pre-revision code at b158890 (10 000
# replicates, seed 20261018), without bootstrap.numpy_version, which records the installed
# version; any digit that moves changes this canonical digest.
OLD_PAIR_SEPARATION_SHA256 = "47baa181d98ff63be82ac5bc839955621da43129172cf8a67163dea6be922997"


def test_old_lock_name_identifies_old_reports_unrejudged() -> None:
    old, new = _old_report_pair()
    assert old["simulation_lock"]["idt"]["criterion"] == OLD_CRITERION
    # The old lock is a different identity: no old checkpoint row resumes under the new rule.
    assert old["simulation_lock_sha256"] != worker.simulation_lock_sha256(3600, "test")
    row = {**_row("OH*", "max"), "row_id": "point"}
    assert worker.checkpoint_fingerprint("m", row, old["simulation_lock_sha256"], "") != worker._row_fingerprint(
        "m", row, 3600, "test"
    )
    # Old reports are compared as they were scored, to every digit; nothing re-picks them.
    before = copy.deepcopy((old, new))
    result = idt_separation(old, new)
    assert (old, new) == before
    assert result["bootstrap"].pop("numpy_version") == np.__version__
    assert _sha(result) == OLD_PAIR_SEPARATION_SHA256
    # An old report cannot be paired with a report scored under the new rule.
    current = copy.deepcopy(new)
    current["simulation_lock"] = worker.simulation_lock(3600, "test")
    current["simulation_lock_sha256"] = worker.simulation_lock_sha256(3600, "test")
    with pytest.raises(ValueError, match="different simulation locks"):
        idt_separation(old, current)


def test_paired_reports_must_agree_on_the_applied_criterion() -> None:
    old, new = _old_report_pair()
    for report in (old, new):
        for row in report["row_results"]:
            row["applied_ignition_type"] = worker.applied_ignition_type(row["ignition_target"], row["ignition_type"])
    assert idt_separation(old, new)["primary"] == idt_separation(*_old_report_pair())["primary"]
    new["row_results"][7]["applied_ignition_type"] = "max"
    with pytest.raises(ValueError, match="different frozen IDT observation"):
        idt_separation(old, new)


def _rev2_document(document: dict[str, Any]) -> dict[str, Any]:
    """Undo revision 3 exactly: restore its predecessor record and scoring text."""
    previous = copy.deepcopy(document)
    revision = previous.pop("revision")
    previous["scoring"]["secondary_idt"] = REV2_SECONDARY_IDT
    previous["scoring"].pop("ohstar_ignition_criterion")
    previous["revision"] = revision["previous_revision"]
    return previous


def test_contract_digest_refuses_change_until_revision3_recorded(tmp_path: Path) -> None:
    raw = CONTRACT.read_bytes()
    document = json.loads(raw)
    contract = n_heptane.load_contract(CONTRACT)
    assert contract.revision.number == 3
    assert validate_contract_json(raw).revision.number == 3
    assert contract.revision.previous_contract_sha256 == REV2_FILE_SHA256
    assert "2026-11-28" in contract.revision.reason and "d/dt max" in contract.revision.reason
    # The chain: rev 3 -> the exact rev-2 bytes -> rev 2's own predecessor.
    rev2 = _rev2_document(document)
    assert hashlib.sha256((json.dumps(rev2, indent=2) + "\n").encode()).hexdigest() == REV2_FILE_SHA256
    assert rev2["revision"]["number"] == 2
    assert rev2["revision"]["previous_contract_sha256"] == REV1_FILE_SHA256
    # The new scoring content with only the revision-2 record is an unrecorded change.
    unrecorded = copy.deepcopy(document)
    unrecorded["revision"] = copy.deepcopy(rev2["revision"])
    with pytest.raises(ValueError, match="UNRECORDED"):
        verify_revision(json.dumps(unrecorded))
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(unrecorded))
    with pytest.raises(ValueError):
        n_heptane.load_contract(path)
    for edit in ("reason", "previous_contract_sha256"):
        modified = copy.deepcopy(document)
        modified["revision"][edit] = "unrecorded"
        with pytest.raises(ValueError, match="UNRECORDED"):
            verify_revision(json.dumps(modified))
    modified = copy.deepcopy(document)
    modified["revision"]["previous_revision"]["reason"] += " edited"
    with pytest.raises(ValueError, match="UNRECORDED"):
        verify_revision(json.dumps(modified))
    for criterion in ("max", "1/2 max", None):
        modified = copy.deepcopy(document)
        if criterion is None:
            del modified["scoring"]["ohstar_ignition_criterion"]
        else:
            modified["scoring"]["ohstar_ignition_criterion"] = criterion
        with pytest.raises(ValueError):
            validate_contract_json(json.dumps(modified))


def test_contract_and_worker_ohstar_rule_agree() -> None:
    contract = n_heptane.load_contract(CONTRACT)
    assert contract.scoring.ohstar_ignition_criterion == worker.IDT_CRITERION_BY_TARGET["OH*"]
    assert "OH*" in contract.scoring.secondary_idt and "d/dt max" in contract.scoring.secondary_idt
