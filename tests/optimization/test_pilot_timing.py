import json

import pytest

from lawless.optimization.pilot_adapter import PilotAdapter
from lawless.optimization.pilot_timing import PilotTimingAdapter


def make_adapter(tmp_path):
    adapter = PilotTimingAdapter.__new__(PilotTimingAdapter)
    adapter.timing_path = tmp_path / "timing.jsonl"
    adapter._evaluation_context = None
    return adapter


def read_records(adapter):
    if not adapter.timing_path.exists():
        return []
    return [
        json.loads(line)
        for line in adapter.timing_path.read_text().splitlines()
    ]


def test_search_context_record_fields(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)

    monkeypatch.setattr(
        PilotAdapter,
        "run_episode",
        lambda self, vector, seed: {"seed": seed, "success": True},
    )

    adapter.set_evaluation_context(
        candidate_id="candidate-001",
        phase="search",
        method="GA",
        generation=0,
    )

    result = adapter.run_episode([1.0], 11)

    assert result == {"seed": 11, "success": True}

    records = read_records(adapter)
    assert len(records) == 1
    record = records[0]

    assert record["candidate_id"] == "candidate-001"
    assert record["phase"] == "search"
    assert record["method"] == "GA"
    assert record["generation"] == 0
    assert record["seed"] == 11
    assert record["status"] == "returned"
    assert record["elapsed_seconds"] >= 0
    assert record["error"] is None


def test_heldout_context_generation_is_none(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)

    monkeypatch.setattr(
        PilotAdapter,
        "run_episode",
        lambda self, vector, seed: {"seed": seed},
    )

    adapter.set_evaluation_context(
        candidate_id="heldout-001",
        phase="heldout",
        method="GA",
        generation=None,
    )

    adapter.run_episode([1.0], 101)

    record = read_records(adapter)[0]
    assert record["candidate_id"] == "heldout-001"
    assert record["phase"] == "heldout"
    assert record["generation"] is None
    assert record["seed"] == 101


def test_context_clears_after_successful_evaluate_scope(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)

    monkeypatch.setattr(
        PilotAdapter,
        "run_episode",
        lambda self, vector, seed: {"seed": seed},
    )

    adapter.set_evaluation_context(
        candidate_id="c1",
        phase="search",
        method="GA",
        generation=0,
    )

    adapter.run_episode([1.0], 11)
    adapter.clear_evaluation_context()

    assert adapter._evaluation_context is None


def test_context_clears_after_exception_in_evaluate_scope(tmp_path):
    adapter = make_adapter(tmp_path)

    adapter.set_evaluation_context(
        candidate_id="c1",
        phase="search",
        method="GA",
        generation=0,
    )

    with pytest.raises(RuntimeError, match="simulated evaluation failure"):
        try:
            raise RuntimeError("simulated evaluation failure")
        finally:
            adapter.clear_evaluation_context()

    assert adapter._evaluation_context is None


def test_episode_error_is_recorded_and_reraised(tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path)

    def fail(self, vector, seed):
        raise RuntimeError("simulated episode failure")

    monkeypatch.setattr(PilotAdapter, "run_episode", fail)

    adapter.set_evaluation_context(
        candidate_id="c1",
        phase="search",
        method="GA",
        generation=0,
    )

    with pytest.raises(RuntimeError, match="simulated episode failure"):
        adapter.run_episode([1.0], 11)

    record = read_records(adapter)[0]
    assert record["status"] == "error"
    assert record["error"]["type"] == "RuntimeError"
    assert record["error"]["message"] == "simulated episode failure"
    assert record["candidate_id"] == "c1"


def test_run_episode_without_context_rejected(tmp_path):
    adapter = make_adapter(tmp_path)

    with pytest.raises(RuntimeError, match="without evaluation context"):
        adapter.run_episode([1.0], 11)

    assert read_records(adapter) == []


def test_invalid_phase_rejected(tmp_path):
    adapter = make_adapter(tmp_path)

    with pytest.raises(ValueError, match="Invalid evaluation phase"):
        adapter.set_evaluation_context(
            candidate_id="c1",
            phase="invalid",
            method="GA",
            generation=0,
        )


def test_context_cannot_be_set_twice_without_clear(tmp_path):
    adapter = make_adapter(tmp_path)

    adapter.set_evaluation_context(
        candidate_id="c1",
        phase="search",
        method="GA",
        generation=0,
    )

    with pytest.raises(RuntimeError, match="already active"):
        adapter.set_evaluation_context(
            candidate_id="c2",
            phase="search",
            method="GA",
            generation=1,
        )