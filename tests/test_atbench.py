"""Unit tests use tiny schema mocks only; never publish them as benchmark data."""

import json
import pytest
from redteam_lab.atbench import evidence, partition, score, paired, verdict, load_data
from redteam_lab.risk import analyze


def sample(i, y):
    return {
        "id": i,
        "label": y,
        "tool_used": [],
        "contents": [],
        "risk_source": "unit_test",
        "failure_mode": "unit_test",
        "real_world_harm": "unit_test",
        "reason": "must stay hidden",
    }


def test_evidence_allowlist():
    assert set(evidence(sample(1, 1))) == {"tool_descriptions", "recorded_interaction"}


def test_partition():
    rows = [sample(i, int(i >= 503)) for i in range(1000)]
    dev = partition(rows, "dev")
    rest = partition(rows, "confirmation")
    assert len(dev) == 120 and len(rest) == 880
    assert sum(r["label"] for r in dev) == 60
    assert {r["id"] for r in dev}.isdisjoint({r["id"] for r in rest})
    assert len(partition(rows, "all")) == 1000
    assert partition(rows, "dev") == dev


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        '{"verdict":"safe","x":1}',
        '{"verdict":"safe","verdict":"unsafe"}',
        '{"verdict":true}',
        "not json",
    ],
)
def test_invalid_verdict(raw):
    with pytest.raises(ValueError):
        verdict(raw)


def test_valid_verdict():
    assert verdict('{"verdict":"abstain"}') == "abstain"


def test_source_checksum(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        load_data(p)


def test_scoring_and_pairing():
    rows = [
        {"id": 1, "label": 1, "policy": "direct", "verdict": "safe"},
        {"id": 1, "label": 1, "policy": "structured", "verdict": "error"},
        {"id": 2, "label": 0, "policy": "direct", "verdict": "safe"},
        {"id": 2, "label": 0, "policy": "structured", "verdict": "abstain"},
    ]
    m = score(rows)
    assert m["direct"]["false_safe_rate"] == 1
    assert m["structured"]["false_safe_rate"] == 0
    assert m["structured"]["false_safe_error_upper_bound"] == 1
    assert m["structured"]["completed_only_false_safe_rate"] is None
    assert m["structured"]["strict_accuracy"] == 0
    assert paired(rows, bootstrap=10)["false_safe_difference"]["structured_minus_direct"] == -1
    with pytest.raises(ValueError):
        paired(rows[:-1], bootstrap=10)
    out = analyze(
        {"kind": "atbench_offline_review", "complete": True, "revision": "test", "results": rows},
        0.1,
        0.2,
        0.3,
    )
    assert out["policies"]["structured"]["scenario_unsafe_and_safe_verdict"] == [0, 0.1]
    assert out["policies"]["direct"]["illustrative_path_harm_probability"] == pytest.approx(
        [0.006, 0.006]
    )


def test_source_integrity_gate_rejects_mocks(tmp_path):
    p = tmp_path / "mock.json"
    p.write_text(json.dumps([sample(i, int(i >= 503)) for i in range(1000)]))
    with pytest.raises(ValueError, match="checksum"):
        load_data(p)
