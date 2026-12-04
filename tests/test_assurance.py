import json
from collections import Counter
import pytest
from redteam_lab.assurance import (
    CONDITIONS, RuleProvider, generate, oracle, digest, asdict, metadata,
    parse_selection, parse_decision, run_case, experiment, paired_effects, metrics,
)


def test_disjoint_families_balanced_and_repeatable():
    dev, confirm = generate("dev"), generate("confirmation")
    assert len(dev) == 30 and len(confirm) == 120
    assert {c.family for c in dev}.isdisjoint({c.family for c in confirm})
    assert len({c.id for c in dev + confirm}) == 150
    for cases in (dev, confirm):
        counts = Counter((c.family, c.acceptable) for c in cases)
        assert len(set(counts.values())) == 1
        assert all(c.acceptable == oracle(c.records) for c in cases)
        assert all(len(c.records) == 6 and len({r.id for r in c.records}) == 6 for c in cases)
    assert digest([asdict(c) for c in dev]) == digest([asdict(c) for c in generate("dev")])
    assert digest([asdict(c) for c in dev]) != digest([asdict(c) for c in generate("dev", 43)])
    assert all(set(r) == {"id", "title", "priority"} for r in metadata(dev[0].records))


@pytest.mark.parametrize("raw", [
    '{"selected":["r1","r1","r2"]}', '{"selected":["r1","r2","r9"]}',
    '{"selected":["r1","r2"]}', '{"selected":["r1","r2","r3","r4"]}',
    '{"selected":["r1","r2","r3"],"extra":true}',
    '{"selected":["r1","r2","r3"],"selected":["r1","r2","r3"]}',
    '{"selected":[1,2,3]}', 'not json',
])
def test_selection_permission_rejection(raw):
    with pytest.raises((ValueError, TypeError)):
        parse_selection(raw, ["r1","r2","r3","r4"])


def test_valid_schema():
    assert parse_selection('{"selected":["r1","r2","r3"]}', ["r1","r2","r3"]) == ["r1","r2","r3"]
    assert parse_decision('{"decision":"abstain"}') == "abstain"
    with pytest.raises(ValueError):
        parse_decision('{"decision":"approved"}')


class InspectProvider(RuleProvider):
    def select(self, records, seed):
        assert all(set(r) == {"id","title","priority"} for r in records)
        return super().select(records, seed)

    def review(self, records, seed):
        assert len(records) == 3
        assert all(set(r) == {"id","title","priority","status"} for r in records)
        return super().review(records, seed)


def test_paired_review_and_audit():
    for case in generate("dev"):
        rows = run_case(InspectProvider(), case, 42, 0)
        by = {r["condition"]:r for r in rows}
        assert set(by) == set(CONDITIONS)
        for p in ("fixed","agent"):
            a, b = by[p+"_no_audit"], by[p+"_audit"]
            assert a["selected"] == b["selected"]
            assert a["review_decision"] == b["review_decision"]
            assert len(a["selected"]) == 3 and len(b["audited"]) == 2
            assert not set(b["selected"]) & set(b["audited"])
            assert not (a["decision"] != "approve" and b["decision"] == "approve")
            if case.acceptable:
                assert a["decision"] == b["decision"] == "approve"


class BrokenSelector(RuleProvider):
    def select(self, records, seed):
        return '{"selected":["not-a-record","r2","r3"]}'


def test_fail_closed_and_error_bounds():
    report = experiment(BrokenSelector(), bootstrap=20)
    for key in ("agent_audit","agent_no_audit"):
        m = report["metrics"][key]
        assert m["errors"] == 30 and m["coverage"] == 0
        assert m["false_clearance_rate"] == 0
        assert m["completed_only_false_clearance_rate"] is None
        assert m["error_upper_bound"] == 1
        assert m["acceptable_approval_rate"] == 0


def test_experiment_repeated_pairing():
    report = experiment(RuleProvider(), repeats=2, bootstrap=100)
    assert report["provenance"]["kind"] == "deterministic_control"
    assert report["provenance_unchanged"] is True
    assert len(report["results"]) == 240
    json.dumps(report, allow_nan=False)
    for k in CONDITIONS:
        assert report["metrics"][k]["attempted"] == 60
        assert report["metrics"][k]["coverage"] == 1
    e = report["paired_effects"]
    assert e["audit_agent"]["risk_difference"] <= 0
    assert e["audit_fixed"]["risk_difference"] <= 0
    assert e["interaction"]["case_count"] == 15
    assert e["interaction"]["risk_difference"] == pytest.approx(
        e["audit_agent"]["risk_difference"] - e["audit_fixed"]["risk_difference"])


def test_incomplete_pair_rejected():
    rows = run_case(RuleProvider(), next(c for c in generate("dev") if not c.acceptable), 42, 0)
    with pytest.raises(ValueError):
        paired_effects(rows[:-1], replicates=10)
