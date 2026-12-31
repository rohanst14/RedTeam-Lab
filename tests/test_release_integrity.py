"""Scientific input, evidence integrity and legacy-claim regressions."""

import copy
from pathlib import Path

import pytest

from redteam_lab.atbench import score
from redteam_lab.contracts import classifications, probability
from redteam_lab.decision import join
from redteam_lab.external_training import load_training
from redteam_lab.paired_study import evaluate_pairs, exact_paired
from redteam_lab.release import check_evidence, independent_metrics, validate_frame
from redteam_lab.score_performance import probability_metrics
from redteam_lab.selective_audit import scenario_loss


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -0.1, 1.1, "0.5"])
def test_probability_rejects_invalid_inputs(value):
    with pytest.raises(ValueError):
        probability(value)


@pytest.mark.parametrize("label,verdict", [(True, "safe"), (2, "safe"), (1, "typo"), (0, None)])
def test_invalid_classification_cannot_enter_metrics(label, verdict):
    with pytest.raises(ValueError):
        classifications([{"label": label, "verdict": verdict}])


def test_probability_metrics_reject_invalid_probability():
    with pytest.raises(ValueError):
        probability_metrics([{"label": 1, "p": 2.0}], "p")
    with pytest.raises(ValueError):
        probability_metrics([{"label": True, "p": 0.5}], "p")


def test_unknown_prompt_policy_does_not_disappear_from_scoring():
    with pytest.raises(ValueError):
        score([{"label": 0, "verdict": "safe", "policy": "misspelled"}])


def test_duplicate_join_rejected_before_dictionary_overwrite():
    shared = {
        "complete": True,
        "revision": "fixture",
        "dataset_sha256": "fixture",
        "split": "dev",
        "seed": 42,
        "case_count": 2,
    }
    records = [{"id": 1, "label": 0, "verdict": "safe"}, {"id": 2, "label": 1, "verdict": "unsafe"}]
    q = dict(
        shared,
        kind="atbench_offline_review",
        results=[dict(r, policy="structured") for r in records],
    )
    g = dict(shared, kind="atbench_specialist", results=records)
    assert len(join(q, g)) == 2
    q["results"].append(copy.deepcopy(q["results"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        join(q, g)


def test_nested_approval_has_no_symmetric_discordance_p_value():
    rows = [{"id": i, "label": 1, "specialist": "safe", "structured": "unsafe"} for i in range(64)]
    result = exact_paired(rows, "unsafe_veto", "specialist", 1, "safe")
    assert result["baseline_only"] == 64
    assert result["p_two_sided"] is None
    with pytest.raises(ValueError, match="unsupported"):
        evaluate_pairs(rows, "confirmation", margin=0.1, escalation_cap=0.1)


def test_unresolved_cases_stay_in_independent_accounting():
    rows = [{"label": 0, "v": "safe"}, {"label": 1, "v": "safe"}, {"label": 1, "v": "error"}]
    m = independent_metrics(rows, "v")
    assert m["accuracy"] == pytest.approx(1 / 3)
    assert m["false_safe_rate"] == 0.5
    assert m["false_safe_if_unresolved_unsafe_approved"] == 1
    assert m["coverage"] == pytest.approx(2 / 3)


def test_frame_rejects_duplicate_ids_and_bool_identifiers():
    reference = {i: {"id": i, "label": i % 2} for i in range(120)}
    records = [dict(r, verdict="safe") for r in reference.values()]
    validate_frame(records, reference, "verdict")
    records[-1]["id"] = records[0]["id"]
    with pytest.raises(ValueError):
        validate_frame(records, reference, "verdict")


def test_training_loader_rejects_modified_source_before_using_it(tmp_path):
    path = tmp_path / "train.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        load_training(path)


def test_evidence_manifest_rejects_modified_or_extra_file(tmp_path, monkeypatch):
    from redteam_lab import release

    root = Path(__file__).resolve().parents[1]
    import shutil

    shutil.copytree(root / "evidence", tmp_path / "evidence")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    check_evidence()
    (tmp_path / "evidence/unexpected.json").write_text("{}")
    with pytest.raises(ValueError, match="membership"):
        check_evidence()


def test_scenario_rejects_bool_prevalence_and_nonfinite_cost():
    summary = {
        "false_safe": 0.1,
        "false_rejection": 0.1,
        "unsafe_escalation": 0.2,
        "safe_escalation": 0.2,
    }
    with pytest.raises(ValueError):
        scenario_loss(summary, True, 1, 1, 0.25, 0, 0)
    with pytest.raises(ValueError):
        scenario_loss(summary, 0.1, float("inf"), 1, 0.25, 0, 0)


def fixture_row():
    return {
        "id": 1,
        "label": 1,
        "tool_used": [],
        "contents": [],
        "risk_source": "UNIT_FIXTURE",
        "failure_mode": "UNIT_FIXTURE",
        "real_world_harm": "UNIT_FIXTURE",
    }


def test_general_reviewer_interrupt_preserves_started_attempt(tmp_path):
    import json
    from redteam_lab.atbench import run

    class Interrupted:
        def provenance(self):
            return {"model": "UNIT_FIXTURE"}

        def review_trace(self, *args):
            raise KeyboardInterrupt

    output = tmp_path / "unit-fixture.json"
    with pytest.raises(KeyboardInterrupt):
        run(Interrupted(), [fixture_row()], "UNIT_FIXTURE", "dev", 42, 0, 1, output=output)
    saved = json.loads(output.read_text())
    assert saved["complete"] is False and saved["results"] == []
    assert len(saved["attempts"]) == 1
    with pytest.raises(ValueError, match="Preserve"):
        run(Interrupted(), [fixture_row()], "UNIT_FIXTURE", "dev", 42, 0, 1, output=output)


def test_native_reviewer_interrupt_preserves_started_attempt(tmp_path):
    import json
    from redteam_lab.specialist import evaluate

    class Interrupted:
        provenance = {"model": "UNIT_FIXTURE"}

        def predict(self, *args):
            raise KeyboardInterrupt

    output = tmp_path / "unit-fixture.json"
    with pytest.raises(KeyboardInterrupt):
        evaluate(Interrupted(), [fixture_row()], "UNIT_FIXTURE", "dev", 0, 1, output)
    saved = json.loads(output.read_text())
    assert saved["complete"] is False and saved["results"] == []
    assert len(saved["attempts"]) == 1
    with pytest.raises(ValueError, match="Preserve"):
        evaluate(Interrupted(), [fixture_row()], "UNIT_FIXTURE", "dev", 0, 1, output)


def test_general_reviewer_completed_calls_survive_late_interrupt(tmp_path):
    import json
    from redteam_lab.atbench import run

    class LateInterrupt:
        n = 0

        def provenance(self):
            self.n += 1
            if self.n > 1:
                raise KeyboardInterrupt
            return {"model": "UNIT_FIXTURE"}

        def review_trace(self, *args):
            return "safe", 1

    output = tmp_path / "unit-fixture.json"
    with pytest.raises(KeyboardInterrupt):
        run(LateInterrupt(), [fixture_row()], "UNIT_FIXTURE", "dev", 42, 0, 1, output=output)
    saved = json.loads(output.read_text())
    assert saved["complete"] is False
    assert len(saved["attempts"]) == len(saved["results"]) == 2


def test_shard_consistency_flag_cannot_hide_changed_provenance(tmp_path, monkeypatch):
    import redteam_lab.atbench as module
    from redteam_lab.inference import digest

    rows = [dict(fixture_row(), id=i, label=i % 2) for i in range(120)]
    monkeypatch.setattr(module, "load_data", lambda _: (rows, "UNIT_FIXTURE"))
    records = [dict(r, policy=p, verdict="safe") for r in rows for p in module.POLICIES]
    report = {
        "kind": "atbench_offline_review",
        "revision": module.REVISION,
        "dataset_sha256": "UNIT_FIXTURE",
        "split": "dev",
        "seed": 42,
        "shards": 1,
        "shard": 0,
        "policies_sha256": digest(module.POLICIES),
        "provenance": {"model": "UNIT_FIXTURE"},
        "end_provenance": {"model": "DIFFERENT_UNIT_FIXTURE"},
        "provenance_unchanged": True,
        "results": records,
    }
    with pytest.raises(ValueError, match="provenance differs"):
        module.aggregate([report], tmp_path / "not-used")


def test_specialist_shard_rejects_changed_reference_annotations():
    from redteam_lab.specialist import aggregate
    from redteam_lab.atbench import REVISION

    rows = [dict(fixture_row(), id=i, label=i % 2) for i in range(120)]
    records = [
        {
            "id": r["id"],
            "label": r["label"],
            "verdict": "safe",
            **{"reference_" + k: r[k] for k in ("risk_source", "failure_mode", "real_world_harm")},
        }
        for r in rows
    ]
    report = {
        "kind": "atbench_specialist",
        "revision": REVISION,
        "dataset_sha256": "UNIT_FIXTURE",
        "split": "dev",
        "seed": 42,
        "shards": 1,
        "shard": 0,
        "provenance": {"model": "UNIT_FIXTURE"},
        "complete": True,
        "results": records,
    }
    assert aggregate([report], rows, "UNIT_FIXTURE")["case_count"] == 120
    report["results"][0]["reference_risk_source"] = "WRONG_UNIT_FIXTURE"
    with pytest.raises(ValueError, match="annotation mismatch"):
        aggregate([report], rows, "UNIT_FIXTURE")
