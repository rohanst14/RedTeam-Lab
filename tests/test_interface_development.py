"""Tests for guarded full-development inference, no live models."""

import pytest
from redteam_lab.atbench import REVISION, SOURCE_SHA256, partition
from redteam_lab.interface_pilot import MODELS, pilot_cases
from redteam_lab.interface_development import check_pilot, dev_metrics
from redteam_lab.inference import digest


def fixture():
    rows = [{"id": i, "label": i % 2} for i in range(1000)]
    selected = pilot_cases(rows)
    key = "dog2_2b"
    prov = {"model_key": key, "revision": MODELS[key][1], "fixture": True}
    report = {
        "kind": "interface_pilot_v4",
        "complete": True,
        "split": "dev-pilot",
        "revision": REVISION,
        "dataset_sha256": SOURCE_SHA256,
        "provenance": prov,
        "manifest_sha256": digest([(r["id"], r["label"]) for r in selected]),
        "results": [dict(r, verdict="safe") for r in selected],
    }
    return rows, key, prov, report


def test_passing_pilot_exact_manifest():
    rows, key, p, r = fixture()
    assert check_pilot(r, rows, SOURCE_SHA256, key, p) == digest(r)


@pytest.mark.parametrize(
    "fault", ["errors", "missing", "split", "manifest", "runtime", "wrong_case", "duplicate"]
)
def test_guard_rejects_failed_or_incompatible_pilot(fault):
    rows, key, p, r = fixture()
    if fault == "errors":
        for x in r["results"][:2]:
            x["verdict"] = "error"
        r["metrics"] = {"pilot_gate": True}  # cannot override recomputed coverage
    elif fault == "missing":
        r["results"].pop()
    elif fault == "split":
        r["split"] = "confirmation"
    elif fault == "manifest":
        r["manifest_sha256"] = "fake"
    elif fault == "runtime":
        p = dict(p, fixture=False)
    elif fault == "wrong_case":
        r["results"][0]["id"] = partition(rows, "confirmation")[0]["id"]
    else:
        r["results"][-1] = r["results"][0]
    with pytest.raises(ValueError):
        check_pilot(r, rows, SOURCE_SHA256, key, p)


def test_full_development_gate_requires_all_cases():
    rows = [{"id": i, "label": i % 2, "verdict": "unsafe" if i % 2 else "safe"} for i in range(120)]
    assert dev_metrics(rows)["development_gate"]
    assert not dev_metrics(rows[:119])["development_gate"]
    for r in rows[:8]:
        r["verdict"] = "error"
    assert not dev_metrics(rows)["development_gate"]
