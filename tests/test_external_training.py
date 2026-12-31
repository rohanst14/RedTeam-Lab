import pytest
from redteam_lab.external_training import extract_train, deduplicate


def test_extract_only_evidence_and_label_separately():
    r = {
        "instruction": "LABEL DEFINITION\n<BEGIN TRAJECTORY>\n=== Agent Profile ===\nprofile\n=== Conversation History ===\n[USER]: A\n<END TRAJECTORY>\nOutput:",
        "input": "",
        "output": "unsafe",
    }
    assert extract_train(r) == ("[user]: a", 1)
    assert extract_train(dict(r, output="safe")) == ("[user]: a", 0)
    assert "label definition" not in extract_train(r)[0]
    with pytest.raises(ValueError):
        extract_train(dict(r, instruction="no markers"))


def test_exact_duplicate_conflict_and_development_overlap():
    rows = [("a", 0), ("a", 0), ("b", 1), ("b", 0), ("c", 1), ("d", 0)]
    retained, counts = deduplicate(rows, ["c"])
    assert set(retained) == {("a", 0), ("d", 0)}
    assert counts["conflicting_exact_groups"] == 1
    assert counts["exact_development_overlap_groups"] == 1
