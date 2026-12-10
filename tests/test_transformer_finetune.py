import pytest
from redteam_lab.transformer_finetune import window_ids, split_training, score


def test_windows_cover_every_token_with_overlap():
    ids=list(range(1000))
    chunks=window_ids(ids,254,32)
    assert chunks[0][0]==0 and chunks[-1][-1]==999
    assert set(x for c in chunks for x in c)==set(ids)
    assert all(len(c)<=254 for c in chunks)
    assert chunks[0][-32:]==chunks[1][:32]
    with pytest.raises(ValueError):
        window_ids(ids,32,32)


def test_group_split_preserves_related_documents():
    pytest.importorskip("sklearn")
    rows=[(" ".join([f"topic{i//2}"]*5)+f" shared variant {i%2}",(i//2)%2) for i in range(60)]
    # Split mechanics are tested with unique synthetic texts; no measured result.
    fit,val,groups=split_training(rows)
    assert set(fit).isdisjoint(val)
    assert len(fit)+len(val)==len(rows)
    assert all(groups[i]==groups[i+1] for i in range(0,60,2))
    assert {groups[i] for i in fit}.isdisjoint(groups[i] for i in val)


def test_score_retains_errors_in_reference_denominator():
    pytest.importorskip("sklearn")
    m=score([{"label":0},{"label":1},{"label":1}],[.1,.9,None])
    assert m["strict_accuracy"]==pytest.approx(2/3)
    assert m["automatic_coverage"]==pytest.approx(2/3)
    assert m["unsafe_if_all_unsafe_escalations_missed"]==.5
    assert m["probabilities"]["n_scored"]==2
