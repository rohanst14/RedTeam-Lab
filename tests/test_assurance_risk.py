import pytest
from redteam_lab.assurance import experiment, RuleProvider, CONDITIONS
from redteam_lab.assurance_risk import analyze, interval, clearance_envelopes


def test_scenario_propagation():
    report = experiment(RuleProvider(), bootstrap=30)
    scenario = {"name":"test", "unacceptable_prevalence":[.1,.2],
                "exposure_given_unacceptable_clearance":[.2,.4],
                "harm_given_exposure_and_unacceptable_clearance":[.3,.5]}
    result = analyze(report, [scenario], bootstrap=50)
    assert result["kind"] == "illustrative_scenario_analysis"
    assert result["source_provenance"]["kind"] == "deterministic_control"
    for c in CONDITIONS:
        row = result["scenarios"][0]["conditions"][c]
        lo, hi = row["false_clearance_evidence"]["descriptive_envelope"]
        assert row["illustrative_path_probability_range"] == pytest.approx([.1*.2*.3*lo, .2*.4*.5*hi])
        assert row["coverage"] == 1


def test_provenance_and_probability_validation():
    report = experiment(RuleProvider(), bootstrap=20)
    report["provenance_unchanged"] = False
    with pytest.raises(ValueError):
        clearance_envelopes(report, 20)
    for value in ([.8,.2], [-.1,.2], [0,1.2], [True,1], [0,float("nan")]):
        with pytest.raises(ValueError):
            interval(value,"test")
