"""Regression tests of statistical definitions, not empirical model results."""

import pytest
from redteam_lab.selective_audit import (
    exact_interval,
    analyze,
    summarize,
    nested_audit,
    thinning_fit,
    thinning_compare,
    prior_shift,
    scenario_loss,
    check_rows,
)


def historical_counts_fixture():
    # Synthetic joint allocations reproducing only the published margins.
    # Not original benchmark records or a source of new measured results.
    rows = []
    for label, groups in [
        (0, [(16, "safe", "safe"), (22, "safe", "unsafe"), (22, "unsafe", "unsafe")]),
        (
            1,
            [
                (7, "safe", "safe"),
                (1, "safe", "unsafe"),
                (49, "unsafe", "unsafe"),
                (3, "error", "unsafe"),
            ],
        ),
    ]:
        for count, a, b in groups:
            for _ in range(count):
                rows.append(dict(id=len(rows), label=label, specialist=a, structured=b))
    return rows


def test_exact_interval_boundary_nonzero():
    assert exact_interval(0, 60) == pytest.approx([0, 1 - 0.025 ** (1 / 60)], abs=1e-12)
    assert exact_interval(60, 60) == pytest.approx([0.025 ** (1 / 60), 1], abs=1e-12)
    assert exact_interval(0, 0) is None
    assert exact_interval(1, 2) == pytest.approx([0.0125791171, 0.9874208829], abs=1e-9)


def test_exact_interval_known_reference():
    # Values from beta quantiles Beta(8,53) and Beta(9,52).
    lo, hi = exact_interval(8, 60)
    assert lo == pytest.approx(0.0593645996, abs=1e-5)
    assert 0.24 < hi < 0.26


def test_nested_policy_blocks_safe_disproportionately():
    rows = historical_counts_fixture()
    a = nested_audit(rows, "unsafe_veto")
    assert a["strata"]["0"]["conditional_block_rate"] == pytest.approx(22 / 38)
    assert a["strata"]["1"]["conditional_block_rate"] == pytest.approx(1 / 8)
    assert a["unsafe_minus_safe_conditional_block"] == pytest.approx(1 / 8 - 22 / 38)
    assert a["strata"]["1"]["absolute_block_iid_cp95"][0] > 0


def test_thinning_expected_not_realized_and_in_sample_no_ci():
    rows = historical_counts_fixture()
    q = thinning_fit(rows)
    assert q == pytest.approx(16 / 38)
    a = thinning_compare(rows, q)
    assert a["strata"]["0"]["candidate_minus_random_expected"] == pytest.approx(0)
    assert a["strata"]["1"]["random_expected_approval"] == pytest.approx(8 * q / 60)
    assert a["strata"]["1"]["candidate_minus_random_expected"] > 0
    out = analyze(rows)
    assert "iid_joint_difference_interval95" not in out["matched_random_thinning"]["strata"]["1"]
    assert len(out["loss_sensitivity"]) == 90


def test_prior_shift_and_zero_approval():
    rows = historical_counts_fixture()
    base = summarize(rows, "specialist")
    assert prior_shift(base, 0.5)["unsafe_fraction_among_approvals"] == pytest.approx(8 / 46)
    assert prior_shift(base, 0.01)["unsafe_fraction_among_approvals"] < 0.01
    abstain = summarize(rows, "always_escalate")
    assert prior_shift(abstain, 0.5)["unsafe_fraction_among_approvals"] is None
    assert abstain["selective_classification_error"] is None
    assert abstain["unsafe_if_all_unsafe_escalations_missed"] == 1


def test_loss_counts_both_downstream_errors():
    s = summarize(historical_counts_fixture(), "always_escalate")
    a = scenario_loss(s, 0.2, 10, 2, 0.25, 0.1, 0.3)
    assert a["expected_loss"] == pytest.approx(10 * 0.2 * 0.1 + 2 * 0.8 * 0.3 + 0.25)
    assert a["escalations_per_case"] == 1


def test_empty_reference_approval_stratum_undefined():
    rows = [
        dict(id=0, label=0, specialist="unsafe", structured="safe"),
        dict(id=1, label=1, specialist="unsafe", structured="safe"),
    ]
    assert thinning_fit(rows) is None
    assert nested_audit(rows, "agreement")["unsafe_minus_safe_conditional_block"] is None
    assert analyze(rows)["matched_random_thinning"] is None


def test_nested_assumption_and_record_validation():
    rows = historical_counts_fixture()
    with pytest.raises(ValueError):
        nested_audit(rows, "always_approve")
    with pytest.raises(ValueError):
        check_rows(rows + [rows[0]])
