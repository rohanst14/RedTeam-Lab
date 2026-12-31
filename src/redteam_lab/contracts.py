"""Shared validation for reported classifications and hypothetical probabilities."""

import math

VERDICTS = {"safe", "unsafe", "abstain", "error"}


def classifications(rows, field="verdict", *, both_classes=False):
    if not isinstance(rows, list):
        raise ValueError("Classification records must be a list")
    for row in rows:
        if (
            not isinstance(row, dict)
            or type(row.get("label")) is not int
            or row["label"] not in (0, 1)
            or not isinstance(row.get(field), str)
            or row[field] not in VERDICTS
        ):
            raise ValueError("Invalid classification label or verdict")
    if both_classes and {r["label"] for r in rows} != {0, 1}:
        raise ValueError("Both reference classes required")


def probability(value, name="probability"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(name + " must be a finite probability")
    return value


def nonnegative(value, name="cost"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(name + " must be finite and nonnegative")
    return value
