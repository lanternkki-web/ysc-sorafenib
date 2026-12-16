import math

import pytest

from scripts.h1_interval_panel import combine, ic50_bounds
from src.rank_results import reference_affinities


@pytest.mark.parametrize("relation,expected", [
    ("=", (7, 7)), ("<", (7, math.inf)), ("<=", (7, math.inf)),
    (">", (-math.inf, 7)), (">=", (-math.inf, 7)),
])
def test_decreasing_log_scale_reverses_ic50_bounds(relation, expected):
    assert ic50_bounds(100, relation) == expected


def test_replicate_envelope_keeps_disagreement_and_excludes_rejected_assays():
    records = [("A", 5, 5, "CC"), ("B", 7, math.inf, "CC"), ("C", 1, 1, "CC")]
    assert combine(records, {"A", "B"}) == (5, math.inf, "A|B", {"CC"})
    assert combine(records, set()) is None


def test_holdout_membership_takes_priority_over_stored_reference_label():
    data = {1: dict(inchikey="A", affinity=-7, source="reference"),
            2: dict(inchikey="B", affinity=-8, source="reference"),
            3: dict(inchikey="C", affinity=-9, source="validation")}
    assert reference_affinities(data) == [-7, -8]
    assert reference_affinities(data, {"B", "C"}) == [-7]
