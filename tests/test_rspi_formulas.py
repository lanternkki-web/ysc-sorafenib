import numpy as np
import pytest
from scipy.stats import spearmanr

from scripts.compare_rspi_formulas import correlations, potency_weighted_rspi


def test_potency_weighted_score_resolves_the_example_tie():
    assert 90 - 40 == 60 - 10
    assert potency_weighted_rspi(90, 40) == pytest.approx(48.6)
    assert potency_weighted_rspi(60, 10) == pytest.approx(32.4)


def test_potency_weighted_score_range_and_directions():
    assert potency_weighted_rspi(0, 0) == 0
    assert potency_weighted_rspi(100, 0) == 100
    assert potency_weighted_rspi(60, 20) < potency_weighted_rspi(75, 20)
    assert potency_weighted_rspi(60, 20) > potency_weighted_rspi(60, 25)


def test_batched_spearman_handles_ties_and_constant_rows():
    x = np.array([[1, 1, 3, 4], [3, 3, 3, 3]])
    y = np.array([[4, 1, 3, 2], [2, 1, 4, 3]])
    got = correlations(x, y)
    assert got[0] == pytest.approx(spearmanr(x[0], y[0]).statistic)
    assert np.isnan(got[1])
