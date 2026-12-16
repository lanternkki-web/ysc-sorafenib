import numpy as np

from scripts.top20_second_docking import next_batch, replay, summarize, top_indices


def test_query_policies_only_select_unobserved_rows():
    first = np.arange(40.0)
    observed = np.where(first < 10, 40 - first, np.nan)
    for method in ("random", "first_score", "predicted_score", "near_cutoff", "crossing_probability"):
        selected = next_batch(method, first[::-1], first, observed, [], 8, np.random.default_rng(5), 5)
        assert len(set(selected)) == 8
        assert np.isnan(observed[selected]).all()


def test_full_budget_recovers_oracle_with_all_hits_confirmed():
    first = np.arange(40.0)
    craf = np.roll(first, 10)
    second = first[::-1]
    curve = replay("predicted_score", craf, first, second, [], np.arange(8), [8, 40], 5, 5)
    assert curve[-1] == (20, 20)
    assert len(set(top_indices(craf - (first + second) / 2))) == 20


def test_failed_target_is_retained_in_first_budget_report():
    summary = summarize([[(15, 10), (16, 11)], [(13, 11), (15, 12)]], [60, 80])
    assert summary["first_budget_to_16"] == [80, None]
    assert summary["seeds_reaching_16"] == 1
