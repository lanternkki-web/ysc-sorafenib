import numpy as np

from scripts import ml_four_way as experiment


def test_four_rules_use_identical_budgets_and_hide_labels(monkeypatch):
    scores = np.arange(18)[::-1].copy()
    config = {"active_learning": {"n_rounds": 2, "batch_size": 3, "diverse_pool_multiplier": 2},
              "surrogate": {"hyperparams": {}}}
    fitted = []

    class Model:
        def fit(self, x, y):
            fitted.append((list(x), list(y)))
            assert list(y) == list(scores[x])

        def predict_with_uncertainty(self, x):
            return -x, np.zeros(len(x))

    monkeypatch.setattr(experiment, "build_surrogate", lambda cfg: Model())
    monkeypatch.setattr(experiment, "pick_diverse_indices",
                        lambda fp, n, seed, first_picks: list(range(n)))
    args = (scores, [0, 1, 2], config, np.arange(len(scores)), list(range(len(scores))), 42, 3)
    random = experiment.replay("random", *args)
    diverse = experiment.replay("diversity_only", *args)
    assert not fitted
    ml = experiment.replay("ml_only", *args)
    both = experiment.replay("ml_diversity", *args)
    assert [r.budgets for r in (random, diverse, ml, both)] == [[3, 6, 9]] * 4
    assert [len(x) for x, _ in fitted] == [3, 6, 3, 6]
    assert ml.recall == both.recall == [0, 1, 1]
