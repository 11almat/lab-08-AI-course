"""The trainer must reproduce run_q_learning, and splitting a run must not change the table."""

import numpy as np
import pytest

from shoplearn import GAMMA
from shoplearn.lab08_core import run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, Trainer


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``run_q_learning`` builds. It returns only a policy, so catch ``q`` on the way."""
    seen = {}

    def spying_update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, spying_update,
                   alpha=settings.alpha, alpha_half_life=settings.half_life,
                   epsilon=settings.epsilon)
    return seen["q"]


SETTINGS = [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=3),
    Settings(fee=50, seed=11, alpha=0.3, half_life=float("inf"), epsilon=0.1),
    Settings(fee=200, seed=5, alpha=1.0, half_life=7.0, epsilon=0.0),
    Settings(fee=500, seed=2, epsilon=1.0),
]


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("days", [1, 99, 100, 101, 1234])
def test_fresh_training_matches_run_q_learning(settings, days):
    trainer = Trainer.fresh(settings)
    trainer.train(days)
    assert np.array_equal(trainer.q, reference_q(settings, days))
    assert trainer.days_trained == days


@pytest.mark.parametrize("settings", SETTINGS[:3])
@pytest.mark.parametrize("first,second", [(1, 1), (99, 2), (100, 100), (101, 399), (250, 1)])
def test_two_sessions_equal_one(settings, first, second):
    split = Trainer.fresh(settings)
    split.train(first)
    split.train(second)
    whole = Trainer.fresh(settings)
    whole.train(first + second)
    assert np.array_equal(split.q, whole.q)
    assert np.array_equal(split.visits, whole.visits)


def test_many_small_sessions_equal_one_long_one():
    settings = Settings(fee=200, seed=8)
    split = Trainer.fresh(settings)
    for days in [3, 97, 1, 50, 49, 200, 600]:
        split.train(days)
    whole = Trainer.fresh(settings)
    whole.train(1000)
    assert np.array_equal(split.q, reference_q(settings, 1000))
    assert np.array_equal(whole.q, split.q)


@pytest.mark.parametrize("bad", [
    dict(fee=-1, seed=0), dict(fee=0, seed=-1), dict(fee=0, seed=0, alpha=0.0),
    dict(fee=0, seed=0, alpha=1.5), dict(fee=0, seed=0, half_life=0.0),
    dict(fee=0, seed=0, half_life=float("nan")), dict(fee=0, seed=0, epsilon=-0.1),
    dict(fee=0, seed=0, epsilon=1.1), dict(fee=1.5, seed=0),
])
def test_settings_reject_values_out_of_range(bad):
    with pytest.raises(ValueError):
        Settings(**bad)
