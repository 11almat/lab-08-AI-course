"""The three Lab 07 functions, tested with the supplied checks and a few hand-made cases."""

import numpy as np

from shoplearn import GAMMA
from shoplearn.lab08_core import (ShopParams, check_bellman_backup, check_q_learning,
                                  legal_mask, run_value_iteration)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_bellman_check_passes():
    check_bellman_backup(bellman_backup)
    check_bellman_backup(bellman_backup, ShopParams(order_fixed_cost=200))


def test_supplied_q_learning_check_passes():
    check_q_learning(epsilon_greedy, q_update)


def test_backup_marks_illegal_orders_minus_inf():
    params = ShopParams()
    mask = legal_mask(params)
    from shoplearn.lab08_core import transition_model
    p_next, reward = transition_model(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), GAMMA)
    assert np.all(np.isneginf(q[~mask]))
    assert np.all(np.isfinite(q[mask]))


def test_greedy_ties_go_to_smaller_order():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[0, 3] = q[0, 7] = 5.0
    assert epsilon_greedy(q, 0, 0.0, mask, np.random.default_rng(1)) == 3


def test_exploration_never_picks_an_order_that_does_not_fit():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    rng = np.random.default_rng(7)
    for state in range(mask.shape[0]):
        for _ in range(200):
            assert mask[state, epsilon_greedy(q, state, 1.0, mask, rng)]


def test_update_bootstraps_from_legal_orders_only():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = 1e9  # garbage where the order does not fit must be ignored
    q_update(q, 0, 0, 10.0, 10, 1.0, 0.5, mask)  # stock 10: only order 0 fits, q[10, 0] = 0
    assert q[0, 0] == 10.0


def test_value_iteration_converges_with_our_backup():
    result = run_value_iteration(ShopParams(order_fixed_cost=200), GAMMA, bellman_backup)
    assert np.isfinite(result.score)
