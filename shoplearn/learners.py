"""The three functions of Lab 07: one value-iteration backup, and Q-learning's choice and update.

Their signatures are fixed by ``lab08_core`` (``BackupFn``, ``ChooseFn``, ``UpdateFn``), so the
supplied harness (``run_value_iteration``, ``run_q_learning``, ``compare_strategies``) and this
package's own training loop call exactly the same code.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One-step lookahead ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transitions, shape ``(actions, states, states)``.
        reward: Expected rewards, shape ``(states, actions)``.
        mask: Legal (state, action) pairs, shape ``(states, actions)``.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``; orders that do not fit hold ``-inf``.
    """
    # p_next[a, s, :] @ v  ->  expected next value, indexed [a, s]; transpose to [s, a].
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Ties between equally good orders go to the smaller order (``argmax`` takes the first).
    Exactly one ``rng.random()`` is drawn every call, plus one ``rng.integers`` when exploring,
    so the stream of random numbers depends only on the seed and the history.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    values = q[state, legal]
    return int(legal[int(np.argmax(values))])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Q-learning update of ``q[state, action]`` in place.

    The target bootstraps from the best *legal* order of ``next_state``:
    ``target = reward + gamma * max_a' q[next_state, a']``.
    """
    best_next = float(np.max(q[next_state, mask[next_state]]))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
