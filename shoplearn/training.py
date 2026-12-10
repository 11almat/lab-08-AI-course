"""Q-learning that can stop after any day and continue later as if it had never stopped.

``run_q_learning`` in ``lab08_core`` keeps its whole state in local variables, so it cannot be
paused. ``Trainer`` holds the same state in one object and runs the same loop, statement for
statement, so that

* a fresh ``Trainer`` trained for N days ends with the table ``run_q_learning`` builds for the
  same fee, seed, N and settings, and
* training A days, saving, loading and training B more days ends with the table of A + B days.

What has to survive a pause is exactly what the next day depends on: the table ``q``, the visit
counts (they set the step size), the shop (stock, day of the episode, demand generator) and the
agent's own exploration generator. The state the agent is in is the shop's stock, so it is not
stored twice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from shoplearn import GAMMA
from shoplearn.lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """Everything that defines a training run, apart from how many days it lasts."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings the program does not accept (the CLI checks them first, too)."""
        if isinstance(self.fee, bool) or not isinstance(self.fee, int) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or not self.half_life > 0.0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> ShopParams:
        """The shop these settings train on: the default shop with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


class Trainer:
    """The state of one Q-learning run, and the loop that advances it day by day."""

    def __init__(self, settings: Settings, *, q: np.ndarray, visits: np.ndarray,
                 env: InventoryEnv, agent_rng: np.random.Generator, days_trained: int) -> None:
        """Wrap existing state. Use ``Trainer.fresh`` or ``checkpoint.load`` to build one."""
        self.settings = settings
        self.params = settings.params
        self.mask = legal_mask(self.params)
        self.q = q
        self.visits = visits
        self.env = env
        self.agent_rng = agent_rng
        self.days_trained = days_trained

    @classmethod
    def fresh(cls, settings: Settings) -> Trainer:
        """Day 0, set up exactly as ``run_q_learning`` sets itself up."""
        params = settings.params
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(params)
        mask = legal_mask(params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape)
        env.reset(seed=env_seed)
        return cls(settings, q=q, visits=visits, env=env, agent_rng=agent_rng, days_trained=0)

    @property
    def state(self) -> int:
        """The stock on the shelf this morning, i.e. the agent's current state."""
        stock = self.env.get_state()["stock"]
        assert stock is not None, "the shop is always reset before training starts"
        return int(stock)

    def train(self, n_days: int) -> None:
        """Live ``n_days`` more days in the shop. Same loop body as ``run_q_learning``."""
        if n_days < 1:
            raise ValueError("train at least one day")
        s = self.settings
        q, visits, mask, env, rng = self.q, self.visits, self.mask, self.env, self.agent_rng
        state = self.state
        for _ in range(n_days):
            action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
            next_state, reward, terminated, truncated, _ = env.step(action)
            step = s.alpha / (1.0 + visits[state, action] / s.half_life)
            visits[state, action] += 1
            q_update(q, state, action, reward, next_state, step, GAMMA, mask)
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()  # seed=None keeps the demand stream going
            self.days_trained += 1
