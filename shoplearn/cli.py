"""Command line: ``python -m shoplearn {train,evaluate,compare}``.

Every expected failure (bad argument, missing or damaged checkpoint, settings that do not match
the checkpoint, an output path that cannot be written) ends with a one-line message on standard
error and a non-zero exit code, never a traceback, and never with ``--out`` written.

Exit codes: 0 success, 1 a checkpoint or file problem / mismatched resume, 2 a bad command line
(argparse's convention).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence

import numpy as np

from shoplearn import GAMMA, __version__, checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.lab08_core import (compare_strategies, describe_policy, greedy_policy,
                                  run_value_iteration, score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Settings,
                                Trainer)


class UsageError(Exception):
    """A command line that is well-formed but cannot be carried out (e.g. a resume mismatch)."""


# --- argument types: each rejects values outside the range the README allows ----------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    parse.__name__ = f"integer >= {low}"
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_type(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_type(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def epsilon_type(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


non_negative_int = _int_at_least(0)
positive_int = _int_at_least(1)
seeds_count = _int_at_least(2)


class _Parser(argparse.ArgumentParser):
    """argparse, but a bad command line gives two short lines instead of the full usage."""

    def error(self, message: str):  # type: ignore[override]
        self.exit(2, f"{self.prog}: error: {message}\n(see '{self.prog} -h')\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 07 shop, with checkpoints that resume exactly.")
    parser.add_argument("--version", action="version", version=f"shoplearn {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND",
                                parser_class=_Parser)

    train = sub.add_parser("train", help="train (or resume training) and save a checkpoint")
    train.add_argument("--fee", type=non_negative_int, required=True,
                       help="delivery fee (order_fixed_cost), integer >= 0")
    train.add_argument("--days", type=positive_int, required=True,
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", type=non_negative_int, required=True,
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    train.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    train.add_argument("--alpha", type=alpha_type, default=None,
                       help=f"first step size in (0, 1] (default {DEFAULT_ALPHA})")
    train.add_argument("--half-life", type=half_life_type, default=None, dest="half_life",
                       help=f"step-size half-life in visits, > 0 or inf (default {DEFAULT_HALF_LIFE:g})")
    train.add_argument("--epsilon", type=epsilon_type, default=None,
                       help=f"exploration rate in [0, 1] (default {DEFAULT_EPSILON})")
    train.set_defaults(handler=cmd_train)

    evaluate = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint (JSON)")
    evaluate.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    evaluate.set_defaults(handler=cmd_evaluate)

    compare = sub.add_parser("compare", help="run the three routes of Lab 07 (JSON)")
    compare.add_argument("--fee", type=non_negative_int, required=True,
                         help="delivery fee (order_fixed_cost), integer >= 0")
    compare.add_argument("--days", type=positive_int, required=True,
                         help="days of experience for Q-learning, integer >= 1")
    compare.add_argument("--n-seeds", type=seeds_count, required=True, dest="n_seeds",
                         help="number of seeds 0..K-1 for the random routes, integer >= 2")
    compare.set_defaults(handler=cmd_compare)
    return parser


# --- commands -------------------------------------------------------------------------------

def _resumed_trainer(args: argparse.Namespace) -> Trainer:
    trainer = checkpoint.load(args.resume)
    saved = trainer.settings
    problems = []
    for name, given in (("fee", args.fee), ("seed", args.seed), ("alpha", args.alpha),
                        ("half-life", args.half_life), ("epsilon", args.epsilon)):
        stored = getattr(saved, name.replace("-", "_"))
        if given is not None and given != stored:
            problems.append(f"--{name} {given:g} but the checkpoint has {stored:g}")
    if problems:
        raise UsageError(f"cannot resume {args.resume}: " + "; ".join(problems))
    return trainer


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume is not None:
        trainer = _resumed_trainer(args)
    else:
        trainer = Trainer.fresh(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    before = trainer.days_trained
    trainer.train(args.days)
    try:
        checkpoint.save(trainer, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write {args.out}: {exc.strerror or exc}") from None
    print(f"trained days {before + 1}-{trainer.days_trained} "
          f"(fee {trainer.settings.fee}, seed {trainer.settings.seed}); saved {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    trainer = checkpoint.load(args.file)
    print(json.dumps(evaluation(trainer)))
    return 0


def evaluation(trainer: Trainer) -> dict[str, object]:
    """The ``evaluate`` report: the greedy policy's score against value iteration's optimum."""
    params, mask = trainer.params, trainer.mask
    policy = greedy_policy(trainer.q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    q = np.ascontiguousarray(trainer.q, dtype="<f8")
    return {
        "days_trained": trainer.days_trained,
        "fee": trainer.settings.fee,
        "seed": trainer.settings.seed,
        "alpha": trainer.settings.alpha,
        "half_life": "inf" if math.isinf(trainer.settings.half_life) else trainer.settings.half_life,
        "epsilon": trainer.settings.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "rule": describe_policy(policy),
        "q_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
    }


def cmd_compare(args: argparse.Namespace) -> int:
    params = Settings(fee=args.fee, seed=0).params
    result = compare_strategies(params, GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update,
                                q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": result.rows()}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit code instead of raising."""
    parser = build_parser()
    args = parser.parse_args(argv)  # exits with code 2 and a usage message on a bad argument
    try:
        return args.handler(args)
    except (CheckpointError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; nothing written", file=sys.stderr)
        return 130


__all__ = ["main", "build_parser", "GAMMA"]
