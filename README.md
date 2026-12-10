# shoplearn — a Q-learning shop manager that remembers

Lab 08 of *LLMs, Agentic AI and Reinforcement Learning* (Narxoz University).

`shoplearn` learns when and how much to order for the one-product shop of Lab 07 with tabular
Q-learning. It saves what it has learned to a **checkpoint** and can continue from it in a later
session: training A days and then B more gives exactly the same table, bit for bit, as training
A + B days at once, and the earlier days are never replayed. It also scores the learned policy
against the optimum of value iteration, and runs the three routes of Lab 07 side by side.

The discount factor is γ = 0.95 everywhere.

## Quick start (from a fresh clone)

You need **Python 3.12** and git. Commands are for macOS/Linux; on Windows use
`.venv\Scripts\activate` instead of `source .venv/bin/activate`.

```bash
git clone https://github.com/11almat/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # numpy, pinned
```

Train for 2,000 days, then continue in a second session for 1,000 more, then evaluate:

```bash
python -m shoplearn train --fee 200 --days 2000 --seed 0 --out run.ckpt.json
python -m shoplearn train --fee 200 --days 1000 --seed 0 --resume run.ckpt.json --out run.ckpt.json
python -m shoplearn evaluate run.ckpt.json
```

`evaluate` prints one JSON object, for example (fee 200, seed 0, 100,000 days):

```json
{"days_trained": 100000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "score": 6006.553309045133, "optimum": 6065.478214693592, "regret": 58.92490564845957, "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], "rule": "order up to 5 when stock <= 1", "q_sha256": "96f2927f07d41176045df6c41a6afe317f573a4ab8f54a9ca5bd74005a732c4d"}
```

Compare the three routes of Lab 07 (order-up-to sweep, value iteration, Q-learning):

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Run the tests:

```bash
pip install -r requirements-dev.txt      # adds pytest, pinned
python -m pytest
```

Checkpoints named `*.ckpt.json` are ignored by git.

## Commands

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train **in this run** | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may equal `--resume`) | path | required |
| `--resume` | checkpoint to continue from | path | — |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | visits after which the step size halves | > 0, or `inf` | 50 |
| `--epsilon` | probability of a random legal order | [0, 1] | 0.2 |

Without `--resume`, the table is the one `run_q_learning` from `lab08_core` builds for the same
settings. With `--resume`, `--fee` and `--seed` must repeat the checkpoint's values; `--alpha`,
`--half-life` and `--epsilon` may be left out (the saved values apply) and must match if given.

### `evaluate`

`python -m shoplearn evaluate FILE` prints one JSON object with `days_trained`, `fee`, `seed`,
the settings, `score` (exact discounted return of the greedy policy, ties to the smaller order),
`optimum` (value iteration with our `bellman_backup`), `regret = optimum - score`, `policy` (the
order for stock 0…10), `rule` (the policy in words) and `q_sha256`.

### `compare`

`python -m shoplearn compare --fee F --days N --n-seeds K` runs `compare_strategies` with seeds
0…K−1 (K ≥ 2) and Q-learning on N days, and prints one JSON object with `fee`, `days`,
`n_seeds`, `optimum` and one entry per route (all fields of `Comparison.rows()`).
`seconds_per_run` is wall-clock time and differs between runs; every other number is the same
each time.

### Errors

Exit code 0 means success. A bad command line exits with **2**; a missing, damaged or
unknown-version checkpoint, a resume whose settings do not match, or an `--out` that cannot be
written exits with **1**. In every case a short message goes to standard error, no traceback is
shown and `--out` is not written.

```
$ python -m shoplearn train --fee 100 --days 3 --seed 0 --resume run.ckpt.json --out run.ckpt.json
error: cannot resume run.ckpt.json: --fee 100 but the checkpoint has 200
```

## Repository layout

```
shoplearn/
  __init__.py      GAMMA = 0.95, version
  __main__.py      python -m shoplearn
  cli.py           argument parsing, the three commands, error handling
  learners.py      bellman_backup, epsilon_greedy, q_update (from Lab 07)
  training.py      Settings and Trainer: the run_q_learning loop, pausable
  checkpoint.py    versioned, checksummed JSON checkpoint; atomic save; strict load
  lab08_core.py    supplied by the course, unchanged
tests/
  test_learners.py    the supplied checks and edge cases
  test_training.py    trainer == run_q_learning; sessions == one run
  test_checkpoint.py  exact round trip; damaged / truncated / wrong-version files
  test_cli.py         the README contract end to end, in subprocesses
.github/workflows/tests.yml   CI on every push (Python 3.12, Ubuntu and macOS)
DESIGN.md         what is saved and why, tool choices, failure behaviour, AI use
```

## Development

Work happened on short feature branches (`feature/checkpoint`, `feature/cli`) merged into
`main` with merge commits, so the history shows which commits belong to which feature. CI runs
the full test suite and the Quick-start commands on every push.
