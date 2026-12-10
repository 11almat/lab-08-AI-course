# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table `q` (legal cells; `null` for orders that do not fit) | Saved | It is what was learned; the next update reads it. Illegal cells are always `-inf`, so they are rebuilt from the mask. |
| Visit counts per (state, action) | Saved | The step size of the next update is `alpha / (1 + visits / half_life)`; without them a resumed run would use the wrong step. |
| Shop state: stock, day of the 100-day episode, demand generator state (`InventoryEnv.get_state()`) | Saved | The next day's demand, and when the episode is cut off and reset, depend on them. The stock is also the agent's current state, so the state is not stored twice. |
| Agent's exploration generator (`bit_generator.state`) | Saved | Epsilon-greedy draws from it; reseeding would give different choices from the ones a single run makes. |
| `days_trained` | Saved | Reported by `evaluate`; also checked against the sum of the visit counts. |
| Settings: fee, seed, alpha, half-life, epsilon | Saved | Needed to continue, and to refuse a resume with different settings. |
| Format name, version, SHA-256 of the contents | Saved | To reject other files, future formats, and truncated or edited files before using anything. |
| Shop parameters, legality mask, transition model `P`, `R` | Recomputed | They follow from the fee alone and are cheap to build. |
| Greedy policy, its score, value-iteration optimum, regret, `q_sha256` | Recomputed by `evaluate` | They are functions of `q` and the fee; saving them would only let them go stale. |

**Why not save only fee, seed and days and replay?** Replay costs time in proportion to all the
days ever trained, every session: on this machine training 200,001 days from scratch took 3.58 s,
while resuming a 200,000-day checkpoint for 1 more day took 0.10 s, and the checkpoint is
4,077 bytes whatever the number of days. More importantly, replay only reproduces the table if
*everything* that produced it is identical: the learners' code, the step-size schedule, the
defaults, and numpy's random stream and floating-point results. Fixing a bug in `q_update`,
changing a default, or a numpy upgrade that changes the generator would silently turn an old
"checkpoint" into a different table. A saved table is the result itself, not a recipe for it.
That is also what "remembers" means here: the earlier days are not lived again (a test counts
the calls to `env.step` after a resume).

## 2. Tools and storage

- **Checkpoint format — JSON (one file, versioned, with a SHA-256 checksum).** Alternative:
  NumPy `.npz`. JSON is readable in an editor, holds the nested generator state
  (`bit_generator.state` is a dict with 128-bit integers) without conversion, and Python writes
  floats as the shortest decimal that reads back to the same double, so `q` round-trips bit for
  bit (tested). `.npz` would store the arrays well but needs pickling or a side file for the
  dicts, and loading pickles from a file is unsafe. `inf` is not JSON, so the half-life `inf` is
  written as `"inf"` and illegal cells as `null`. Writes go to a temporary file and are renamed
  over the target, so a crash never leaves a half-written checkpoint under the real name.
- **Command line — `argparse` (standard library).** Alternatives: `click` or `typer`. The
  interface is three subcommands with typed, range-checked options; argparse does that with
  custom `type=` functions, adds no dependency to pin, and its exit code 2 for usage errors is a
  convention scripts understand. I overrode `error()` so a bad argument gives two short lines
  instead of the full usage text.
- **Test tool — `pytest`.** Alternative: `unittest`. Parametrised tests make it cheap to run the
  same check over many splits (A, B) and many bad arguments; `tmp_path` gives each test its own
  folder for checkpoints; plain `assert` keeps tests short. The CLI tests run the program in a
  subprocess, the way the marker will, so exit codes, stderr and "no traceback" are tested for real.
- **Dependency pinning — `requirements.txt` with `==` pins (`numpy==2.3.5`) plus
  `requirements-dev.txt` (`pytest==8.4.2`).** Alternative: `uv` with `uv.lock`. One runtime
  dependency does not need a lock-file tool, and `pip` + `venv` come with Python, so a stranger
  needs nothing extra. numpy 2.3.5 has wheels for Python 3.12 on macOS (arm64), Linux and
  Windows. The package runs from the repository root without being installed (`lab08_core.py`
  moved, unchanged, into `shoplearn/`), so no `-e .` line is needed.
- **CI — GitHub Actions** (`.github/workflows/tests.yml`). Alternative: GitLab CI or a pre-commit
  hook. The code lives on GitHub, so Actions needs no extra account; it runs on every push and
  pull request, on Python 3.12 for Ubuntu and macOS (the reference machine is a Mac), installs
  the pinned requirements, runs `pytest`, then runs the Quick-start commands of the README.

## 3. Failure behaviour

Every failure below exits non-zero, prints a short message on stderr, shows no traceback and
leaves `--out` unwritten (the checkpoint is only written after everything else succeeded).

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing required argument / unknown command | argparse message, exit 2 | `test_cli.py::test_bad_train_argument[change0]`, `test_unknown_command`, `test_evaluate_without_file_argument`, `test_bad_compare_argument` |
| Argument out of range or not a number (`--fee -1`, `--days 0`, `--alpha 0`, `--alpha nan`, `--half-life 0`, `--epsilon 1.5`, `--n-seeds 1`, …) | names the option and the allowed range, exit 2 | `test_cli.py::test_bad_train_argument`, `test_bad_compare_argument`; `test_training.py::test_settings_reject_values_out_of_range` |
| Checkpoint file does not exist | `error: checkpoint X does not exist`, exit 1 | `test_cli.py::test_damaged_checkpoint[missing]`, `test_checkpoint.py::test_missing_file` |
| Truncated, empty or non-JSON checkpoint | `error: … is damaged (not valid JSON; truncated?)`, exit 1 | `test_cli.py::test_damaged_checkpoint`, `test_checkpoint.py::test_truncated_file`, `test_not_a_checkpoint` |
| Edited checkpoint | checksum mismatch, exit 1 | `test_checkpoint.py::test_edited_number_fails_checksum` |
| Valid checksum but impossible contents (wrong shape, value on an illegal order, negative visits, wrong generator, …) | names the problem, exit 1 | `test_checkpoint.py::test_consistent_checksum_but_impossible_contents` |
| Unknown format version | `format version 99 is not supported`, exit 1 | `test_cli.py::test_damaged_checkpoint[version]`, `test_checkpoint.py::test_unknown_version` |
| Resume with different fee, seed, alpha, half-life or epsilon | lists each mismatch, exit 1, neither file changes | `test_cli.py::test_resume_mismatch_is_refused_and_writes_nothing` |
| Resume without `--fee` / `--seed` | argparse "required", exit 2 | `test_cli.py::test_resume_without_fee_and_seed_is_refused` |
| `--out` in a folder that does not exist / not writable | `error: cannot write …`, exit 1, temporary file removed | `test_cli.py::test_unwritable_out_fails_cleanly`, `test_checkpoint.py::test_save_to_missing_directory_leaves_nothing` |
| Ctrl-C during training | `interrupted; nothing written`, exit 130 | not tested automatically |

**Not handled: two processes writing the same `--out` at the same time.** Each write is atomic,
so the file is never corrupted, but the last process to finish wins and the other's days are
silently lost (and two runs resuming from the same file fork the history). Handling it would take
a lock: create `FILE.lock` exclusively (`open(..., "x")`) before loading, refuse to start if it
exists, and remove it after the rename — plus a rule for stale locks left by a crash (store the
PID and check whether it is still running).

## 4. AI-use declaration

I used **Claude (Anthropic, Claude Opus 5.5, in the claude.ai app with a coding workspace)** as a
coding agent for this lab. I gave it the template repository and the assignment text. It
produced the code in `shoplearn/` (except `lab08_core.py`, supplied by the course and unchanged),
all tests in `tests/`, the CI workflow, `pyproject.toml`, the requirements files, `README.md` and
the first draft of this `DESIGN.md`, and it made the commits (each commit carries a
`Co-Authored-By: Claude` line). The numbers in the README and in §1 were printed by this program
(on the agent's Linux workspace; timings will differ on another machine, tables and scores will
not). Before submitting I ran the README commands from a fresh clone of my repository and read
every file; I am responsible for each line and can explain it. Any change I made to the
generated text is visible in the history.
