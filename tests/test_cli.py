"""The program as a stranger runs it: ``python -m shoplearn ...`` in a subprocess.

These tests check the README contract end to end: outputs, exit codes, short error messages
without tracebacks, and that ``--out`` is never written when something is wrong.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# A fixed run whose table must never change: if this hash moves, training is no longer
# bit-for-bit what it was (a regression in the learners, the loop or the checkpoint).
GOLDEN = {"args": ["--fee", "200", "--seed", "0", "--days", "1000"],
          "q_sha256": "12244904e1533b22e425427dad1712fa1b128bde6d7bebb041c59f1a9b059a13"}


def run(*args, cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          env=env, capture_output=True, text=True, timeout=300)


def train(tmp, *args):
    return run("train", *args, cwd=tmp)


def evaluate(tmp, path):
    proc = run("evaluate", path, cwd=tmp)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def assert_clean_failure(proc, *, words=()):
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert proc.stderr.strip(), "a failure must say what is wrong on stderr"
    assert len(proc.stderr.strip().splitlines()) <= 3, proc.stderr
    for word in words:
        assert word in proc.stderr, proc.stderr


# --- train / evaluate -----------------------------------------------------------------------

def test_evaluate_reports_every_required_key(tmp_path):
    assert train(tmp_path, "--fee", 200, "--days", 500, "--seed", 2, "--out", "c.json").returncode == 0
    report = evaluate(tmp_path, "c.json")
    for key in ["days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"]:
        assert key in report
    assert report["days_trained"] == 500 and report["fee"] == 200 and report["seed"] == 2
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert abs(report["optimum"] - report["score"] - report["regret"]) < 1e-9
    assert report["regret"] > -1e-6


def test_evaluate_prints_exactly_one_json_object(tmp_path):
    train(tmp_path, "--fee", 0, "--days", 10, "--seed", 0, "--out", "c.json")
    proc = run("evaluate", "c.json", cwd=tmp_path)
    assert isinstance(json.loads(proc.stdout), dict)  # json.loads rejects any trailing text


def test_golden_run_has_not_changed(tmp_path):
    train(tmp_path, *GOLDEN["args"], "--out", "c.json")
    assert evaluate(tmp_path, "c.json")["q_sha256"] == GOLDEN["q_sha256"]


@pytest.mark.parametrize("a,b", [(1, 999), (100, 900), (437, 563)])
def test_resume_in_sessions_equals_one_run(tmp_path, a, b):
    common = ["--fee", 200, "--seed", 0]
    assert train(tmp_path, *common, "--days", a, "--out", "s.json").returncode == 0
    assert train(tmp_path, *common, "--days", b, "--resume", "s.json",
                 "--out", "s.json").returncode == 0
    assert train(tmp_path, *common, "--days", a + b, "--out", "w.json").returncode == 0
    split, whole = evaluate(tmp_path, "s.json"), evaluate(tmp_path, "w.json")
    assert split["q_sha256"] == whole["q_sha256"]
    assert split["days_trained"] == whole["days_trained"] == a + b


def test_resume_to_a_new_file_keeps_the_old_one(tmp_path):
    common = ["--fee", 50, "--seed", 3]
    train(tmp_path, *common, "--days", 100, "--out", "a.json")
    old = (tmp_path / "a.json").read_bytes()
    assert train(tmp_path, *common, "--days", 50, "--resume", "a.json",
                 "--out", "b.json").returncode == 0
    assert (tmp_path / "a.json").read_bytes() == old
    assert evaluate(tmp_path, "b.json")["days_trained"] == 150


def test_saved_settings_apply_on_resume(tmp_path):
    first = ["--fee", 10, "--seed", 4, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.1]
    train(tmp_path, *first, "--days", 120, "--out", "a.json")
    train(tmp_path, "--fee", 10, "--seed", 4, "--days", 80, "--resume", "a.json", "--out", "a.json")
    train(tmp_path, *first, "--days", 200, "--out", "w.json")
    assert evaluate(tmp_path, "a.json")["q_sha256"] == evaluate(tmp_path, "w.json")["q_sha256"]


def test_same_command_same_table(tmp_path):
    for name in ["x.json", "y.json"]:
        train(tmp_path, "--fee", 200, "--days", 700, "--seed", 9, "--out", name)
    assert (tmp_path / "x.json").read_bytes() == (tmp_path / "y.json").read_bytes()


# --- failures -------------------------------------------------------------------------------

BAD_ARGS = [
    ([], "required"),
    (["--fee", -1], "--fee"),
    (["--fee", "abc"], "--fee"),
    (["--days", 0], "--days"),
    (["--seed", -3], "--seed"),
    (["--alpha", 0], "--alpha"),
    (["--alpha", 1.01], "--alpha"),
    (["--alpha", "nan"], "--alpha"),
    (["--half-life", 0], "--half-life"),
    (["--half-life", -5], "--half-life"),
    (["--epsilon", 1.5], "--epsilon"),
    (["--epsilon", -0.1], "--epsilon"),
]


@pytest.mark.parametrize("change,word", BAD_ARGS)
def test_bad_train_argument(tmp_path, change, word):
    base = {"--fee": 200, "--days": 10, "--seed": 0}
    if change:
        base[change[0]] = change[1]
        args = [x for kv in base.items() for x in kv] + ["--out", "c.json"]
    else:
        args = ["--out", "c.json"]
    proc = train(tmp_path, *args)
    assert_clean_failure(proc, words=[word])
    assert not (tmp_path / "c.json").exists()


@pytest.mark.parametrize("flag,value", [("--fee", 201), ("--seed", 1), ("--alpha", 0.4),
                                        ("--half-life", 10), ("--epsilon", 0.3)])
def test_resume_mismatch_is_refused_and_writes_nothing(tmp_path, flag, value):
    train(tmp_path, "--fee", 200, "--seed", 0, "--days", 50, "--out", "a.json")
    before = (tmp_path / "a.json").read_bytes()
    args = {"--fee": 200, "--seed": 0, flag: value}
    flat = [x for kv in args.items() for x in kv]
    for out in ["a.json", "b.json"]:
        proc = train(tmp_path, *flat, "--days", 5, "--resume", "a.json", "--out", out)
        assert_clean_failure(proc, words=[flag])
    assert (tmp_path / "a.json").read_bytes() == before
    assert not (tmp_path / "b.json").exists()


def test_resume_without_fee_and_seed_is_refused(tmp_path):
    train(tmp_path, "--fee", 200, "--seed", 0, "--days", 5, "--out", "a.json")
    proc = train(tmp_path, "--days", 5, "--resume", "a.json", "--out", "b.json")
    assert_clean_failure(proc, words=["required"])


@pytest.mark.parametrize("damage", ["missing", "truncated", "empty", "garbage", "version"])
def test_damaged_checkpoint(tmp_path, damage):
    train(tmp_path, "--fee", 200, "--seed", 0, "--days", 50, "--out", "a.json")
    path = tmp_path / "a.json"
    if damage == "missing":
        path.unlink()
    elif damage == "truncated":
        path.write_bytes(path.read_bytes()[:-40])
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "garbage":
        path.write_bytes(os.urandom(500))
    else:
        doc = json.loads(path.read_text())
        doc["version"] = 99
        path.write_text(json.dumps(doc))
    proc = train(tmp_path, "--fee", 200, "--seed", 0, "--days", 5, "--resume", "a.json",
                 "--out", "b.json")
    assert_clean_failure(proc, words=["a.json"])
    assert not (tmp_path / "b.json").exists()
    assert_clean_failure(run("evaluate", "a.json", cwd=tmp_path), words=["a.json"])


def test_unwritable_out_fails_cleanly(tmp_path):
    proc = train(tmp_path, "--fee", 0, "--seed", 0, "--days", 5, "--out", "no/such/dir/c.json")
    assert_clean_failure(proc, words=["cannot write"])


def test_evaluate_without_file_argument(tmp_path):
    assert_clean_failure(run("evaluate", cwd=tmp_path))


def test_unknown_command(tmp_path):
    assert_clean_failure(run("fly", cwd=tmp_path))


# --- compare --------------------------------------------------------------------------------

def test_compare_reports_three_routes(tmp_path):
    proc = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for row in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= row.keys()
    vi = report["routes"][1]
    assert vi["regret_mean"] == 0.0 and vi["score_mean"] == report["optimum"]


@pytest.mark.parametrize("args,word", [
    (["--fee", 200, "--days", 300, "--n-seeds", 1], "--n-seeds"),
    (["--fee", 200, "--days", 0, "--n-seeds", 2], "--days"),
    (["--fee", -1, "--days", 10, "--n-seeds", 2], "--fee"),
    (["--days", 10, "--n-seeds", 2], "--fee"),
])
def test_bad_compare_argument(tmp_path, args, word):
    assert_clean_failure(run("compare", *args, cwd=tmp_path), words=[word])
