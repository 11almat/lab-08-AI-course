"""The part that remembers: a checkpoint must round-trip exactly and refuse anything damaged."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, Trainer


@pytest.fixture
def trained():
    trainer = Trainer.fresh(Settings(fee=200, seed=4, half_life=float("inf")))
    trainer.train(257)  # ends mid-episode, after two episode resets
    return trainer


def test_round_trip_is_exact(tmp_path, trained):
    path = tmp_path / "c.json"
    checkpoint.save(trained, path)
    back = checkpoint.load(path)
    assert back.settings == trained.settings
    assert back.days_trained == 257
    assert np.array_equal(back.q, trained.q)
    assert np.array_equal(back.visits, trained.visits)
    assert back.env.get_state() == trained.env.get_state()
    assert back.agent_rng.bit_generator.state == trained.agent_rng.bit_generator.state


@pytest.mark.parametrize("first,second", [(1, 1), (99, 1), (100, 1), (257, 743), (1000, 4000)])
def test_save_load_resume_equals_one_run(tmp_path, first, second):
    settings = Settings(fee=200, seed=1)
    a = Trainer.fresh(settings)
    a.train(first)
    checkpoint.save(a, tmp_path / "c.json")
    b = checkpoint.load(tmp_path / "c.json")
    b.train(second)
    whole = Trainer.fresh(settings)
    whole.train(first + second)
    assert np.array_equal(b.q, whole.q)
    assert b.days_trained == first + second


def test_resuming_does_not_replay_old_days(tmp_path, monkeypatch):
    a = Trainer.fresh(Settings(fee=0, seed=0))
    a.train(5000)
    checkpoint.save(a, tmp_path / "c.json")
    b = checkpoint.load(tmp_path / "c.json")
    steps = []
    original = type(b.env).step
    monkeypatch.setattr(type(b.env), "step", lambda env, act: steps.append(act) or original(env, act))
    b.train(10)
    assert len(steps) == 10


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 10, 0.5, 0.99])
def test_truncated_file(tmp_path, trained, keep):
    path = tmp_path / "c.json"
    checkpoint.save(trained, path)
    data = path.read_bytes()
    cut = int(keep * len(data)) if isinstance(keep, float) else keep
    path.write_bytes(data[:cut])
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_edited_number_fails_checksum(tmp_path, trained):
    path = tmp_path / "c.json"
    checkpoint.save(trained, path)
    doc = json.loads(path.read_text())
    doc["body"]["q"][0][0] += 1.0
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(tmp_path, trained):
    path = tmp_path / "c.json"
    checkpoint.save(trained, path)
    doc = json.loads(path.read_text())
    doc["version"] = 2
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


@pytest.mark.parametrize("content", [b"", b"{}", b"[1, 2]", b"\xff\xfe", b'{"format": "x"}'])
def test_not_a_checkpoint(tmp_path, content):
    path = tmp_path / "c.json"
    path.write_bytes(content)
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def _resign(doc):
    doc["sha256"] = checkpoint.hashlib.sha256(checkpoint._canonical(doc["body"])).hexdigest()
    return doc


@pytest.mark.parametrize("edit", [
    lambda b: b["q"].pop(),
    lambda b: b["q"][10].__setitem__(5, 1.0),       # value on an order that does not fit
    lambda b: b["q"][0].__setitem__(0, None),       # missing value on a legal order
    lambda b: b["visits"][0].__setitem__(0, -1),
    lambda b: b.__setitem__("days_trained", 3),     # does not match the visit counts
    lambda b: b["env"].__setitem__("stock", 99),
    lambda b: b["agent_rng"].__setitem__("bit_generator", "MT19937"),
    lambda b: b["settings"].__setitem__("alpha", 7),
    lambda b: b.pop("env"),
])
def test_consistent_checksum_but_impossible_contents(tmp_path, trained, edit):
    doc = checkpoint.to_dict(trained)
    edit(doc["body"])
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_resign(doc)))
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_save_to_missing_directory_leaves_nothing(tmp_path, trained):
    with pytest.raises(OSError):
        checkpoint.save(trained, tmp_path / "no" / "such" / "c.json")
    assert list(tmp_path.iterdir()) == []
