"""Saving a ``Trainer`` to a file and loading it back, exactly.

Format (version 1): one UTF-8 JSON object

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "body": {...}}

``body`` holds the settings, ``days_trained``, the table ``q`` (11 x 11, ``null`` where the order
does not fit), the visit counts, the shop's ``get_state()`` and the agent generator's
``bit_generator.state``. ``sha256`` is the hash of ``body`` written canonically (sorted keys, no
spaces), so a truncated or edited file is caught before anything is used.

Floats survive the round trip bit for bit: Python's ``json`` writes the shortest decimal that
reads back as the same double. ``inf`` is not valid JSON, so the half-life ``inf`` is written as
the string ``"inf"`` and the illegal ``-inf`` cells of ``q`` as ``null``.

Files are written to a temporary file next to the target and then renamed over it, so a crash
mid-write never leaves a half-written checkpoint under the real name.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn.lab08_core import InventoryEnv
from shoplearn.training import Settings, Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged, or of an unknown format."""


def _canonical(body: dict[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _encode_float(x: float) -> float | str:
    return "inf" if math.isinf(x) and x > 0 else float(x)


def _decode_float(x: Any, name: str) -> float:
    if x == "inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise CheckpointError(f"{name} is not a number")
    return float(x)


def to_dict(trainer: Trainer) -> dict[str, Any]:
    """The whole checkpoint as a JSON-ready dict (with its checksum)."""
    s = trainer.settings
    q = [[float(v) if ok else None for v, ok in zip(row, mrow)]
         for row, mrow in zip(trainer.q.tolist(), trainer.mask.tolist())]
    body = {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": _encode_float(s.alpha),
                     "half_life": _encode_float(s.half_life),
                     "epsilon": _encode_float(s.epsilon)},
        "days_trained": trainer.days_trained,
        "q": q,
        "visits": [[int(v) for v in row] for row in trainer.visits.tolist()],
        "env": trainer.env.get_state(),
        "agent_rng": trainer.agent_rng.bit_generator.state,
    }
    digest = hashlib.sha256(_canonical(body)).hexdigest()
    return {"format": FORMAT, "version": VERSION, "sha256": digest, "body": body}


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def save(trainer: Trainer, path: str | os.PathLike[str]) -> None:
    """Write ``trainer`` to ``path`` atomically (temporary file, then rename).

    Raises:
        OSError: If the directory does not exist or is not writable. ``path`` is untouched then.
    """
    path = Path(path)
    text = json.dumps(to_dict(trainer), allow_nan=False, indent=1) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent or ".")
    try:
        os.chmod(tmp, 0o666 & ~_current_umask())  # mkstemp makes 0600; use normal permissions
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> Trainer:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, unreadable, not JSON, of another format or
            version, fails its checksum, or holds values a trainer cannot have.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {path} does not exist") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint {path} is a directory, not a file") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror}") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON; truncated?)") from None
    try:
        return from_dict(doc)
    except CheckpointError as exc:
        raise CheckpointError(f"checkpoint {path}: {exc}") from None


def from_dict(doc: Any) -> Trainer:
    """Rebuild a ``Trainer`` from ``to_dict``'s output, checking everything on the way."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    version = doc.get("version")
    if version != VERSION:
        raise CheckpointError(f"format version {version!r} is not supported "
                              f"(this program reads version {VERSION})")
    body = doc.get("body")
    if not isinstance(body, dict):
        raise CheckpointError("damaged: no body")
    try:
        actual = hashlib.sha256(_canonical(body)).hexdigest()
    except (TypeError, ValueError):
        raise CheckpointError("damaged: body cannot be serialised") from None
    if actual != doc.get("sha256"):
        raise CheckpointError("damaged: checksum does not match the contents")
    try:
        return _build(body)
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise CheckpointError(f"damaged: {exc}") from None


def _build(body: dict[str, Any]) -> Trainer:
    st = body["settings"]
    fee, seed = st["fee"], st["seed"]
    for name, value in (("fee", fee), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise CheckpointError(f"{name} is not an integer")
    settings = Settings(fee=fee, seed=seed, alpha=_decode_float(st["alpha"], "alpha"),
                        half_life=_decode_float(st["half_life"], "half_life"),
                        epsilon=_decode_float(st["epsilon"], "epsilon"))
    params = settings.params
    shape = (params.n_states, params.n_actions)

    days = body["days_trained"]
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        raise CheckpointError("days_trained is not a non-negative integer")

    fresh = Trainer.fresh(settings)  # supplies the mask and the empty arrays
    mask = fresh.mask
    q_rows = body["q"]
    if len(q_rows) != shape[0] or any(len(r) != shape[1] for r in q_rows):
        raise CheckpointError(f"q does not have shape {shape}")
    q = np.full(shape, -np.inf)
    for s in range(shape[0]):
        for a in range(shape[1]):
            cell = q_rows[s][a]
            if mask[s, a]:
                if isinstance(cell, bool) or not isinstance(cell, (int, float)) \
                        or not math.isfinite(cell):
                    raise CheckpointError(f"q[{s}][{a}] is not a finite number")
                q[s, a] = float(cell)
            elif cell is not None:
                raise CheckpointError(f"q[{s}][{a}] is an order that does not fit; expected null")

    v_rows = body["visits"]
    visits = np.asarray(v_rows, dtype=float)
    if visits.shape != shape or (visits < 0).any() or (visits[~mask] != 0).any() \
            or not np.array_equal(visits, np.floor(visits)):
        raise CheckpointError("visits are not non-negative counts of the right shape")
    if int(visits.sum()) != days:
        raise CheckpointError("visit counts do not add up to days_trained")

    env = InventoryEnv(params)
    try:
        env.set_state(body["env"])
    except ValueError as exc:
        raise CheckpointError(f"shop state: {exc}") from None
    env_state = env.get_state()
    if env_state["stock"] is None or env_state["rng"] is None \
            or env_state["day"] >= params.horizon:
        raise CheckpointError("shop state is not one a trainer can be in")

    agent_rng = np.random.default_rng(0)
    try:
        agent_rng.bit_generator.state = body["agent_rng"]
    except (TypeError, ValueError, KeyError) as exc:
        raise CheckpointError(f"agent generator state: {exc!r}") from None

    return Trainer(settings, q=q, visits=visits, env=env, agent_rng=agent_rng,
                   days_trained=days)
