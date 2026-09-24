"""Per-session delivery receipts: what this session's context already holds.

Hook output stays in a session's context until the session is compacted or cleared, so a note
injected on an earlier prompt is still in front of the model. Re-sending it spends the prompt
budget on something already owned and pushes out something new. Measured 2026-09-23 on the dev
box: 65.1% of injected note slots (5,809 of 8,928, 7 days) repeated a note that same session
had already been given.

A receipt is keyed ``<source>#<text_sha>``, where ``<source>`` names the record without depending
on a database rowid (``note:<name>``, ``chunk:<id>``, ``fleet://<id>`` for the fleet lane) and
``text_sha`` is a short hash of the text that record carried. An edited record gets a new key
and is sent again, which is the point: the session holds the OLD text, not the new one.

Only what actually LANDED is recorded. The hook writes the receipt after it has emitted the
final, capped text, and only for records whose rendered block is inside that text. A record the
cap cut off was never seen, so it must stay eligible.

The receipt resets on every SessionStart (startup, resume, clear, compact): those are the
points where Claude Code rebuilds the context, and a stale receipt would then withhold records
the fresh context does not have. Missing or unreadable receipt = empty receipt: the failure mode
is re-sending, never withholding.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

# A session file older than this is from a session that has ended; it is pruned on reset.
_KEEP_S = 7 * 86400


def receipts_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".agent-memory" / "receipts"


def _path(session_id: str) -> Path:
    digest = hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()[:32]
    return receipts_dir() / f"{digest}.json"


def text_sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:10]


def fact_key(fact) -> str:
    """Stable across reindexes: the note's name (or path), never its rowid."""
    ident = (getattr(fact, "name", "") or getattr(fact, "path", "") or
             getattr(fact, "title", "") or str(getattr(fact, "id", "")))
    body = "\x1f".join(str(getattr(fact, attr, "") or "")
                       for attr in ("title", "description", "body"))
    return f"note:{ident}#{text_sha(body)}"


def partial_key(block: str) -> str:
    """A partiality notice is keyed by its exact text: the same limitation is said once per
    session, and a DIFFERENT one (server down now, or a new subject) is new and is said.
    Measured 2026-09-24: 79% of 802 notices repeated the previous one byte for byte."""
    return f"partial#{text_sha(block or '')}"


def feed_key(chunk) -> str:
    """A feed record is named by its own id (``fleet://<id>``), which survives reindexing."""
    rid = (getattr(chunk, "meta", None) or {}).get("record_id") or getattr(chunk, "id", "")
    feed = (getattr(chunk, "meta", None) or {}).get("feed") or "feed"
    return f"{feed}://{rid}#{text_sha(getattr(chunk, 'content', '') or '')}"


def chunk_key(chunk) -> str:
    return f"chunk:{getattr(chunk, 'id', '')}#{text_sha(getattr(chunk, 'content', '') or '')}"


def load(session_id: str | None) -> set[str]:
    if not session_id:
        return set()
    try:
        data = json.loads(_path(session_id).read_text(encoding="utf-8"))
        return {str(k) for k in (data.get("keys") or [])}
    except Exception:
        return set()


def _write(session_id: str, keys: set[str]) -> None:
    path = _path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps({"session": str(session_id)[:64], "updated": time.time(),
                               "keys": sorted(keys)}), encoding="utf-8")
    os.replace(tmp, path)


def add(session_id: str | None, keys) -> None:
    keys = {str(k) for k in (keys or []) if k}
    if not session_id or not keys:
        return
    try:
        _write(session_id, load(session_id) | keys)
    except Exception:
        pass  # a receipt that cannot be written means the record is re-sent, never withheld


def reset(session_id: str | None) -> None:
    """Forget what this session holds (its context was rebuilt), and prune ended sessions."""
    try:
        if session_id:
            _path(session_id).unlink(missing_ok=True)
        now = time.time()
        for p in receipts_dir().glob("*"):
            try:
                if now - p.stat().st_mtime > _KEEP_S:
                    p.unlink(missing_ok=True)
            except OSError:
                pass
    except Exception:
        pass


def landed(text: str, blocks: dict[str, str]) -> list[str]:
    """Keys whose rendered block appears whole inside the emitted text."""
    return [key for key, block in (blocks or {}).items() if block and block in (text or "")]
