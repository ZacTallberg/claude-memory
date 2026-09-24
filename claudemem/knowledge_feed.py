"""Knowledge feeds: index curated knowledge that another system maintains (lessons, findings,
answered questions, capabilities, resolutions) from local append-only JSONL files, so it is
searchable through this store's hybrid pipeline (BM25 + vectors + reranker) at zero prompt cost
and with no network dependency.

The harness stays neutral: it never fetches anything. It reads files in the agent-neutral tree,
one feed per file:

    ~/.agent-memory/feeds/<feed>.jsonl        (override: CLAUDEMEM_FEEDS_DIR)

Whoever maintains a feed writes it; for example, a fleet coordination beacon writes `fleet.jsonl` from
its hub's /hub/knowledge/since. Each line is one op; newest wins:

    {"op": "put", "id": ..., "type": ..., "title": ..., "rule": ..., "why": ..., "status": ...,
     "written_at": ..., "verified_as_of": ..., "verify": ..., "version": ..., "text_sha": ...}
    {"op": "revoke", "id": ..., "reason": ...}
    {"op": "reset", "source": "<type>"}     # drop that type's records; the puts that follow restore it

Each record is exactly ONE source, `feed://<feed>/<id>`, of kind "feed":
  - a put replaces it (deleted, then rewritten) unless its text_sha is unchanged;
  - a revoke DELETES it, so a retired lesson or a stale finding really leaves the index. An
    append-only store that keeps serving invalidated items scored below having no memory at all
    (TEPA, arXiv 2608.07429);
  - a reset deletes every record of that type before the following puts re-add the live set.

Indexing is always safe. Whether per-prompt recall may inject feed rows is a separate decision
(Retriever.search kinds; CLAUDEMEM_FEED_IN_RECALL=1), because the feed's publisher may already
be delivering the same knowledge into prompts, and two channels would double the tokens.

A byte offset and the file identity are kept beside each feed, so a pass reads only new
complete lines. A torn final line (a write in flight) waits for the next pass.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import estimate_tokens
from .log import get_logger

log = get_logger(__name__)

KIND = "feed"
PREFIX = "feed://"
DEFAULT_FEEDS_DIR = "~/.agent-memory/feeds"
MAX_LINES_PER_PASS = 20000


@dataclass
class FeedStats:
    feeds: int = 0
    read_bytes: int = 0
    lines: int = 0
    put: int = 0
    unchanged: int = 0
    revoked: int = 0
    reset: int = 0
    bad_lines: int = 0
    errors: int = 0
    notes: list = field(default_factory=list)


#: A publisher's state sidecar beside its feed: {"ok_at", "more", "error", "local_owns"}.
STATE_SUFFIX = ".state.json"
#: The mirror counts as current for this long after its last caught-up poll. Two of the fleet
#: beacon's five-minute polls, so one late tick does not flap delivery. Mirrors the fleet gate's
#: own freshness test exactly (same fields, same number) so both sides decide the same way.
OWNER_FRESH_S = 600
_OWNER_MEMO: dict = {"at": 0.0, "value": None}


def feed_owner(now: float | None = None, directory: Path | None = None) -> dict | None:
    """The feed whose publisher has handed per-prompt delivery of its knowledge to local recall,
    or None. A feed owns recall when its sidecar says local_owns, its last poll came back with no
    error and nothing more to page, and that poll is at most OWNER_FRESH_S old.

    Deliberately NOT gated on recall health: the publisher's gate reads health from the previous
    prompt, and if recall also required it the two sides could both stand down. Disagreement
    between the sides must cost duplication, never a gap. Missing or unreadable = None."""
    now = time.time() if now is None else now
    if directory is None and now - _OWNER_MEMO["at"] < 5.0:
        return _OWNER_MEMO["value"]
    found = None
    d = directory or feeds_dir()
    try:
        for side in sorted(d.glob("*" + STATE_SUFFIX)) if d.exists() else []:
            try:
                st = json.loads(side.read_text(encoding="utf-8-sig")) or {}
            except (OSError, ValueError):
                continue
            ok_at = float(st.get("ok_at") or 0)
            if (st.get("local_owns") is True and str(st.get("error") or "") == ""
                    and st.get("more") is False and 0 <= now - ok_at <= OWNER_FRESH_S):
                found = {"feed": side.name[: -len(STATE_SUFFIX)], "ok_at": ok_at,
                         "age_s": round(now - ok_at, 1)}
                break
    except OSError:
        found = None
    if directory is None:
        _OWNER_MEMO.update(at=now, value=found)
    return found


def owned_feed_records(retriever, query: str, qvec, held_keys: set, cfg) -> tuple[list, str]:
    """Feed records for one prompt, only while a publisher has handed delivery to local recall.
    Their own slots (cfg.recall.feeds_k), minus what this session already holds (receipts).
    Returns (results, owning feed name). A fault costs the feed block, never the prompt."""
    from .receipts import feed_key
    try:
        owner = feed_owner()
        if not owner or cfg.recall.feeds_k <= 0:
            return [], ""
        ranked = retriever.search(query, tier="hot", k=cfg.recall.feeds_k * 2, qvec=qvec,
                                  kinds=(KIND,), do_rerank=False)
        return ([r for r in ranked if feed_key(r.chunk) not in held_keys][:cfg.recall.feeds_k],
                owner["feed"])
    except Exception:                                        # noqa: BLE001
        log.exception("owned feed records failed")
        return [], ""


def feeds_dir() -> Path:
    return Path(os.path.expanduser(os.environ.get("CLAUDEMEM_FEEDS_DIR") or DEFAULT_FEEDS_DIR))


def feed_files(directory: Path | None = None) -> list[Path]:
    d = directory or feeds_dir()
    return sorted(p for p in d.glob("*.jsonl") if p.is_file()) if d.exists() else []


def source_path(feed: str, rid: str) -> str:
    return "%s%s/%s" % (PREFIX, feed, rid)


def _state_path(feed_file: Path) -> Path:
    return feed_file.with_name(feed_file.stem + ".offset.json")


def _read_state(feed_file: Path) -> dict:
    try:
        return json.loads(_state_path(feed_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_state(feed_file: Path, state: dict) -> None:
    p = _state_path(feed_file)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, p)


def record_text(item: dict) -> str:
    """What gets indexed for one record: the title, then the rule and why when they add to it,
    then its date and its check. It is also exactly what a hit shows, so it stays self-contained."""
    title = str(item.get("title") or "").strip()
    rule = str(item.get("rule") or "").strip()
    # Most hub titles are the rule cut short ("A host-side health probe ... gets a 301 to…").
    # Indexing both put the same words in the record twice -- inflating BM25 on them and
    # spending recall budget on a repeat (measured 2026-09-23 on a live recall block).
    stem = title.rstrip("…").rstrip(".").rstrip()
    if rule and (rule == title or (stem and rule.startswith(stem))):
        parts = [rule]
    else:
        parts = [title]
        if rule:
            parts.append("RULE: " + rule)
    why = str(item.get("why") or "").strip()
    if why:
        parts.append("WHY: " + why)
    stamp = item.get("verified_as_of") or item.get("written_at")
    if stamp:
        parts.append("as of " + str(stamp)[:10])
    if item.get("verify"):
        parts.append("check: " + str(item["verify"]))
    return "\n".join(p for p in parts if p)


def _as_datetime(value):
    """Chunk timestamps are datetimes in this store; feeds carry ISO strings."""
    if not value:
        return None
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _put(store, feed: str, item: dict, stats: FeedStats, *, dry_run: bool) -> None:
    rid = str(item.get("id") or "")
    if not rid:
        stats.bad_lines += 1
        return
    path = source_path(feed, rid)
    text = record_text(item)
    sha = str(item.get("text_sha") or hashlib.sha256(text.encode("utf-8")).hexdigest())
    getter = getattr(store, "get_source_meta", None)
    if getter is not None and (getter(path) or {}).get("text_sha") == sha:
        stats.unchanged += 1
        return
    stats.put += 1
    if dry_run:
        return
    store.delete_source(path)
    rtype = str(item.get("type") or "record")
    sid = store.upsert_source(path=path, kind=KIND, project=feed, session_id=None,
                              bytes_indexed=len(text), mtime=time.time(),
                              meta={"feed": feed, "record_id": rid, "type": rtype,
                                    "status": item.get("status"), "text_sha": sha,
                                    "version": item.get("version"),
                                    "written_at": item.get("written_at"),
                                    "verified_as_of": item.get("verified_as_of"),
                                    "verify": item.get("verify")})
    try:
        store.add_chunks(sid, [{
            "ordinal": 0, "kind": "feed", "role": "feed", "session_id": None,
            "project": feed, "cwd": None,
            "ts": _as_datetime(item.get("verified_as_of") or item.get("written_at")),
            "content": text, "context_blurb": "%s %s %s" % (feed, rtype, rid),
            "token_est": estimate_tokens(text), "meta": {"feed": feed, "record_id": rid, "type": rtype},
        }])
    except Exception:
        # The source row (with its text_sha) is written first, so a failed chunk write would
        # otherwise read as "unchanged" forever and never become searchable. Measured on the
        # first real feed: 2,288 of 2,288 puts failed that way (an ISO string where a datetime
        # belongs) and the replay skipped every one. Drop the half-written source; retry next pass.
        store.delete_source(path)
        raise


def _revoke(store, feed: str, rid: str, stats: FeedStats, *, dry_run: bool) -> None:
    if not rid:
        stats.bad_lines += 1
        return
    stats.revoked += 1
    if not dry_run:
        store.delete_source(source_path(feed, rid))


def _reset(store, feed: str, rtype: str, stats: FeedStats, *, dry_run: bool) -> None:
    """Drop every record of one type in this feed (a whole-set source re-sent in full)."""
    lister = getattr(store, "list_source_paths", None)
    getter = getattr(store, "get_source_meta", None)
    if lister is None or getter is None:
        stats.notes.append("reset %s skipped: store cannot list sources" % rtype)
        return
    stats.reset += 1
    head = source_path(feed, "")
    for path in list(lister()):
        if not str(path).startswith(head):
            continue
        if rtype and (getter(path) or {}).get("type") != rtype:
            continue
        if not dry_run:
            store.delete_source(path)


def _sync_one(store, feed_file: Path, stats: FeedStats, *, dry_run: bool, from_start: bool) -> None:
    feed = feed_file.stem
    st = feed_file.stat()
    state = {} if from_start else _read_state(feed_file)
    offset = int(state.get("offset") or 0)
    # A shrunk or replaced file (the writer compacted it) is re-read from the start. Every put is
    # idempotent by text_sha, so a full replay costs reads, not writes.
    if st.st_size < offset or state.get("ino") not in (None, getattr(st, "st_ino", None)):
        offset = 0
    with open(feed_file, "rb") as fh:
        fh.seek(offset)
        data = fh.read()
    end = data.rfind(b"\n")
    if end < 0:
        return
    lines = data[:end + 1].split(b"\n")
    if len(lines) > MAX_LINES_PER_PASS:
        lines = lines[:MAX_LINES_PER_PASS]
        stats.notes.append("%s: stopped at %d lines; the rest next pass" % (feed, MAX_LINES_PER_PASS))
    consumed = sum(len(x) + 1 for x in lines)
    stats.read_bytes += consumed
    for raw in lines:
        if not raw.strip():
            continue
        stats.lines += 1
        try:
            item = json.loads(raw)
        except ValueError:
            stats.bad_lines += 1
            continue
        try:
            op = item.get("op")
            if op == "put":
                _put(store, feed, item, stats, dry_run=dry_run)
            elif op == "revoke":
                _revoke(store, feed, str(item.get("id") or ""), stats, dry_run=dry_run)
            elif op == "reset":
                _reset(store, feed, str(item.get("source") or ""), stats, dry_run=dry_run)
            else:
                stats.bad_lines += 1
        except Exception as exc:                              # noqa: BLE001 - one bad record, not the pass
            stats.errors += 1
            log.exception("feed %s record failed: %s (%s)", feed, item.get("id"), exc)
    if not dry_run:
        _write_state(feed_file, {"offset": offset + consumed, "ino": getattr(st, "st_ino", None),
                                 "size_seen": st.st_size, "at": time.time()})


def sync(cfg, store, *, dry_run: bool = False, from_start: bool = False,
         directory: Path | None = None) -> FeedStats:
    """Apply every complete line appended to every feed since the last pass."""
    stats = FeedStats()
    files = feed_files(directory)
    if not files:
        stats.notes.append("no feeds in %s" % (directory or feeds_dir()))
        return stats
    for f in files:
        stats.feeds += 1
        _sync_one(store, f, stats, dry_run=dry_run, from_start=from_start)
    return stats
