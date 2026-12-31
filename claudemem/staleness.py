"""State claims age; facts do not. This module makes the difference visible at recall time.

Why (measured 2026-09-10, three misses in one day): a note from 08-13 said two people "still
need" a tenant grant that a human had since granted; a settings default carried "ENVIRONMENT
FACT, verified 2026-08-26: port 8001 is the 26B" the day the port changed; a measurement under a
token cap was written as a REQUIRED rule and copied into two scripts. Every one of them was a
STATE (who has what, what is up, which port serves which model) frozen into prose and injected
later with the same authority as a durable fact.

The rules this module enforces, none of which need a heavy dependency (hooks import it):

* A note's ``asof`` is the date its state was last known true: explicit ``metadata.asof`` wins,
  then the harness's ``metadata.modified``, then the file mtime. Recall always prints it.
* A note whose description or body reads like a state claim is labelled STATE with its age, and
  its ``metadata.verify`` line (a command or URL that returns the current truth) is printed in
  place of trust. Without a verify line the label says so. The reader is told to run the check,
  never to act on the claim.
* ``mem stale`` lists state notes oldest first; ``mem attest`` attaches ``verify``/``asof``;
  ``mem retire`` supersedes a note without a replacement (``status: superseded``), which the
  existing lifecycle then withholds from automatic recall. Frontmatter edits preserve every
  other byte of the file.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from .lifecycle import parse_datetime

#: Phrases that mark a CURRENT-STATE claim rather than a durable fact or a dated event. Kept
#: deliberately literal: a false STATE label costs one extra line; a missed one costs a wrong act.
STATE_PATTERNS: tuple[str, ...] = (
    r"\bstill (?:needs?|lacks?|waiting|pending|open|missing|blocked|broken|red|down|un\w+)\b",
    r"\b(?:is|are|remains?|stays?) (?:currently )?(?:down|up|dark|red|green|blocked|offline|online|"
    r"broken|disabled|enabled|active|inactive|pending|open|closed|live|dead|frozen|paused)\b",
    r"\bnot yet\b",
    # A bare "needs"/"requires" describes how an API works ("needs the object id") as often as a
    # pending condition; only the pending forms count, or a need for a human/tenant action.
    r"\b(?:still|now|yet to be|remains? to be)\s+(?:needs?|requires?|lacks?|missing|granted|done|"
    r"deployed|routed|fixed|wired|enrolled)\b",
    r"\b(?:awaits?|awaiting|pending|blocked on|waiting (?:on|for)|on hold|deferred until)\b",
    r"\b(?:needs?|requires?) (?:a |an |the |his |her |their |your |my )?(?:tenant|admin|human|manual|"
    r"grant|approval|ticket|restart|redeploy|rebuild|reboot|fix|policy|allowlist|permission|role|"
    r"access|credential|password|token|key|cert|sign-?off|go)\b",
    r"\bOPEN (?:manual )?gate\b",
    # A dated SNAPSHOT ("measured 2026-08-04", "live 2026-08-05") is state; a dated EVENT
    # ("shipped 2026-06-16", "fixed 2026-09-04") is history and stays true as written.
    r"\b(?:as of|verified|measured|checked|confirmed|live|red|green|down|up|broken|blocked|pending)"
    r" (?:on |since )?\d{4}-\d{2}-\d{2}\b",
    r"\b(?:currently|right now|at the moment|for now|as of (?:today|now|this (?:writing|session)))\b",
    r"\b(?:measured|verified|deployed|shipped|fixed|running|red|green|live|down|up|broken|dark|"
    r"disabled|enabled|stopped|started) (?:as of )?(?:today|tonight|this (?:morning|afternoon|week))\b",
    r"(?:\bport\s?|:)\d{4,5}\b.{0,40}\b(?:serves?|=|is|runs?)\b",
    r"\b(?:no|only) (?:user )?(?:picker|button|route|service|runner|pipeline)\b",
    r"\b(?:has|have) (?:no|not) (?:been )?\w+ed\b",
    r"\b(?:un(?:granted|deployed|routed|verified|assigned|enrolled|configured|installed))\b",
    r"\b(?:latest|current|newest) (?:version|release|build|model)\b",
    r"\bv?\d+\.\d+\.\d+\b.{0,30}\b(?:is|=) (?:current|latest|live|pinned)\b",
)
_STATE_RE = re.compile("|".join(STATE_PATTERNS), re.I)

#: Body lines that carry the check. Accepted forms: "verify: <cmd>", "**verify:** <cmd>",
#: "- verify: <cmd>". The first one wins.
_VERIFY_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?verify(?:\*\*)?\s*:\s*(.+?)\s*$", re.I | re.M)


def state_signals(text: str, *, limit: int = 6) -> list[str]:
    """The state-claim phrases found in ``text`` (deduplicated, in order), at most ``limit``."""
    return list(_state_signals(text or "", limit))


@lru_cache(maxsize=4096)
def _state_signals(text: str, limit: int) -> tuple[str, ...]:
    """A pure function of the text, and an expensive one: about 10-25 ms for a long note, holding
    the GIL. The warm server's index pass reads every note whenever one changes, so without this
    each edit stalled concurrent recalls for the length of a full scan."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _STATE_RE.finditer(text):
        phrase = re.sub(r"\s+", " ", m.group(0)).strip()
        key = phrase.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(phrase)
        if len(out) >= limit:
            break
    return tuple(out)


def _nested(meta: dict) -> dict:
    nested = meta.get("metadata") if isinstance(meta, dict) else None
    return nested if isinstance(nested, dict) else {}


def note_asof(meta: dict, *, mtime: float | None) -> Optional[datetime]:
    """When the note's state was last known true: ``asof`` > ``modified`` > file mtime."""
    for source in (meta, _nested(meta)):
        for key in ("asof", "as_of", "asOf"):
            ts = parse_datetime(source.get(key))
            if ts:
                return ts
    # Without an explicit asof, the LATER of the harness's `modified` stamp and the file mtime:
    # the stamp is only rewritten by the harness's own Write, so a note appended through a
    # shell keeps a stale `modified` while its mtime moves (measured 2026-09-11: a note edited
    # minutes earlier still read "as of 2026-08-06").
    candidates: list[datetime] = []
    for source in (meta, _nested(meta)):
        ts = parse_datetime(source.get("modified") or source.get("updated"))
        if ts:
            candidates.append(ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc))
    if mtime:
        candidates.append(datetime.fromtimestamp(float(mtime), tz=timezone.utc))
    return max(candidates) if candidates else None


def note_verify(meta: dict, body: str) -> Optional[str]:
    """The check that proves the note's state now: ``metadata.verify`` or a ``verify:`` body line."""
    for source in (meta, _nested(meta)):
        v = source.get("verify")
        if isinstance(v, str) and v.strip():
            return v.strip()
    m = _VERIFY_LINE_RE.search(body or "")
    return m.group(1).strip() if m else None


@dataclass(frozen=True)
class Assessment:
    is_state: bool
    signals: list[str]
    asof: Optional[datetime]
    age_days: Optional[float]
    verify: Optional[str]
    stale: bool          # a state note older than the configured threshold with no verify line

    def label(self) -> str:
        """The one line recall prints under a curated note. Never empty: every note dates itself."""
        when = self.asof.strftime("%Y-%m-%d") if self.asof else "undated"
        age = (f"{int(self.age_days)} d ago" if self.age_days is not None and self.age_days >= 1
               else ("today" if self.age_days is not None else "age unknown"))
        if not self.is_state:
            return f"as of {when} ({age})"
        if self.verify:
            return f"STATE as of {when} ({age}) · verify before acting: {self.verify}"
        return (f"STATE as of {when} ({age}) · UNVERIFIED — no verify line; check the live "
                f"surface before acting on it")


def assess(*, description: str, body: str, meta: dict, mtime: float | None,
           now: datetime | None = None, stale_days: float = 7.0) -> Assessment:
    """Judge one note. Reads ``meta`` for explicit ``asof``/``verify``; otherwise derives them."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    # The description is the injected surface, so one state phrase there makes the note STATE.
    # A body mention alone does not: dated narrative sections legitimately say "pending" about
    # the day they describe. A body that is MOSTLY pending state (3+ distinct phrases) counts.
    desc_signals = state_signals(description or "")
    body_signals = state_signals(body or "")
    signals = desc_signals + [s for s in body_signals if s.casefold() not in {d.casefold() for d in desc_signals}]
    asof = note_asof(meta or {}, mtime=mtime)
    age = (current - asof).total_seconds() / 86400.0 if asof else None
    verify = note_verify(meta or {}, body or "")
    is_state = bool(desc_signals) or len(body_signals) >= 3
    stale = bool(is_state and not verify and (age is None or age >= stale_days))
    return Assessment(is_state=is_state, signals=signals, asof=asof, age_days=age,
                      verify=verify, stale=stale)


def assess_fact(fact, *, now: datetime | None = None, stale_days: float = 7.0) -> Assessment:
    """``assess`` for a stored Fact: trusts indexed ``meta`` fields when present, derives otherwise."""
    meta = dict(fact.meta or {})
    # The indexer stores asof/verify/state_signals at index time; an older index lacks them and
    # the derivation below still answers from description + body.
    if meta.get("state_signals") is not None and "asof" in meta:
        current = now or datetime.now(timezone.utc)
        asof = parse_datetime(meta.get("asof"))
        age = (current - asof).total_seconds() / 86400.0 if asof else None
        verify = meta.get("verify") or None
        signals = list(meta.get("state_signals") or [])
        is_state = bool(signals)
        stale = bool(is_state and not verify and (age is None or age >= stale_days))
        return Assessment(is_state=is_state, signals=signals, asof=asof, age_days=age,
                          verify=verify, stale=stale)
    return assess(description=fact.description, body=fact.body, meta={"metadata": meta},
                  mtime=fact.mtime, now=now, stale_days=stale_days)


# ----------------------------------------------------------------------------------------------
# Frontmatter editing: add keys under ``metadata:`` preserving every other byte.
# ----------------------------------------------------------------------------------------------
_FRONT_RE = re.compile(r"^(﻿?---\s*\n)(.*?)(\n---\s*\n)", re.DOTALL)


def _set_metadata_keys(text: str, updates: dict[str, str]) -> str:
    """Return ``text`` with ``updates`` written under the frontmatter ``metadata:`` block.

    Existing keys under ``metadata:`` are replaced in place; new keys are appended to the block;
    a note without ``metadata:`` gets one at the end of its frontmatter; a note without any
    frontmatter gets a minimal one. Nothing outside the touched lines changes.
    """
    m = _FRONT_RE.match(text)
    if not m:
        front = "---\nmetadata:\n" + "".join(f"  {k}: {_yaml_scalar(v)}\n" for k, v in updates.items()) + "---\n"
        return front + text
    head, block, tail = m.group(1), m.group(2), m.group(3)
    lines = block.split("\n")
    meta_idx = next((i for i, ln in enumerate(lines) if re.match(r"^metadata:\s*$", ln)), None)
    if meta_idx is None:
        lines.append("metadata:")
        meta_idx = len(lines) - 1
    # The metadata block ends at the next top-level (non-indented, non-empty) line.
    end = len(lines)
    for i in range(meta_idx + 1, len(lines)):
        if lines[i].strip() and not lines[i].startswith((" ", "\t")):
            end = i
            break
    pending = dict(updates)
    for i in range(meta_idx + 1, end):
        km = re.match(r"^(\s+)([A-Za-z_][\w-]*)\s*:", lines[i])
        if km and km.group(2) in pending:
            lines[i] = f"{km.group(1)}{km.group(2)}: {_yaml_scalar(pending.pop(km.group(2)))}"
    insert_at = end
    for k, v in pending.items():
        lines.insert(insert_at, f"  {k}: {_yaml_scalar(v)}")
        insert_at += 1
    return head + "\n".join(lines) + tail + text[m.end():]


def _yaml_scalar(value: str) -> str:
    s = str(value)
    if s == "" or re.search(r"[:#\[\]{}&*!|>'\"%@`]|^\s|\s$|^[-?]", s) or s.lower() in ("yes", "no", "true", "false", "null", "~"):
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return s


def attest(path: Path, *, verify: str | None, asof: str | None) -> dict:
    """Attach the check (and/or the date) to a note. Returns what was written."""
    text = path.read_text(encoding="utf-8")
    updates: dict[str, str] = {}
    if verify:
        updates["verify"] = verify.strip()
    if asof:
        parsed = parse_datetime(asof)
        if not parsed:
            raise ValueError(f"asof is not a date: {asof!r}")
        updates["asof"] = parsed.strftime("%Y-%m-%d")
    if not updates:
        raise ValueError("nothing to attest: give --verify and/or --asof")
    new = _set_metadata_keys(text, updates)
    if new != text:
        from .note_io import atomic_write_text
        atomic_write_text(path, new)
    return {"path": str(path), "written": updates, "changed": new != text}


def retire(path: Path, *, superseded_by: str, reason: str = "",
           now: datetime | None = None) -> dict:
    """Mark a note superseded with no replacement note: the live surface named in
    ``superseded_by`` (a note name, a URL, a command, or a sentence) is where the truth lives now.
    The lifecycle already withholds ``status: superseded`` from automatic recall; the body gets a
    leading RETIRED line so a human reading the file sees it first.
    """
    current = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    text = path.read_text(encoding="utf-8")
    updates = {"status": "superseded", "superseded_by": superseded_by.strip(),
               "retired_at": current}
    new = _set_metadata_keys(text, updates)
    m = _FRONT_RE.match(new)
    banner = (f"> RETIRED {current}: superseded by {superseded_by.strip()}"
              + (f" — {reason.strip()}" if reason.strip() else "") + "\n\n")
    if m:
        new = new[:m.end()] + banner + new[m.end():]
    else:
        new = banner + new
    from .note_io import atomic_write_text
    atomic_write_text(path, new)
    return {"path": str(path), "written": updates, "changed": True}


def iter_stale(notes: Iterable, *, now: datetime | None = None, stale_days: float = 7.0,
               include_verified: bool = False) -> list[dict]:
    """Rows for ``mem stale``: every state note (oldest first) that lacks a verify line, or all
    state notes when ``include_verified``. ``notes`` are NoteData (from facts.load_notes)."""
    from .lifecycle import ACTIVE_STATUSES
    rows: list[dict] = []
    for nd in notes:
        status = str((nd.lifecycle or {}).get("status") or "active").casefold()
        if status not in ACTIVE_STATUSES:
            continue
        a = assess(description=nd.description, body=nd.body,
                   meta={"metadata": {"asof": getattr(nd, "asof", None),
                                      "verify": getattr(nd, "verify", None),
                                      "modified": None}},
                   mtime=nd.mtime, now=now, stale_days=stale_days)
        if not a.is_state:
            continue
        if a.verify and not include_verified:
            continue
        rows.append({
            "name": nd.name, "path": nd.path, "project": nd.project, "type": nd.type,
            "asof": a.asof.strftime("%Y-%m-%d") if a.asof else None,
            "age_days": round(a.age_days, 1) if a.age_days is not None else None,
            "verify": a.verify, "stale": a.stale, "signals": a.signals,
            "description": nd.description[:200],
        })
    rows.sort(key=lambda r: (-(r["age_days"] or 1e9), r["name"]))
    return rows
