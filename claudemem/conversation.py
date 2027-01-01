"""The conversation just before a prompt, read from the tail of the session's own transcript.

Most prompts lean on what came before them ("do it", "is it fixed?"), so the words of the prompt
alone do not say what the work is about. The hook event names the transcript; only its tail is
read, so the cost does not grow with the session. The folders its latest commands worked in are
read too: they name the project outright.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from .text import authored_prompt, collapse_ws, strip_injected_blocks

_TAIL_BYTES = 768 * 1024
_MAX_BYTES = 48 * 1024 * 1024
_MAX_LINE = 400_000  # a longer record is a picture or a file dump, never something said
_CALLS = 40
_SUMMARY = "This session is being continued from a previous conversation"
_TAGS = re.compile(r"<[^>\n]{1,200}>")


def clean(text: str, limit: int) -> str:
    return collapse_ws(_TAGS.sub(" ", strip_injected_blocks(authored_prompt(text or ""))))[:limit]


def _message(record: dict) -> tuple[str, str]:
    """(role, text) of one Claude or Codex transcript record; ("", "") when it is neither."""
    if record.get("isMeta") or record.get("isSidechain"):
        return "", ""
    message = record.get("message") if record.get("type") in ("user", "assistant") else None
    if message is None and record.get("type") == "response_item":
        payload = record.get("payload") or {}
        message = payload if payload.get("type") == "message" else None
    if not isinstance(message, dict):
        return "", ""
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(str(b.get("text") or "") for b in content
                            if isinstance(b, dict)
                            and b.get("type") in ("text", "input_text", "output_text"))
    role = str(message.get("role") or "")
    return (role, content) if role in ("user", "assistant") and isinstance(content, str) else ("", "")


def _summary_focus(text: str) -> str:
    """What a compaction summary says was under way: the part that follows its last heading for it."""
    at = max(text.rfind("Current Work"), text.rfind("Next Step"))
    return text[at:] if at >= 0 else text[text.find(_SUMMARY) + len(_SUMMARY):]


def _places(lines: list[bytes], cwd: str | None) -> list[str]:
    """The project folders under cwd that the latest commands named, most used first."""
    if not cwd or (Path(cwd) / ".git").exists():
        return []
    parts = [re.escape(p) for p in re.split(r"[\\/]+", str(cwd)) if p]
    if not parts:
        return []
    if re.fullmatch(r"[A-Za-z]\\?:", parts[0]):
        letter = parts[0][0]
        parts[0] = f"(?:{letter}:|/{letter})"
    elif str(cwd).startswith("/"):
        parts[0] = "/" + parts[0]
    under = re.compile(r"[\\/]+".join(parts) + r"[\\/]+([\w.-]+)", re.IGNORECASE)
    seen: Counter = Counter()
    calls = 0
    for line in reversed(lines):
        if b'"tool_use"' not in line or len(line) > _MAX_LINE:
            continue
        try:
            content = (json.loads(line).get("message") or {}).get("content")
        except Exception:
            continue
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls += 1
                seen.update(set(under.findall(json.dumps(block.get("input")))))
        if calls >= _CALLS:
            break
    top = [(name, n) for name, n in seen.most_common(6)
           if n >= 2 and name[0] not in "_." and (Path(cwd) / name).is_dir()]
    return [name for name, n in top if n * 3 >= top[0][1]][:2]


def recent(transcript_path: str | None, prompt: str = "", *, cwd: str | None = None, users: int = 2,
           reply_chars: int = 1000) -> dict:
    """{"user": [...], "assistant": [...], "places": [...]}, newest first. Empty on any problem.

    Replies are gathered until there are enough words in them, because during a long turn the
    latest ones are often a single line each."""
    out: dict = {"user": [], "assistant": [], "places": []}
    try:
        size = os.path.getsize(transcript_path)
    except (OSError, TypeError, ValueError):
        return out
    current = clean(prompt, 300)
    span = _TAIL_BYTES
    places: list[str] | None = None
    while True:
        try:
            with open(transcript_path, "rb") as handle:
                handle.seek(max(0, size - span))
                lines = handle.read(span).split(b"\n")
        except OSError:
            return out
        if size > span:
            lines = lines[1:]
        if places is None:
            places = _places(lines, cwd)
        found: dict = {"user": [], "assistant": [], "places": places}
        for line in reversed(lines):
            if len(line) > _MAX_LINE or (b'"text"' not in line and b'"content"' not in line):
                continue
            try:
                role, text = _message(json.loads(line))
            except Exception:
                continue
            if not text:
                continue
            if role == "user" and _SUMMARY in text[:800]:
                # Everything older is what this summary replaced.
                focus = clean(_summary_focus(text), 600)
                if focus and len(found["user"]) < users:
                    found["user"].append(focus)
                return found
            body = clean(text, 300 if role == "user" else 600)
            full = {"user": len(found["user"]) >= users,
                    "assistant": sum(map(len, found["assistant"])) >= reply_chars}
            if all(full.values()):
                return found
            if body and not full[role] and not (role == "user" and body == current):
                found[role].append(body)
        if span >= size or span >= _MAX_BYTES:
            return found
        span *= 4
