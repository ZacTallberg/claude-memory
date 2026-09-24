"""Observer: distill a finished session into a few dated observations.

Raw transcript is a bad memory substrate. It is bulky, near-duplicated across sessions, and
mostly scaffolding around a handful of durable facts -- measured on this box, 81.7% of indexed
chunks were exact duplicates and a single query could spend every delivered slot on one pasted
config file. Filtering that at retrieval time is a tax paid on every prompt forever; distilling
it once per session is paid once and makes the retrievable layer hold conclusions instead of
conversation.

Two stages, deliberately split:

1. A DETERMINISTIC pre-filter picks salient spans (the existing lesson-bearing chunk scan). This
   is cheap, needs no model, and bounds what the model has to read -- important because prefill
   dominates cost on a local endpoint.
2. A MODEL turns those spans into dated observations and, critically, makes the DURABILITY call
   the cue-phrase heuristic cannot: "a rule that will matter in three months" vs "an instruction
   for right now". Measured, that distinction is where the deterministic miner failed -- roughly
   15% of its candidates were durable, the rest were one-off asks, headings, and log pastes.

The model is reached over a plain OpenAI-compatible endpoint and named in config, so it can be
swapped without touching this file. Everything here fails soft: an unreachable or misbehaving
endpoint means no observations, never a broken index pass.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass

from .config import Config
from .log import get_logger
from .promote import _CUE_RE
from .store.base import Store
from .text import collapse_ws

log = get_logger(__name__)

_EPOCH = __import__("datetime").datetime(1970, 1, 1, tzinfo=__import__("datetime").timezone.utc)

KINDS = ("gotcha", "decision", "preference", "fact", "outcome")

SYSTEM_PROMPT = """You distill an engineer's work session into durable memory.

You are given excerpts from one session. Return the observations worth remembering months from
now -- things that would save someone time or stop them repeating a mistake.

KEEP: root causes and how they were found; gotchas and non-obvious behaviour; decisions and the
reason behind them; stable configuration facts (hosts, ports, paths, versions); standing
preferences the person expressed; outcomes that changed the state of the world.

DROP: instructions that applied only to that moment; status updates and progress narration;
headings; raw logs or stack traces; anything that makes no sense on its own; anything you are
not confident is true.

Each observation must be ONE self-contained sentence that a reader with no access to the session
can act on. Name the specific system, file, or command. Never write "the user asked" or "we
discussed" -- state the fact itself.

Return STRICT JSON only, no prose and no code fence:
{"observations":[{"text":"...","kind":"gotcha|decision|preference|fact|outcome","importance":0|1|2}]}
importance: 2 = would cause real damage or waste if forgotten, 1 = useful, 0 = marginal.
Return {"observations":[]} if the session taught nothing durable. Fewer, better observations are
strongly preferred over completeness."""


@dataclass
class ObserveResult:
    sessions: int = 0
    observations: int = 0
    skipped: int = 0
    errors: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _chat(cfg: Config, messages: list[dict]) -> str:
    """One OpenAI-compatible chat call. Returns assistant content ('' on any failure)."""
    obs = cfg.observer
    payload = {"model": obs.model, "messages": messages,
               "max_tokens": obs.max_tokens, "temperature": obs.temperature}
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(obs.api_key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{obs.base_url}/chat/completions",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=obs.timeout_seconds) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    # Reasoning models put their chain of thought in a sibling field and the answer in `content`;
    # an empty `content` with finish_reason=length means max_tokens was spent thinking.
    content = (choice.get("message") or {}).get("content") or ""
    if not content.strip() and choice.get("finish_reason") == "length":
        log.warning("observer: empty content with finish_reason=length; raise observer.max_tokens")
    return content


def _parse_observations(raw: str, cap: int) -> list[dict]:
    """Pull the JSON object out of a model reply, tolerating fences and stray prose."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = text.rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except Exception:
        return []
    out = []
    for item in (data.get("observations") or [])[:cap]:
        if not isinstance(item, dict):
            continue
        body = collapse_ws(str(item.get("text") or ""))
        # A one-word "observation" is a parse artifact, not a memory.
        if len(body) < 25:
            continue
        kind = str(item.get("kind") or "fact").strip().lower()
        if kind not in KINDS:
            kind = "fact"
        try:
            importance = max(0, min(2, int(item.get("importance", 1))))
        except (TypeError, ValueError):
            importance = 1
        out.append({"text": body, "kind": kind, "importance": importance})
    return out


def _sessions_to_observe(cfg: Config, store: Store, limit: int) -> list[str]:
    """Finished sessions with enough substance, newest first, never redoing one."""
    done = store.observed_session_ids()
    try:
        rows = store.recent_sessions(limit=limit * 8, min_chunks=cfg.observer.min_session_chunks)
    except Exception:
        return []
    return [s for s in rows if s not in done][:limit]


def observe(cfg: Config, store: Store, *, session_ids: list[str] | None = None,
            embedder=None, progress=None) -> ObserveResult:
    """Distill sessions into observations. Never raises; degrades to doing nothing."""
    result = ObserveResult()
    if not cfg.observer.enabled:
        return result
    targets = session_ids or _sessions_to_observe(cfg, store, cfg.observer.backfill_sessions)
    for sid in targets:
        try:
            spans = _salient_spans(store, sid, cfg.observer.max_spans)
        except Exception as exc:
            log.warning("observer: span selection failed for %s: %s", sid, exc)
            result.errors += 1
            continue
        if not spans:
            # Nothing salient. Record the session as seen so it is not rescanned forever.
            _mark_empty(store, sid)
            result.skipped += 1
            continue

        excerpt, project, occurred = _render_spans(spans, cfg.observer.max_input_chars)
        try:
            raw = _chat(cfg, [{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": excerpt}])
        except Exception as exc:
            log.warning("observer: endpoint call failed for %s: %s", sid, exc)
            result.errors += 1
            continue

        items = _parse_observations(raw, cfg.observer.max_observations)
        if not items:
            _mark_empty(store, sid)
            result.skipped += 1
            continue

        chunk_ids = [c.id for c in spans]
        for item in items:
            vec = None
            if embedder is not None and getattr(embedder, "available", lambda: False)():
                try:
                    vec = embedder.embed_query(item["text"])
                except Exception:
                    vec = None
            try:
                store.add_observation(session_id=sid, project=project, occurred_on=occurred,
                                      text=item["text"], kind=item["kind"],
                                      importance=item["importance"], source_chunk_ids=chunk_ids,
                                      model=cfg.observer.model, embedding=vec)
                result.observations += 1
            except Exception as exc:
                log.warning("observer: could not store observation for %s: %s", sid, exc)
                result.errors += 1
        result.sessions += 1
        if progress:
            progress(f"observed {sid[:8]}: +{len(items)} observation(s)")
    return result


def _salient_spans(store: Store, session_id: str, limit: int):
    """The parts of a session worth a model's attention, chosen without one.

    Ranked by cue density (the same correction/decision vocabulary the deterministic miner uses)
    with a length prior, because a two-word line carrying "never" is not a lesson. Feeding only
    these keeps prefill bounded, which is what makes per-session distillation affordable on a
    local endpoint.
    """
    chunks = store.chunks_for_sessions([session_id], limit_per_session=400)
    scored = []
    for c in chunks:
        body = c.content or ""
        if len(body) < 80:
            continue
        cues = len(_CUE_RE.findall(body))
        if not cues:
            continue
        scored.append((cues + min(len(body), 2000) / 2000.0, c))
    scored.sort(key=lambda pair: -pair[0])
    picked = [c for _s, c in scored[:limit]]
    # Keep chronological order so the model can read the session as a narrative.
    picked.sort(key=lambda c: (c.ts or _EPOCH, c.id))
    return picked


def _mark_empty(store: Store, session_id: str) -> None:
    """Record a distilled-but-empty session so it is never paid for twice."""
    try:
        store.add_observation(session_id=session_id, project="", occurred_on="",
                              text="", kind="empty", importance=0, source_chunk_ids=[],
                              model="", embedding=None)
    except Exception:
        pass


def _render_spans(spans, max_chars: int) -> tuple[str, str, str]:
    """Flatten salient spans into one bounded excerpt, plus project and date."""
    project = next((c.project for c in spans if c.project), "")
    occurred = ""
    for c in spans:
        if c.ts:
            occurred = c.ts.date().isoformat()
            break
    parts, total = [], 0
    for c in spans:
        piece = f"[{c.role}] {collapse_ws(c.content or '')}"
        if total + len(piece) > max_chars:
            break
        parts.append(piece)
        total += len(piece)
    header = f"Session date: {occurred or 'unknown'}\nProject: {project or 'unknown'}\n\n"
    return header + "\n\n".join(parts), project, occurred
