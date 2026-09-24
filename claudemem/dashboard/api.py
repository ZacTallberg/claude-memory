"""All dashboard + hook-server endpoints. JSON API for the UI, plus the warm
/api/recall and /api/unify the hooks call, plus a few HTML fragments for HTMX."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from claudemem.indexer import index as run_index
from claudemem.conflict_service import synchronize_fact_conflicts
from claudemem.config import load_config
from claudemem.facts import load_note, load_notes
from claudemem.log import get_logger
from claudemem.memory_types import find_claim_conflicts
from claudemem.paths import (is_curated_note_path, killed, project_from_cwd,
                             project_identity, set_killed)
from claudemem.recall_format import format_recall, format_unify
from claudemem.security import redact_secrets
from claudemem.text import human_age, recall_query, should_recall, snippet

log = get_logger(__name__)

from .render import md_to_html
from .state import get_state

router = APIRouter()

# ---- hook-request admission control ----
# The hooks give up after ~4s and fall back to keyword-only, but `asyncio.to_thread` cannot be
# cancelled: the thread ran to completion regardless. Every abandoned prompt therefore leaked a
# worker that still contended for the store lock, so latency grew with the number of prompts ever
# abandoned (measured p90 107s, max 240s) until the server answered nothing at all. Bounding
# admission caps the damage, and a server-side deadline stops us computing an answer no client is
# still waiting for.
_delivery_cfg = load_config().delivery
HOOK_CONCURRENCY = int(os.environ.get("CLAUDEMEM_HOOK_CONCURRENCY",
                                      str(_delivery_cfg.hook_concurrency)))
HOOK_DEADLINE_S = float(os.environ.get("CLAUDEMEM_HOOK_DEADLINE_S",
                                       str(_delivery_cfg.server_deadline_seconds)))
# A timeout cannot cancel work already running in a Python thread. The former asyncio
# semaphore was released as soon as wait_for timed out, even though to_thread kept running,
# so every abandoned request admitted a replacement and the process grew an unbounded queue
# of zombie recalls. A thread semaphore is released by the worker itself, only when the real
# work ends; saturation therefore stays truly bounded.
_hook_slots = threading.BoundedSemaphore(HOOK_CONCURRENCY)
_hook_pool = ThreadPoolExecutor(max_workers=HOOK_CONCURRENCY, thread_name_prefix="memory-hook")
_shed = {"recall": 0, "unify": 0}


async def _bounded(kind: str, work, empty: dict, trace: dict | None = None) -> dict:
    """Run `work` in a thread under an admission cap and a wall-clock deadline.

    Returns `empty` instead of blocking when saturated or too slow — the caller's fallback is
    keyword-only recall, which is strictly better than a hang. Shedding is counted, never silent.

    ``trace``, when given, is the dict the work fills with its phase timings. A request that
    times out used to leave nothing but "exceeded 12.0s deadline"; now the worker, which keeps
    running after its caller gave up, logs where its time went when it does finish.
    """
    if not _hook_slots.acquire(blocking=False):
        _shed[kind] += 1
        log.warning("%s shed: %d concurrent requests already in flight", kind, HOOK_CONCURRENCY)
        return {**empty, "shed": True}
    if trace is not None:
        trace["_submitted"] = time.perf_counter()

    def guarded():
        try:
            return work()
        finally:
            _hook_slots.release()
            if trace is not None and trace.get("_abandoned"):
                log.warning("%s finished %d ms after its caller gave up; phases=%s", kind,
                            int((time.perf_counter() - trace["_abandoned"]) * 1000),
                            {k: v for k, v in trace.items() if not k.startswith("_")})

    future = asyncio.get_running_loop().run_in_executor(_hook_pool, guarded)
    try:
        # Shielding is deliberate: the caller gets its bounded fallback at the deadline,
        # while the real worker retains its admission slot until it actually exits.
        return await asyncio.wait_for(asyncio.shield(future), timeout=HOOK_DEADLINE_S)
    except asyncio.TimeoutError:
        _shed[kind] += 1
        if trace is not None:
            trace["_abandoned"] = time.perf_counter()
        log.warning("%s exceeded %.1fs deadline; returning empty; phases so far=%s", kind,
                    HOOK_DEADLINE_S,
                    {k: v for k, v in (trace or {}).items() if not k.startswith("_")})
        return {**empty, "timeout": True}
    except Exception as e:
        _shed[kind] += 1
        log.warning("%s failed: %s: %s", kind, type(e).__name__, e)
        return {**empty, "error": type(e).__name__}


# ---- index progress broker (for SSE) ----
_progress: deque[str] = deque(maxlen=1000)
_index_running = False
_index_lock = threading.Lock()
_last_index_started = 0.0
_last_index_finished = 0.0
_last_index_error: str | None = None
_last_retrieval = {"mode": "never", "ts": 0.0, "latency_ms": None, "completed": 0}
_delivery = {"delivered": 0, "miss": 0, "last": None}


def _positive_ids(values) -> list[int]:
    """Normalize bounded evidence ids supplied by a local HTTP client."""
    out: list[int] = []
    for raw in values if isinstance(values, list) else []:
        try:
            item_id = int(raw)
        except (TypeError, ValueError):
            continue
        if item_id > 0 and item_id not in out:
            out.append(item_id)
        if len(out) >= 50:
            break
    return out


def _push(msg: str) -> None:
    _progress.append(f"{time.strftime('%H:%M:%S')} {msg}")


def start_index_job(*, full: bool = False, promote: bool = False,
                    only_provider: str | None = None, reason: str = "api",
                    min_interval_s: float = 0.0) -> dict:
    """Start one warm-process index pass, deduplicating and debouncing all callers."""
    global _index_running, _last_index_started, _last_index_finished, _last_index_error
    if only_provider not in (None, "claude", "codex"):
        return {"started": False, "reason": "invalid provider"}
    now = time.time()
    with _index_lock:
        if _index_running:
            return {"started": False, "reason": "already running"}
        if min_interval_s and now - _last_index_started < min_interval_s:
            return {"started": False, "reason": "debounced"}
        _index_running = True
        _last_index_started = now
        _last_index_error = None

    def job():
        global _index_running, _last_index_finished, _last_index_error
        st = get_state()
        try:
            suffix = " (full)" if full else ""
            if only_provider:
                suffix += f" ({only_provider})"
            _push(f"index started [{reason}]{suffix}")
            run_index(st.cfg, st.store, full=full, progress=_push,
                      only_provider=only_provider)
            if promote:
                from claudemem.promote import mine_candidates
                drafted = mine_candidates()
                _push(f"promotion scan complete: {drafted} drafted")
            _push("index complete")
        except Exception as e:
            _last_index_error = f"{type(e).__name__}: {e}"
            _push(f"index error: {_last_index_error}")
        finally:
            _last_index_finished = time.time()
            _index_running = False

    threading.Thread(target=job, daemon=True, name="memory-live-index").start()
    return {"started": True, "reason": reason}


def live_index_loop() -> None:
    """Continuously tail active Claude/Codex rollouts into shared memory."""
    cfg = get_state().cfg
    interval = cfg.index.live_interval_seconds
    if interval <= 0:
        return
    time.sleep(min(15, interval))
    while True:
        start_index_job(reason="live-sync", min_interval_s=max(1, interval * 0.8))
        time.sleep(interval)


# ---- serializers ----
def _result_json(x) -> dict:
    c = x.chunk
    return {
        "id": c.id, "kind": "transcript", "project": c.project, "session": c.session_id,
        "role": c.role, "block": c.kind, "ts": c.ts.isoformat() if c.ts else None,
        "age": human_age(c.ts), "score": round(float(x.score), 4), "reranked": x.reranked,
        "title": f"{c.project} · {c.role}/{c.kind}", "snippet": snippet(c.content, 400),
    }


def _fact_brief(f) -> dict:
    return {"id": f.id, "kind": "fact", "type": f.type,
            "title": redact_secrets(f.title)[0],
            "description": redact_secrets(f.description)[0],
            "project": f.project, "path": f.path,
            "tags": f.tags,
            "memory_kind": (f.meta or {}).get("memory_kind", "semantic"),
            "importance": (f.meta or {}).get("importance", 0.7),
            "conflict_ids": list((f.meta or {}).get("conflict_ids") or []),
            "lifecycle": {key: (f.meta or {}).get(key) for key in (
                "status", "visibility", "confidence", "valid_from", "valid_to",
                "supersedes", "superseded_by", "provenance")}}


def _mcp_result(x) -> dict:
    c = x.chunk
    return {
        "id": c.id, "kind": "transcript", "project": c.project,
        "session": c.session_id, "role": c.role, "block": c.kind,
        "ts": c.ts.isoformat() if c.ts else None, "score": round(float(x.score), 4),
        "reranked": bool(x.reranked), "content": redact_secrets(c.content)[0],
    }


def _mcp_fact(f) -> dict:
    return {
        "id": f.id, "kind": "fact", "type": f.type,
        "title": redact_secrets(f.title)[0], "name": redact_secrets(f.name)[0],
        "description": redact_secrets(f.description)[0], "project": f.project,
        "tags": list(f.tags or []), "path": f.path,
        "origin_session_id": f.origin_session_id,
        "memory_kind": (f.meta or {}).get("memory_kind", "semantic"),
        "importance": (f.meta or {}).get("importance", 0.7),
        "claims": list((f.meta or {}).get("claims") or []),
        "conflict_ids": list((f.meta or {}).get("conflict_ids") or []),
        "lifecycle": {key: (f.meta or {}).get(key) for key in (
            "status", "visibility", "confidence", "valid_from", "valid_to",
            "supersedes", "superseded_by", "provenance")},
    }


# ================= warm hook endpoints =================
@router.post("/api/recall")
async def api_recall(req: Request):
    body = await req.json()
    st = get_state()
    cfg = st.cfg
    prompt = (body.get("prompt") or "")
    session_id = body.get("session_id")
    request_id = str(body.get("request_id") or "")[:64]
    if not should_recall(prompt, cfg.recall.min_terms):
        return {"additionalContext": "", "n_recalled": 0, "n_facts": 0,
                "retrieval_mode": "skipped"}
    query = recall_query(prompt, body.get("cwd"))

    def work():
        from claudemem.receipts import chunk_key, fact_key, load as load_receipt

        t0 = time.time()
        clock = [time.perf_counter()]
        trace["queued_ms"] = int((clock[0] - trace.get("_submitted", clock[0])) * 1000)

        def mark(name):
            now = time.perf_counter()
            trace[name] = int((now - clock[0]) * 1000)
            clock[0] = now

        qv = st.retriever.embed_query(query)  # embed once, reuse for chunks + facts
        mark("embed_ms")
        mode = "hybrid" if qv else "keyword-only"
        # What this session already holds is not sent again. Ask for twice the slots so the
        # ones freed by the receipt are filled by the next-best records rather than left empty.
        held_keys = load_receipt(session_id)
        # Transcripts are NEVER cross-encoded on the prompt path: 30 passages of up to 2,000
        # chars cost 2.6-3.6 s on this CPU and were the whole of the measured 7.0 s p50. The
        # prompt-path rerank is the short-field note rerank below (reranker.hot_path).
        results = st.retriever.search(query, tier="hot", exclude_session=session_id,
                                      k=cfg.recall.top_k * 2, qvec=qv, do_rerank=False)
        results = [r for r in results if chunk_key(r.chunk) not in held_keys][:cfg.recall.top_k]
        mark("chunks_ms")
        facts, held = [], []
        if cfg.recall.include_facts:
            ranked = st.retriever.search_facts(
                query, cfg.recall.facts_k * 2, qvec=qv, automatic=True,
                project=project_from_cwd(body.get("cwd")),
                project_labels=project_identity(body.get("cwd")),
                rerank_short=cfg.reranker.hot_path)
            facts = [f for f in ranked if fact_key(f) not in held_keys][:cfg.recall.facts_k]
            held = [f for f in ranked if fact_key(f) in held_keys][:cfg.recall.facts_k]
        mark("notes_ms")
        from claudemem.knowledge_feed import owned_feed_records
        feeds, feed_owner = owned_feed_records(st.retriever, query, qv, held_keys, cfg)
        mark("feeds_ms")
        blocks: dict = {}
        text = format_recall(results, facts, cfg, request_id=request_id, blocks=blocks,
                             held=held, feeds=feeds)
        mark("format_ms")
        latency = int((time.time() - t0) * 1000)
        # Do not put telemetry writes on the prompt path. Completion and client delivery remain
        # separate counters in /healthz; the hook receipt is the only durable injection row.
        _last_retrieval.update(mode=mode, ts=time.time(), latency_ms=latency,
                               completed=int(_last_retrieval.get("completed") or 0) + 1)
        return {"additionalContext": text, "n_recalled": len(results), "n_facts": len(facts),
                "n_feeds": len(feeds), "feed_owner": feed_owner,
                "latency_ms": latency, "retrieval_mode": mode, "vector_used": bool(qv),
                "chunk_ids": [result.chunk.id for result in results],
                "fact_ids": [fact.id for fact in facts],
                "n_held": len(held), "receipt_blocks": blocks,
                "phases": {k: v for k, v in trace.items() if not k.startswith("_")},
                "request_id": request_id}

    trace: dict = {}
    return await _bounded("recall", work,
                          {"additionalContext": "", "n_recalled": 0, "n_facts": 0,
                           "request_id": request_id}, trace=trace)


@router.post("/api/delivery")
async def api_delivery(req: Request):
    """Persist what a client accepted, separately from what the server computed."""
    body = await req.json()
    status = str(body.get("status") or "")
    client = str(body.get("client") or "hook")
    kind = str(body.get("kind") or "recall")
    if (status not in ("delivered", "miss") or client not in ("hook", "mcp")
            or kind not in ("recall", "unify")):
        return JSONResponse({"ok": False, "error": "invalid delivery receipt"}, status_code=400)
    request_id = str(body.get("request_id") or "")[:64]
    mode = str(body.get("retrieval_mode") or "unknown")[:32]
    details = {"request_id": request_id, "delivery_status": status, "client": client,
               "kind": kind,
               "retrieval_mode": mode, "vector_used": bool(body.get("vector_used")),
               "chunk_ids": _positive_ids(body.get("chunk_ids")),
               "fact_ids": _positive_ids(body.get("fact_ids"))}
    phases = body.get("phases")
    if isinstance(phases, dict):
        details["phases"] = {str(k)[:24]: int(v) for k, v in list(phases.items())[:12]
                             if isinstance(v, (int, float))}

    def persist_receipt():
        get_state().store.log_injection(
            hook=f"{client}-{kind}-{status}", session_id=body.get("session_id"),
            prompt_excerpt=str(body.get("prompt_excerpt") or "")[:200],
            n_recalled=max(0, int(body.get("n_recalled") or 0)),
            n_facts=max(0, int(body.get("n_facts") or 0)),
            chars=max(0, int(body.get("chars") or 0)),
            latency_ms=max(0, int(body.get("latency_ms") or 0)), details=details,
        )

    try:
        await asyncio.wait_for(asyncio.to_thread(persist_receipt), timeout=0.5)
        _delivery[status] += 1
        _delivery["last"] = {"ts": time.time(), **details}
    except Exception as e:
        return JSONResponse({"ok": False, "error": type(e).__name__}, status_code=503)
    return {"ok": True, "request_id": request_id}


@router.post("/api/unify")
async def api_unify(req: Request):
    body = await req.json()
    st = get_state()
    cfg = st.cfg
    session_id = body.get("session_id")

    def work():
        t0 = time.time()
        tmap = st.store.facts_titles_map()
        try:
            pending = len(st.store.list_promotions("pending"))
        except Exception:
            pending = 0
        text = format_unify(tmap, cfg, pending_promotions=pending)
        return {"additionalContext": text, "n_facts": sum(len(v) for v in tmap.values()),
                "latency_ms": int((time.time() - t0) * 1000)}

    return await _bounded("unify", work, {"additionalContext": ""})


@router.post("/api/mcp/search")
async def api_mcp_search(req: Request):
    """Shared warm search for lightweight per-client MCP stdio processes."""
    body = await req.json()
    query = (body.get("query") or "").strip()
    k = max(1, min(int(body.get("k") or 8), 50))
    rerank = bool(body.get("rerank", True))
    kind = body.get("kind") or "all"
    if not query:
        return {"query": query, "results": [], "facts": []}
    st = get_state()

    def work():
        qvec = st.retriever.embed_query(query)
        mode = "hybrid" if qvec else "keyword-only"
        results = []
        facts = []
        if kind in ("all", "transcripts"):
            results = st.retriever.search(
                query, tier=("full" if rerank else "hot"), k=k,
                do_rerank=rerank, qvec=qvec,
            )
        if kind in ("all", "facts"):
            facts = st.retriever.search_facts(query, k, qvec=qvec)
        return {"query": query, "results": [_mcp_result(x) for x in results],
                "facts": [_mcp_fact(f) for f in facts], "retrieval_mode": mode,
                "vector_used": bool(qvec)}

    return await asyncio.to_thread(work)


@router.post("/api/mcp/index-note")
async def api_mcp_index_note(req: Request):
    """Index one already-written curated note with the singleton warm embedder."""
    body = await req.json()
    st = get_state()
    try:
        path = Path(str(body.get("path") or "")).resolve()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if not path.is_file() or not is_curated_note_path(path, st.cfg):
        return JSONResponse({"ok": False, "error": "refused note path"}, status_code=400)
    project = str(body.get("project") or path.parent.parent.name)

    def work():
        nd = load_note(path, project)
        if nd is None:
            return {"ok": False, "error": "note parse failed"}
        embedding = None
        if st.embedder.available():
            embedding = st.embedder.embed_documents(
                [" ".join([nd.title, nd.description, nd.body])]
            )[0]
        fid = st.store.upsert_fact(
            path=nd.path, project=nd.project, name=nd.name, title=nd.title,
            description=nd.description, type=nd.type, tags=nd.tags,
            origin_session_id=nd.origin_session_id, body=nd.body, embedding=embedding,
            mtime=nd.mtime, meta={"wikilinks": nd.wikilinks, "lifecycle_schema": 2,
                                 "memory_kind": nd.memory_kind, "importance": nd.importance,
                                 "claims": nd.claims, "conflict_ids": [], **nd.lifecycle},
        )
        synchronize_fact_conflicts(st.cfg, st.store)
        return {"ok": True, "fact_id": fid, "vector_indexed": embedding is not None}

    return await asyncio.to_thread(work)


# ================= search =================
@router.get("/api/search")
async def api_search(q: str = Query(""), kind: str = Query("all"),
                     k: int = Query(10), rerank: bool = Query(True)):
    st = get_state()
    if not q.strip():
        return {"results": [], "facts": [], "timing_ms": 0}

    def work():
        t0 = time.time()
        results, facts = [], []
        qv = st.retriever.embed_query(q)  # embed once, reuse for chunks + facts
        if kind in ("all", "transcripts"):
            res = st.retriever.search(q, tier=("full" if rerank else "hot"), k=k, do_rerank=rerank, qvec=qv)
            results = [_result_json(x) for x in res]
        if kind in ("all", "facts"):
            facts = [_fact_brief(f) for f in st.retriever.search_facts(q, k, qvec=qv)]
        return {"results": results, "facts": facts, "timing_ms": int((time.time() - t0) * 1000)}

    return await asyncio.to_thread(work)


@router.get("/ui/search", response_class=HTMLResponse)
async def ui_search(q: str = Query(""), rerank: bool = Query(True)):
    if not q.strip():
        return HTMLResponse("")
    data = await api_search(q=q, kind="all", k=10, rerank=rerank)
    rows = []
    for f in data["facts"]:
        rows.append(f'<div class="hit fact"><span class="badge {f["type"]}">{f["type"]}</span>'
                    f'<a class="t" href="#" hx-get="/ui/fact/{f["id"]}" hx-target="#detail">{f["title"]}</a>'
                    f'<div class="d">{f["description"]}</div><div class="m">{f["project"]}</div></div>')
    for r in data["results"]:
        rows.append(f'<div class="hit"><span class="badge data">recall {r["score"]}</span>'
                    f'<div class="t">{r["title"]}</div><div class="d">{r["snippet"]}</div>'
                    f'<div class="m">{r["project"]} · {r["session"]} · {r["age"]}</div></div>')
    return HTMLResponse(f'<div class="meta">{data["timing_ms"]} ms · {len(data["results"])} recalls · '
                        f'{len(data["facts"])} notes</div>' + "".join(rows) or "<div class='meta'>no hits</div>")


# ================= facts / notes =================
@router.get("/api/facts")
async def api_facts(project: str | None = None, type: str | None = None):
    st = get_state()
    return {"facts": [_fact_brief(f) for f in st.store.list_facts(project=project, type=type)]}


@router.get("/api/fact/{fid}")
async def api_fact(fid: int):
    st = get_state()
    f = st.store.get_fact(fid)
    if not f:
        return {"error": "not found"}
    d = _fact_brief(f)
    safe_body = redact_secrets(f.body)[0]
    d["body"] = safe_body
    d["body_html"] = md_to_html(safe_body)
    d["origin_session_id"] = f.origin_session_id
    return d


@router.get("/ui/fact/{fid}", response_class=HTMLResponse)
async def ui_fact(fid: int):
    st = get_state()
    f = st.store.get_fact(fid)
    if not f:
        return HTMLResponse("<div class='meta'>not found</div>")
    return HTMLResponse(
        f'<div class="fact-detail"><div class="badge {f.type}">{f.type}</div>'
        f'<h2>{f.title}</h2><div class="m">{f.project} · {f.path}</div>'
        f'<div class="body">{md_to_html(redact_secrets(f.body)[0])}</div></div>')


# ================= graph / metrics / stats =================
@router.get("/api/graph")
async def api_graph():
    return get_state().store.graph()


@router.get("/api/conflicts")
async def api_conflicts():
    """Derived contradictions among explicit, single-valued temporal claims."""
    notes = load_notes(get_state().cfg)
    conflicts = find_claim_conflicts(notes)
    return {"count": len(conflicts), "conflicts": conflicts}


@router.get("/api/metrics")
async def api_metrics():
    st = get_state()
    out = {}
    for m in ("chunks", "chunks_embedded", "facts", "sources", "recall_at_k"):
        out[m] = [{"ts": str(r["ts"]), "value": r["value"]} for r in st.store.metric_series(m)]
    return out


_probe_sem = asyncio.Semaphore(1)
_last_store_ok = {"ts": time.time()}

# A BUSY store is not a WEDGED store. The first version of this endpoint failed on any single
# probe that exceeded 2s, and a probe that merely queued behind an in-flight recall does that
# routinely - so the supervisor restarted a perfectly healthy server every ~3 minutes, and each
# restart dropped the models and made the next probe slower still. The failure being guarded
# against lasted SEVEN DAYS; the signal must therefore be SUSTAINED unresponsiveness, never one
# slow sample. Over-firing is not a stricter guard, it is a guard someone turns off.
PROBE_DEADLINE_S = float(os.environ.get("CLAUDEMEM_PROBE_DEADLINE_S", "8"))
# Chosen against the failure being guarded, not against a stopwatch. The real wedge lasted SEVEN
# DAYS, so catching it in three minutes is ample; meanwhile this workstation routinely runs down
# to ~200MB free with several agent sessions open, and the OS pages the embedding model out (the
# server's working set was observed collapsing 323MB -> 21MB). A recall then pays a page-in cost
# of seconds. Restarting for that is actively harmful - it drops the models and guarantees the
# next request is slow too. The threshold must sit above the worst LEGITIMATE stall.
WEDGE_AFTER_S = float(os.environ.get("CLAUDEMEM_WEDGE_AFTER_S", "180"))


@router.get("/livez")
async def livez():
    """Process/event-loop liveness only; never touch the store or model state.

    Supervisors must not restart a healthy process merely because a legitimate index pass
    holds the store busy. Readiness and degradation remain visible through ``/healthz``.
    """
    return {"ok": True, "pid": os.getpid()}


@router.get("/healthz")
async def healthz():
    """Liveness + store responsiveness, for the hook watchdog and the supervisor.

    The original probe was `socket.create_connection(...)`, which only proved something was bound
    to the port. A server whose store lock was held forever kept accepting TCP in 88ms, so the
    watchdog called it healthy for seven days while every recall silently fell back to
    keyword-only. This endpoint reports:
        200  = event loop alive, and the store has answered within WEDGE_AFTER_S
               (including "busy" / "slow" - transient contention is normal, not a fault)
        503  = the store has not completed a single operation in WEDGE_AFTER_S, or it errored
               -> genuinely wedged, restart me
        none = the event loop itself is wedged -> restart me
    """
    now = time.time()
    out = {"ok": True, "shed": dict(_shed),
           "inflight": max(0, HOOK_CONCURRENCY - _hook_slots._value)}  # noqa: SLF001
    since_ok = now - _last_store_ok["ts"]

    if _probe_sem.locked():
        # A probe is already inside the store. Don't spawn another thread to ask the same
        # question - just report, and let the elapsed-time rule below decide if it is a wedge.
        out["store"] = f"busy (probe in flight, {since_ok:.0f}s since last ok)"
    else:
        async with _probe_sem:
            try:
                await asyncio.wait_for(asyncio.to_thread(lambda: get_state().store.counts()),
                                       timeout=PROBE_DEADLINE_S)
                _last_store_ok["ts"] = time.time()
                since_ok = 0.0
                out["store"] = "ok"
            except asyncio.TimeoutError:
                out["store"] = f"slow (no answer in {PROBE_DEADLINE_S:.0f}s)"
            except Exception as e:
                # A raising store is unambiguous - report it at once, no patience required.
                out.update(ok=False, store=f"error: {type(e).__name__}: {e}")
                return JSONResponse(out, status_code=503)

    if since_ok > WEDGE_AFTER_S:
        out.update(ok=False, store=f"WEDGED: no successful store op in {since_ok:.0f}s")
        return JSONResponse(out, status_code=503)
    st = get_state()
    embedder = getattr(st, "embedder", None)
    embedder_available = bool(embedder and embedder.available())
    out.update(embedder_available=embedder_available,
               retrieval_mode=("hybrid" if embedder_available else "keyword-only"),
               last_retrieval=dict(_last_retrieval),
               delivery=dict(_delivery),
               live_index={"running": _index_running,
                           "last_started": _last_index_started,
                           "last_finished": _last_index_finished,
                           "last_error": _last_index_error})
    return out


@router.get("/api/stats")
async def api_stats():
    st = get_state()
    h = st.store.health()
    h.update({"embedder": getattr(st.embedder, "name", "?"),
              "embedder_available": st.embedder.available(),
              "reranker": getattr(st.reranker, "name", "noop"),
              "reranker_available": st.reranker.available(),
              "killswitch": killed()})
    return h


# ================= injections (audit window) =================
_DELIVERY_HOOKS = {
    "hook-recall-delivered", "hook-recall-miss", "mcp-recall-delivered", "mcp-recall-miss",
    "hook-unify-delivered", "hook-unify-miss", "recall-fallback", "unify-fallback",
    "mcp-recall-fallback",
}


def _is_delivery_row(row: dict) -> bool:
    return row.get("hook") in _DELIVERY_HOOKS


@router.get("/api/injections")
async def api_injections(limit: int = 50):
    # This audit view answers "what reached a client?" Legacy server-side rows predate receipts
    # and cannot prove delivery, so they remain stored but do not masquerade as injections here.
    rows = get_state().store.recent_injections(max(limit * 20, limit))
    delivered = [r for r in rows if _is_delivery_row(r)][:limit]
    return {"injections": [dict(r, ts=str(r.get("ts"))) for r in delivered]}


@router.get("/api/feedback")
async def api_feedback(limit: int = 50):
    rows = get_state().store.recent_memory_feedback(max(1, min(limit, 500)))
    return {"feedback": [dict(row, ts=str(row.get("ts"))) for row in rows]}


@router.post("/api/feedback")
async def api_feedback_add(req: Request):
    body = await req.json()
    request_id = str(body.get("request_id") or "").strip()[:64]
    outcome = str(body.get("outcome") or "").strip().lower()
    if not request_id or outcome not in {"helpful", "neutral", "harmful", "stale"}:
        return JSONResponse({"ok": False, "error": "invalid feedback"}, status_code=400)
    clean_chunks = _positive_ids(body.get("chunk_ids"))
    clean_facts = _positive_ids(body.get("fact_ids"))
    feedback_id = get_state().store.log_memory_feedback(
        request_id=request_id, outcome=outcome, session_id=body.get("session_id"),
        reason=redact_secrets(str(body.get("reason") or ""))[0][:500],
        details={"client": "http",
                 "chunk_ids": clean_chunks,
                 "fact_ids": clean_facts,
                 "attribution": "explicit" if (clean_chunks or clean_facts)
                                else "request-level"},
    )
    return {"ok": True, "feedback_id": feedback_id, "request_id": request_id,
            "outcome": outcome}


@router.get("/api/injections/stream")
async def api_injections_stream():
    async def gen():
        last = None
        while True:
            rows = [r for r in get_state().store.recent_injections(20) if _is_delivery_row(r)]
            if rows and rows[0].get("id") != last:
                last = rows[0].get("id")
                import json as _j
                yield {"event": "injection", "data": _j.dumps(dict(rows[0], ts=str(rows[0].get("ts"))))}
            await asyncio.sleep(2)
    return EventSourceResponse(gen())


# ================= promotions / anti-memory =================
@router.get("/api/promotions")
async def api_promotions(status: str | None = None):
    return {"promotions": get_state().store.list_promotions(status)}


@router.post("/api/promotions/{pid}")
async def api_promotion_act(pid: int, req: Request):
    body = await req.json()
    action = body.get("action")
    st = get_state()
    if action == "accept":
        # accepting writes a draft note into the chosen memory dir then re-indexes it
        from .promote_apply import accept_candidate
        accept_candidate(st.cfg, st.store, pid, body.get("project"))
    elif action == "reject":
        st.store.update_promotion(pid, "rejected")
    return {"ok": True}


@router.get("/api/anti")
async def api_anti():
    return {"anti": get_state().store.list_anti_memory()}


@router.post("/api/anti")
async def api_anti_add(req: Request):
    body = await req.json()
    get_state().store.add_anti_memory(key=body.get("key", ""), reason=body.get("reason", ""),
                                      chunk_id=body.get("chunk_id"))
    return {"ok": True}


# ================= kill switch =================
@router.get("/api/killswitch")
async def api_killswitch_get():
    return {"on": killed()}


@router.post("/api/killswitch")
async def api_killswitch_set(req: Request):
    body = await req.json()
    set_killed(bool(body.get("on")))
    return {"on": killed()}


# ================= index control =================
@router.post("/api/index")
async def api_index(req: Request):
    body = await req.json() if req.headers.get("content-type", "").startswith("application/json") else {}
    return start_index_job(full=bool(body.get("full")), promote=bool(body.get("promote")),
                           only_provider=body.get("provider"),
                           reason=str(body.get("reason") or "api"))


@router.get("/api/index/stream")
async def api_index_stream():
    async def gen():
        idx = 0
        while True:
            while idx < len(_progress):
                yield {"event": "progress", "data": _progress[idx]}
                idx += 1
            if not _index_running and idx >= len(_progress):
                yield {"event": "done", "data": "idle"}
            await asyncio.sleep(1)
    return EventSourceResponse(gen())
