"""UserPromptSubmit hook — RECALL. Injects relevant past snippets as untrusted reference
data. Prefers the warm dashboard server (hybrid + warm models); falls back to a fast local
keyword-only search. Fully fail-safe: any problem -> inject nothing, exit 0.
"""
from __future__ import annotations

import time
import uuid

from _common import call_server, emit_context, read_event, run_failsafe, write_health

EVENT = "UserPromptSubmit"


def main() -> None:
    ev = read_event()
    prompt = ev.get("prompt") or ""
    cwd = ev.get("cwd")
    session_id = ev.get("session_id")

    from claudemem.config import load_config
    from claudemem.paths import killed, in_scope
    from claudemem.text import should_recall

    cfg = load_config()
    if killed():
        return
    if not in_scope(cwd, cfg):
        return
    if not should_recall(prompt, cfg.recall.min_terms):
        return

    request_id = uuid.uuid4().hex

    # 1) Warm server path (full hybrid; this client records the delivery receipt).
    res = call_server("/api/recall", {"prompt": prompt, "cwd": cwd, "session_id": session_id,
                                      "request_id": request_id},
                      timeout=cfg.delivery.client_timeout_seconds)
    if res is not None:
        degraded = any(res.get(key) for key in ("timeout", "shed", "error"))
        if degraded:
            reason = next((key for key in ("timeout", "shed", "error") if res.get(key)),
                          "degraded")
            _local_keyword(cfg, prompt, session_id, cwd=cwd,
                           request_id=request_id, reason=reason)
            return
        # The server answered — memory is healthy and delivering. Refresh the beacon EVERY prompt so a
        # long-lived session never shows a false "mem stale" (the beacon used to age only from SessionStart).
        mode = res.get("retrieval_mode") or "unknown"
        write_health(source=("server" if mode == "hybrid" else "server-keyword-only"),
                     retrieval_mode=mode, vector_used=bool(res.get("vector_used")),
                     chars=len(res.get("additionalContext") or ""))
        text = res.get("additionalContext") or ""
        blocks = dict(res.get("receipt_blocks") or {})
        # A healthy engine can still be answering over a subject it could not resolve. Say so on
        # this path too, or the honest notice would only ever appear when something else broke --
        # once per session per distinct notice (receipts.partial_key), not on every prompt.
        notice = _partiality(cwd, None)
        if notice:
            from claudemem.receipts import load as load_receipt, partial_key
            from claudemem.recall_format import format_partiality
            block = format_partiality(notice)
            if partial_key(block) not in load_receipt(session_id):
                text = f"{block}\n\n{text}" if text else block
                blocks[partial_key(block)] = block
        if text:
            emitted = emit_context(text, EVENT)
            _remember(session_id, emitted, blocks)
        _receipt(cfg, request_id=request_id, session_id=session_id, prompt=prompt,
                 status=("delivered" if text else "miss"), res=res)
        # A healthy hybrid miss is complete. Do not repeat it with BM25 or mislabel it fallback.
        return

    # 2) Fallback: local keyword-only (no embedding model load).
    _local_keyword(cfg, prompt, session_id, cwd=cwd, request_id=request_id,
                   reason="server-unavailable")


def _remember(session_id: str | None, emitted: str, blocks) -> None:
    """Record what reached the model: only records whose block is inside the emitted text."""
    try:
        from claudemem.receipts import add, landed
        add(session_id, landed(emitted, blocks if isinstance(blocks, dict) else {}))
    except Exception:
        pass


def _partiality(cwd: str | None, reason: str | None) -> list[str]:
    """What this particular answer could not see. Empty when the answer is whole.

    Built from facts we already hold rather than guessed: which retrieval engine actually ran, and
    whether this working directory has a subject at all. Saying "keyword-only" out loud matters
    because a semantic miss and a lexical miss look identical from the outside.
    """
    out: list[str] = []
    if reason:
        engine = {"server-unavailable": "the warm retrieval server was not reachable",
                  "timeout": "the retrieval server exceeded its deadline",
                  "shed": "the retrieval server was saturated and shed this request",
                  "error": "the retrieval server returned an error"}.get(reason, str(reason))
        out.append(f"{engine} — this answer is KEYWORD-ONLY, so a note that matches by meaning "
                   "rather than by wording was not found")
    try:
        from claudemem.subject import resolve_subject
        subject = resolve_subject(cwd)
        if not subject.resolved:
            out.append(f"this directory has no canonical project subject ({subject.reason}), "
                       "so notes scoped to a specific project were withheld")
    except Exception:
        out.append("the project subject could not be resolved, so project-scoped notes "
                   "were withheld")
    return out


def _local_keyword(cfg, prompt: str, session_id: str | None, *, cwd: str | None,
                   request_id: str, reason: str) -> None:
    from claudemem.providers.embeddings import NullEmbeddingProvider
    from claudemem.providers.reranker import NoopReranker
    from claudemem.recall_format import format_recall
    from claudemem.retriever import Retriever
    from claudemem.store.factory import get_store
    from claudemem.text import recall_query

    t0 = time.time()
    store = get_store(cfg)
    r = Retriever(cfg, store,
                  embedder=NullEmbeddingProvider(cfg.embeddings.dim),
                  reranker=NoopReranker())
    from claudemem.receipts import chunk_key, fact_key, load as load_receipt
    held_keys = load_receipt(session_id)
    query = recall_query(prompt, cwd)
    results = r.search(query, tier="hot", exclude_session=session_id,
                       k=cfg.recall.top_k * 2, do_rerank=False)
    results = [x for x in results if chunk_key(x.chunk) not in held_keys][:cfg.recall.top_k]
    from claudemem.paths import project_from_cwd, project_identity
    ranked = (r.search_facts(query, cfg.recall.facts_k * 2, automatic=True,
                             project=project_from_cwd(cwd),
                             project_labels=project_identity(cwd))
              if cfg.recall.include_facts else [])
    facts = [f for f in ranked if fact_key(f) not in held_keys][:cfg.recall.facts_k]
    held = [f for f in ranked if fact_key(f) in held_keys][:cfg.recall.facts_k]
    # Log even a zero-result miss — recall hit-rate is unmeasurable otherwise.
    # The partiality notice is emitted even on a zero-result miss: "I could not look properly" is
    # precisely the case an empty injection would otherwise hide.
    partiality = _partiality(cwd, reason)
    blocks: dict = {}
    if partiality:
        # Said once per session per distinct notice (receipts.partial_key).
        from claudemem.receipts import partial_key
        from claudemem.recall_format import format_partiality
        pblock = format_partiality(partiality)
        if partial_key(pblock) in held_keys:
            partiality = None
        else:
            blocks[partial_key(pblock)] = pblock
    # The fallback serves owned fleet knowledge too (keyword-only): the publisher's gate may have
    # withheld its own block on the strength of the previous prompt's health, and a dead server
    # must cost ranking quality here, never the knowledge itself.
    from claudemem.knowledge_feed import owned_feed_records
    feeds, _owner = owned_feed_records(r, query, None, held_keys, cfg)
    text = (format_recall(results, facts, cfg, request_id=request_id, partiality=partiality,
                          blocks=blocks, held=held, feeds=feeds)
            if (results or facts or partiality or feeds) else "")
    try:
        store.log_injection(hook="recall-fallback", session_id=session_id,
                            prompt_excerpt=prompt[:200], n_recalled=len(results),
                            n_facts=len(facts), chars=len(text),
                            latency_ms=int((time.time() - t0) * 1000),
                            details={"request_id": request_id, "delivery_status": "fallback",
                                     "failure_reason": reason, "retrieval_mode": "keyword-only",
                                     "vector_used": False,
                                     "chunk_ids": [result.chunk.id for result in results],
                                     "fact_ids": [fact.id for fact in facts]})
    except Exception:
        pass
    # Fell back to the local engine — still a healthy delivery; refresh the beacon (yellow "mem sq" state).
    write_health(source="local-fallback", backend=type(store).__name__)
    if not text:
        return
    _remember(session_id, emit_context(text, EVENT), blocks)


def _receipt(cfg, *, request_id: str, session_id: str | None, prompt: str,
             status: str, res: dict) -> None:
    """Confirm what the hook accepted, instead of what the server merely computed."""
    call_server("/api/delivery", {
        "request_id": request_id,
        "client": "hook",
        "status": status,
        "session_id": session_id,
        "prompt_excerpt": prompt[:200],
        "n_recalled": int(res.get("n_recalled") or 0),
        "n_facts": int(res.get("n_facts") or 0),
        "chars": len(res.get("additionalContext") or ""),
        "latency_ms": int(res.get("latency_ms") or 0),
        "retrieval_mode": res.get("retrieval_mode") or "unknown",
        "vector_used": bool(res.get("vector_used")),
        "chunk_ids": list(res.get("chunk_ids") or []),
        "fact_ids": list(res.get("fact_ids") or []),
        "phases": res.get("phases") or {},
    }, timeout=cfg.delivery.receipt_timeout_seconds)


if __name__ == "__main__":
    run_failsafe(main)
