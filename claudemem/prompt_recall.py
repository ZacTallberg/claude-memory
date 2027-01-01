"""What one prompt is given: notes that fit the work in hand, and past answers that fit the prompt.

The warm server, the hook's keyword fallback and the MCP tool all build their answer here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config
from .lifecycle import fact_is_active, fact_is_recallable
from .note_ranker import NoteRanker, Ranked
from .paths import project_from_cwd, project_identity
from .receipts import chunk_key, fact_key, feed_key  # noqa: F401  (feed_key: same receipt family)
from .text import authored_prompt, collapse_ws, meaningful_term_count, snippet


@dataclass
class PromptRecall:
    notes: list[Ranked] = field(default_factory=list)
    held: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    feeds: list = field(default_factory=list)
    feed_owner: str = ""
    withheld: int = 0
    vector_used: bool = False


def worth_asking(prompt: str, context: dict | None, min_terms: int) -> bool:
    """A prompt with words of its own, or a short one whose conversation says what it is about."""
    from .text import should_recall
    if not authored_prompt(prompt):
        return False
    if should_recall(prompt, min_terms):
        return True
    return any(meaningful_term_count(t) >= min_terms
               for side in ("user", "assistant")
               for t in (context or {}).get(side, []))


def _past_answers(retriever, prompt: str, session_id, held_keys: set, qvec, cfg: Config) -> list:
    """Earlier replies that answer this prompt. Echoes of the prompt itself are most of what a
    transcript search finds, so only replies count, and only those the cross-encoder agrees with."""
    k = cfg.recall.answers_k
    if k <= 0 or not retriever.reranker.available() or meaningful_term_count(prompt) < 3:
        return []
    found = retriever.search(prompt, tier="hot", exclude_session=session_id, k=30, qvec=qvec,
                             do_rerank=False)
    echo = collapse_ws(prompt).casefold()[:60]
    pool = [r for r in found
            if r.chunk.role == "assistant" and chunk_key(r.chunk) not in held_keys
            and echo not in collapse_ws(r.chunk.content).casefold()][:5]
    if not pool:
        return []
    scored = retriever.reranker.rerank(
        prompt[:400], [(i, snippet(r.chunk.content, 360)) for i, r in enumerate(pool)], len(pool))
    out = []
    for i, score in scored:
        if score >= cfg.recall.answer_floor:
            pool[i].score, pool[i].reranked = float(score), True
            out.append(pool[i])
    return out[:k]


def recall_for_prompt(cfg: Config, retriever, ranker: NoteRanker, prompt: str, *,
                      context: dict | None = None, cwd: str | None = None,
                      session_id: str | None = None, held_keys: set | None = None,
                      mark=lambda _name: None) -> PromptRecall:
    out = PromptRecall()
    held_keys = held_keys or set()
    prompt = authored_prompt(prompt)
    project, labels = project_from_cwd(cwd), project_identity(cwd)
    if cfg.recall.include_facts:
        ranked = ranker.rank(prompt, context, project=project, project_labels=labels)
        chosen = ranker.choose(ranked, cfg.recall.facts_k)
        out.notes = [r for r in chosen if fact_key(r.fact) not in held_keys]
        out.held = [r.fact for r in chosen if fact_key(r.fact) in held_keys]
        out.withheld = ranker.count(lambda f: fact_is_active(f)
                                    and str((f.meta or {}).get("visibility")) == "project"
                                    and not fact_is_recallable(f, project=project,
                                                               project_labels=labels))
    mark("notes_ms")
    qvec = retriever.embed_query(prompt[:600]) if prompt else None
    out.vector_used = bool(qvec)
    mark("embed_ms")
    out.answers = _past_answers(retriever, prompt, session_id, held_keys, qvec, cfg)
    mark("chunks_ms")
    from .knowledge_feed import owned_feed_records
    out.feeds, out.feed_owner = owned_feed_records(retriever, prompt, qvec, held_keys, cfg)
    mark("feeds_ms")
    return out
