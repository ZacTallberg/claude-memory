"""Incremental indexer: scan transcripts (tail by byte offset) + curated notes -> chunk ->
(optional Contextual Retrieval) -> store -> embed pending. Zero LLM required by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import time
from typing import Callable

from . import facts as facts_mod
from .chunking import chunk_text, estimate_tokens
from .config import Config
from .log import get_logger
from .memory_types import conflict_index, find_claim_conflicts
from .paths import is_excluded_project
from .providers.contextual import Contextualizer
from .providers.embeddings import EmbeddingProvider, get_embedding_provider
from .store.base import Store
from .transcript_adapters import discover_transcripts, get_adapter

log = get_logger(__name__)
Progress = Callable[[str], None] | None


@dataclass
class IndexStats:
    transcripts_scanned: int = 0
    units: int = 0
    chunks_added: int = 0
    notes: int = 0
    notes_unchanged: int = 0
    notes_pruned: int = 0
    sources_pruned: int = 0
    embedded: int = 0
    candidates_drafted: int = 0
    feed_put: int = 0
    feed_revoked: int = 0
    errors: int = 0
    skipped: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class _IndexSingleFlight:
    """One index pass per store at a time, machine-wide, whoever starts it.

    Measured 2026-09-24 on one workstation: two full passes ran at once (the warm server's and a
    detached CLI one) with Defender scanning both, and the box sat at 88% of 32 cores. The lifecycle
    hook falls back to spawning a CLI pass when the server does not answer within 2 s -- which is
    exactly when the server is already busy indexing -- so each busy moment spawned another
    indexer that made the next one busier. A second pass now returns at once instead.

    An OS byte lock on ``<db>.index.lock``: released by the OS when its holder dies, so a crashed
    or orphaned indexer can never wedge indexing. Stores without a file path are not guarded."""

    def __init__(self, store: Store):
        path = getattr(store, "path", None)
        self.path = Path(str(path) + ".index.lock") if path else None
        self._fh = None

    def __enter__(self) -> bool:
        if self.path is None:
            return True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a+b")
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            return False

    def __exit__(self, *exc) -> None:
        if self._fh is None:
            return
        try:
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            self._fh.close()
            self._fh = None


def _emit(progress: Progress, msg: str) -> None:
    log.info(msg)
    if progress:
        try:
            progress(msg)
        except Exception:
            pass


def index(cfg: Config, store: Store, *, full: bool = False, progress: Progress = None,
          only_provider: str | None = None, notes_only: bool = False) -> IndexStats:
    """``notes_only`` re-runs the curated-note phase regardless of the stat fingerprint and skips
    transcripts entirely: the way to pick up a code change in how notes are read (lifecycle,
    staleness) without re-parsing every transcript from byte zero as ``full`` does.

    Single-flight per store (_IndexSingleFlight): a pass that finds another running returns at
    once with ``skipped`` set; the running pass already covers what this one would have read."""
    with _IndexSingleFlight(store) as ok:
        if not ok:
            stats = IndexStats(skipped="another index pass holds the lock")
            _emit(progress, "index skipped: another pass is already running")
            return stats
        return _index_locked(cfg, store, full=full, progress=progress,
                             only_provider=only_provider, notes_only=notes_only)


def _index_locked(cfg: Config, store: Store, *, full: bool, progress: Progress,
                  only_provider: str | None, notes_only: bool) -> IndexStats:
    provider = get_embedding_provider(cfg)
    ctx = Contextualizer(cfg)
    stats = IndexStats()

    # --- transcripts (incremental) ---
    tfiles = [] if notes_only else discover_transcripts(cfg, only_provider=only_provider)
    _emit(progress, f"scanning {len(tfiles)} transcripts...")
    for tf in tfiles:
        try:
            src = store.get_source(str(tf.path))
            start = 0 if full else (src["bytes_indexed"] if src else 0)
            adapter = get_adapter(tf.provider)
            units, new_off = adapter.parse_new(tf.path, start, cfg)
            if full and src:
                store.delete_source(str(tf.path))
            session_id = (units[0].session_id if units
                          else (src.get("session_id") if src else None) or tf.path.stem)
            project = tf.project
            if tf.provider == "codex" and units and units[0].cwd:
                project = Path(units[0].cwd).name or "codex"
            elif src and not units:
                project = src.get("project", project)
            sid = store.upsert_source(path=str(tf.path), kind="transcript", project=project,
                                      session_id=session_id, bytes_indexed=new_off,
                                      mtime=tf.path.stat().st_mtime,
                                      meta={"encoded_dir": tf.encoded_dir, "provider": tf.provider})
            chunk_dicts = []
            for u in units:
                for piece in chunk_text(u.text):
                    blurb = None
                    if cfg.contextual.enrich_transcripts and ctx.available():
                        blurb = ctx.contextualize(u.text, piece)
                    chunk_dicts.append({
                        "ordinal": u.ordinal, "kind": u.kind, "role": u.role,
                        "session_id": u.session_id, "project": project, "cwd": u.cwd,
                        "ts": u.ts, "content": piece, "context_blurb": blurb,
                        "token_est": estimate_tokens(piece), "meta": {},
                    })
            if chunk_dicts:
                store.add_chunks(sid, chunk_dicts)
                stats.chunks_added += len(chunk_dicts)
            stats.units += len(units)
            stats.transcripts_scanned += 1
            if units:
                _emit(progress, f"  {tf.provider}:{project}/{tf.path.name}: +{len(chunk_dicts)} chunks")
        except Exception as e:
            stats.errors += 1
            log.exception("transcript index failed: %s (%s)", tf.path, e)

    # --- drop sources that are no longer in scope ---
    # Making exclude_projects self-enforcing: a directory added to that list must actually leave
    # the corpus, or the noise it was written to stop keeps winning slots forever. The trigger is
    # an explicit config list matched against a source's own directory name (deterministic, not
    # inferred), and chunks are a rebuildable index over transcripts that are left untouched on
    # disk — so this reconciles scope, it does not destroy anything the user authored.
    if only_provider is None:
        try:
            lister = getattr(store, "list_source_paths", None)
            if lister:
                dropped = 0
                for src in lister():
                    try:
                        parent = Path(src).parent.name
                    except Exception:
                        continue
                    if parent and is_excluded_project(parent, cfg):
                        store.delete_source(src)
                        dropped += 1
                if dropped:
                    stats.sources_pruned = dropped
                    _emit(progress, f"pruned {dropped} out-of-scope source(s) (excluded projects)")
        except Exception as e:
            log.exception("source scope prune failed: %s", e)

    # --- curated notes (facts) ---
    # The note phase (parse every note, cross-note conflict analysis, two list_facts() passes over
    # a multi-GB store, and a full graph rewrite) ran on EVERY live-sync pass — every 60s, almost
    # always reporting notes_unchanged=N and changing nothing. It shared the store lock and the
    # single ONNX lane with prompt recall, which is why the same query cost ~1.8s in an idle
    # process and ~5.5s inside the server, pushing 56% of prompts past the delivery deadline. A
    # stat-only fingerprint skips the whole phase when the notes provably have not changed.
    notes = []
    notes_changed = True
    fingerprint = None
    if only_provider is None:
        embedding_model_id = getattr(provider, "name", None) if provider.available() else None
        try:
            fingerprint = f"{facts_mod.notes_fingerprint(cfg)}|{embedding_model_id}"
            previous = (store.kv_get("index:notes_fingerprint") or {}).get("value")
            notes_changed = full or notes_only or previous != fingerprint
        except Exception:
            notes_changed = True  # never skip on a broken signal; fail toward doing the work
        if not notes_changed:
            stats.notes_unchanged = len((store.kv_get("index:notes_fingerprint") or {})
                                        .get("paths") or [])
            _emit(progress, "curated notes unchanged; skipping note + graph phase")

    if only_provider is None and notes_changed:
        notes = facts_mod.load_notes(cfg)
        _emit(progress, f"indexing {len(notes)} curated notes...")
        conflicts = find_claim_conflicts(notes)
        conflicts_by_note = conflict_index(conflicts)
        if conflicts:
            _emit(progress, f"  {len(conflicts)} unresolved structured-claim conflicts held from automatic recall")
        try:
            existing_facts = {f.path: f for f in store.list_facts()}
        except Exception:
            existing_facts = {}
        embedding_model = getattr(provider, "name", None) if provider.available() else None
        for nd in notes:
            try:
                existing = existing_facts.get(nd.path)
                unchanged = (not full and existing is not None and existing.mtime is not None
                             and abs(float(existing.mtime) - float(nd.mtime)) < 1e-6
                             and embedding_model
                             and existing.meta.get("embedding_model") == embedding_model
                             and existing.meta.get("lifecycle_schema") == 2
                             and existing.meta.get("conflict_ids", []) == conflicts_by_note.get(nd.path, []))
                # staleness fields (asof/verify/state_signals) ride along when a note is (re)indexed
                # and are DERIVED from text at recall when a row lacks them, which costs seconds per
                # prompt. An unchanged row without them gets just those fields: no re-embedding.
                if unchanged:
                    if existing.meta.get("staleness_schema") != 1:
                        store.update_fact_meta(existing.id, {
                            **existing.meta, "staleness_schema": 1, "asof": nd.asof,
                            "verify": nd.verify, "state_signals": nd.state_signals})
                    stats.notes_unchanged += 1
                    continue
                emb = None
                if provider.available():
                    text = " ".join([nd.name, nd.title, nd.project, " ".join(nd.tags),
                                     nd.description, nd.body])
                    try:
                        emb = provider.embed_documents([text])[0]
                    except Exception:
                        emb = None
                store.upsert_fact(path=nd.path, project=nd.project, name=nd.name, title=nd.title,
                                  description=nd.description, type=nd.type, tags=nd.tags,
                                  origin_session_id=nd.origin_session_id, body=nd.body, embedding=emb,
                                  mtime=nd.mtime, meta={"wikilinks": nd.wikilinks,
                                                       "embedding_model": embedding_model,
                                                       "lifecycle_schema": 2,
                                                       "staleness_schema": 1,
                                                       "asof": nd.asof,
                                                       "verify": nd.verify,
                                                       "state_signals": nd.state_signals,
                                                       "memory_kind": nd.memory_kind,
                                                       "importance": nd.importance,
                                                       "claims": nd.claims,
                                                       "conflict_ids": conflicts_by_note.get(nd.path, []),
                                                       **nd.lifecycle})
                stats.notes += 1
            except Exception as e:
                stats.errors += 1
                log.exception("note index failed: %s (%s)", nd.path, e)

    # --- prune facts whose note file is gone ---
    # upsert_fact never removes anything, so deleted/renamed notes lingered in the index forever
    # and kept appearing in <memory-map> and <curated-notes> (found 2026-07-29: 201 files on disk
    # vs 206 rows). Deleting purely on "absent from `notes`" would be dangerous - a config or
    # scope change shrinks that set without a single file being removed - so absence from the
    # scan is only a CANDIDATE, and the row is dropped only when the path is genuinely missing
    # from disk. Deterministic signal, not inference.
    try:
        if only_provider is None and notes:  # provider-only rebuilds never touch curated notes
            seen = {nd.path for nd in notes}
            for f in store.list_facts():
                if f.path in seen:
                    continue
                if Path(f.path).exists():
                    log.warning("fact %s is out of scan scope but still on disk; keeping", f.path)
                    continue
                store.delete_fact(f.path)
                stats.notes_pruned += 1
            if stats.notes_pruned:
                _emit(progress, f"pruned {stats.notes_pruned} facts whose note file was deleted")
    except Exception as e:
        log.exception("fact prune failed: %s", e)

    # --- graph from wikilinks ---
    # Guarded by notes_changed as well as only_provider: `notes` is empty on a skipped pass, and
    # replace_graph([], []) would erase the entire graph rather than leave it untouched.
    if only_provider is None and notes_changed:
        try:
            nodes, edges = facts_mod.build_graph(notes)
            store.replace_graph(nodes, edges)
        except Exception as e:
            log.exception("graph build failed: %s", e)

    # Record the signature only after the phase actually completed, and only if nothing errored —
    # a failed pass must be retried next cycle, never marked clean.
    if only_provider is None and notes_changed and fingerprint and not stats.errors:
        try:
            store.kv_set("index:notes_fingerprint",
                         {"value": fingerprint, "paths": [nd.path for nd in notes]})
        except Exception:
            log.exception("could not record note fingerprint; next pass will redo the note phase")

    # --- knowledge feeds (claudemem/knowledge_feed.py); before embed so new records embed now ---
    if only_provider is None and not notes_only:
        try:
            from . import knowledge_feed
            fs = knowledge_feed.sync(cfg, store)
            stats.feed_put, stats.feed_revoked = fs.put, fs.revoked
            stats.errors += fs.errors
            if fs.put or fs.revoked or fs.reset or fs.errors:
                _emit(progress, "feeds: %d put, %d unchanged, %d revoked, %d reset, %d errors"
                      % (fs.put, fs.unchanged, fs.revoked, fs.reset, fs.errors))
        except Exception as e:
            stats.errors += 1
            log.exception("knowledge feed sync failed: %s", e)

    # --- embed pending chunks ---
    stats.embedded = embed_pending(cfg, store, provider, progress=progress)

    # --- metrics snapshot ---
    try:
        cnt = store.counts()
        for m in ("sources", "chunks", "chunks_embedded", "facts"):
            store.record_metric(m, float(cnt.get(m, 0)))
    except Exception:
        pass

    # --- keep the WAL small so reads stay fast ---
    # This pass is the writer, so it is the right place to clean up after itself. Left alone the
    # WAL file grows without bound (60 MB when this was found) and every prompt-path read pays
    # for it. Only worth doing when this pass actually wrote something.
    if stats.chunks_added or stats.notes or stats.embedded or stats.notes_pruned:
        checkpoint = getattr(store, "checkpoint_wal", None)
        if checkpoint:
            result = checkpoint()
            if result and result[0]:  # busy: readers held it open, next pass retries
                log.debug("wal checkpoint busy: %s", result)

    # Review-first consolidation is deliberately off the prompt path. It may draft typed
    # semantic/episodic/procedural candidates after an index pass, but it never writes or activates
    # a curated note. A durable KV timestamp bounds work across the frequent live-sync passes.
    if (only_provider is None and cfg.consolidation.enabled
            and cfg.consolidation.auto_after_index
            and (stats.units or stats.notes or stats.chunks_added)):
        try:
            state = store.kv_get("consolidation:last_run") or {}
            last = float(state.get("epoch") or 0.0)
            due_s = cfg.consolidation.min_interval_hours * 3600.0
            if time.time() - last >= due_s:
                from .promote import mine_candidates
                stats.candidates_drafted = mine_candidates(
                    cfg, store, cap=cfg.consolidation.candidate_cap)
                store.kv_set("consolidation:last_run", {
                    "epoch": time.time(), "drafted": stats.candidates_drafted,
                    "mode": "review-first", "memory_schema": 2,
                })
                _emit(progress, f"drafted {stats.candidates_drafted} typed memory candidates for review")
        except Exception as e:
            # Consolidation is nonessential background work; indexing remains successful.
            log.exception("background consolidation failed: %s", e)

    _emit(progress, f"done: {stats.as_dict()}")
    return stats


def embed_pending(cfg: Config, store: Store, provider: EmbeddingProvider | None = None,
                  *, progress: Progress = None) -> int:
    provider = provider or get_embedding_provider(cfg)
    if not provider.available():
        _emit(progress, "embeddings unavailable; keyword-only index")
        return 0
    total = 0
    while True:
        batch = store.chunks_missing_embeddings(cfg.index.batch_size)
        if not batch:
            break
        texts = [((c.context_blurb + " ") if c.context_blurb else "") + c.content for c in batch]
        try:
            vecs = provider.embed_documents(texts)
        except Exception as e:
            log.exception("embedding batch failed: %s", e)
            break
        store.set_embeddings(list(zip([c.id for c in batch], vecs)))
        total += len(batch)
        _emit(progress, f"  embedded {total} chunks")
    return total
