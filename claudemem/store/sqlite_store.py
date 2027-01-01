"""SQLite + FTS5 + sqlite-vec fallback store (graceful degradation when Postgres is down).

If sqlite-vec can't load, vector search returns [] and the retriever runs keyword-only.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from ..config import Config
from ..log import get_logger
from ..ranking import reciprocal_rank_order
from ..text import extract_terms
from .base import Candidate, Chunk, Fact, Store

log = get_logger(__name__)

# Every store op serializes on one lock over one connection. An operation that hangs while
# holding it used to block every other caller forever: the server stayed listening, answered
# nothing, and accumulated 73 threads over 7 days while the port-only health check reported
# healthy. A bounded wait turns that permanent deadlock into a fast, visible error that the
# health probe can see and the supervisor can act on.
LOCK_TIMEOUT_S = float(os.environ.get("CLAUDEMEM_LOCK_TIMEOUT_S", "20"))


class StoreBusy(RuntimeError):
    """The store lock was not acquired within LOCK_TIMEOUT_S."""


def _iso(ts: datetime | None) -> str | None:
    return ts.isoformat() if ts else None


def _parse_ts(s) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _fts_query(text: str) -> str:
    """Build a safe FTS5 MATCH expr from arbitrary text: quoted terms OR'd together."""
    terms = extract_terms(text)[:24]
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


# The change log keeps this many recent chunk-vector writes. A snapshot older than that (a
# process asleep across a full reindex) reloads fully, which is correct, just slower.
_VECTOR_LOG_KEEP = 400_000
# Above this many logged writes since the snapshot, one full read is cheaper than row lookups
# (vec0 rowid lookups measured ~0.4 ms each against a 2.5 s full read of 110k rows).
_VECTOR_DELTA_MAX = 3000


class _VectorSnapshot:
    """An immutable published view: sorted ids, their vectors, squared norms, each row's chunk
    kind as a small integer code (``vocab`` maps kind -> code), and the DB state (revision, log
    head, row count) it is exact for."""
    __slots__ = ("ids", "matrix", "norms", "kinds", "vocab", "state")

    def __init__(self, ids, matrix, norms, kinds, vocab, state):
        self.ids, self.matrix, self.norms = ids, matrix, norms
        self.kinds, self.vocab, self.state = kinds, vocab, state

    def kind_mask(self, kinds, exclude_kinds):
        """Rows eligible under kinds/exclude_kinds, or None when every row is."""
        import numpy as np
        mask = None
        if kinds:
            codes = [self.vocab[k] for k in kinds if k in self.vocab]
            mask = np.isin(self.kinds, np.asarray(codes, dtype=np.int16))
        if exclude_kinds:
            codes = [self.vocab[k] for k in exclude_kinds if k in self.vocab]
            if codes:
                drop = np.isin(self.kinds, np.asarray(codes, dtype=np.int16))
                mask = ~drop if mask is None else (mask & ~drop)
        return mask


class SqliteStore(Store):
    name = "sqlite"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dim = cfg.embeddings.dim
        p = Path(cfg.store.sqlite.path)
        self.path = p if p.is_absolute() else (cfg.root / p)
        self._conn: sqlite3.Connection | None = None
        self._vec = False
        self._lock = threading.RLock()
        self._read_local = threading.local()
        # sqlite-vec performs an exact flat scan. Four prompt workers issuing four independent SQL
        # scans over ~50k x 384 vectors saturates the CPU/memory bus. Keep one warm immutable NumPy
        # snapshot for chunk search; writes update it incrementally and a DB revision detects writes
        # made by another process. Facts remain tiny and use sqlite-vec directly.
        self._vector_cache_lock = threading.RLock()
        # The published snapshot: an immutable _VectorSnapshot, replaced whole (never mutated), so
        # a reader holding the old one is never torn. One thread at a time rebuilds it.
        self._vector_snapshot: _VectorSnapshot | None = None
        self._vector_sync_lock = threading.Lock()

    @contextmanager
    def _locked(self):
        if not self._lock.acquire(timeout=LOCK_TIMEOUT_S):
            raise StoreBusy(f"store lock not acquired within {LOCK_TIMEOUT_S}s")
        try:
            yield
        finally:
            self._lock.release()

    def connect(self) -> None:
        if self._conn is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            import sqlite_vec
            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            self._vec = True
        except Exception as e:
            log.warning("sqlite-vec unavailable (keyword-only): %s", e)
            self._vec = False

    def _read_conn(self) -> sqlite3.Connection:
        """Return one query-only connection per worker thread.

        SQLite WAL supports concurrent readers, but the original store put every read behind
        the writer connection's global Python lock. Four otherwise independent hybrid recalls
        therefore serialized, and one slow caller parked the entire fleet. Thread-local reader
        connections let BM25/vector retrieval proceed concurrently while all mutations remain
        serialized on the original connection.
        """
        conn = getattr(self._read_local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(str(self.path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA query_only=ON;")
        if self._vec:
            import sqlite_vec
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        self._read_local.conn = conn
        return conn

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def checkpoint_wal(self) -> tuple[int, int, int] | None:
        """Fold the WAL back into the database and truncate the file.

        Nothing here ever did this. Auto-checkpointing folds PAGES back (log_pages reached 0) but
        never shrinks the FILE, and continuous readers keep it mapped: the WAL was found at 60 MB
        on 2026-08-13, and every recall paid to consult that index. Truncating it took 0.02s and
        the end-to-end hook went from an erratic 3-10s to a steady ~2.5s. Cheap, safe (a
        checkpoint moves committed data, it never discards any), and skipped while busy.
        """
        try:
            with self._locked():
                row = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            return tuple(row) if row else None
        except Exception:
            return None  # a busy checkpoint is normal; the next pass retries

    def migrate(self) -> None:
        with self._locked():
            c = self._conn
            c.executescript("""
                CREATE TABLE IF NOT EXISTS sources(id INTEGER PRIMARY KEY, path TEXT UNIQUE, kind TEXT,
                    project TEXT, session_id TEXT, bytes_indexed INTEGER DEFAULT 0, mtime REAL,
                    last_indexed TEXT, meta TEXT DEFAULT '{}');
                CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, source_id INTEGER, ordinal INTEGER,
                    kind TEXT, role TEXT, session_id TEXT, project TEXT, cwd TEXT, ts TEXT, content TEXT,
                    context_blurb TEXT, search_text TEXT, token_est INTEGER, meta TEXT DEFAULT '{}');
                CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, path TEXT UNIQUE, project TEXT,
                    name TEXT, title TEXT, description TEXT, type TEXT, tags TEXT, origin_session_id TEXT,
                    body TEXT, search_text TEXT, mtime REAL, meta TEXT DEFAULT '{}');
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(search_text, tokenize='porter');
                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(search_text, tokenize='porter');
                CREATE TABLE IF NOT EXISTS graph_nodes(id TEXT PRIMARY KEY, label TEXT, type TEXT,
                    grp TEXT, meta TEXT DEFAULT '{}');
                CREATE TABLE IF NOT EXISTS graph_edges(id INTEGER PRIMARY KEY, source TEXT, target TEXT,
                    kind TEXT, meta TEXT DEFAULT '{}');
                CREATE TABLE IF NOT EXISTS injections(id INTEGER PRIMARY KEY, ts TEXT DEFAULT (datetime('now')),
                    hook TEXT, session_id TEXT, prompt_excerpt TEXT, n_recalled INTEGER, n_facts INTEGER,
                    chars INTEGER, latency_ms INTEGER, details TEXT);
                CREATE TABLE IF NOT EXISTS metrics(id INTEGER PRIMARY KEY, ts TEXT DEFAULT (datetime('now')),
                    metric TEXT, value REAL, run_id TEXT, details TEXT);
                CREATE TABLE IF NOT EXISTS memory_feedback(id INTEGER PRIMARY KEY,
                    ts TEXT DEFAULT (datetime('now')), request_id TEXT NOT NULL, session_id TEXT,
                    outcome TEXT NOT NULL CHECK(outcome IN ('helpful','neutral','harmful','stale')),
                    reason TEXT, details TEXT DEFAULT '{}');
                CREATE TABLE IF NOT EXISTS promotion_candidates(id INTEGER PRIMARY KEY,
                    ts TEXT DEFAULT (datetime('now')), title TEXT, body TEXT, type TEXT, support TEXT,
                    score REAL, status TEXT DEFAULT 'pending');
                CREATE TABLE IF NOT EXISTS anti_memory(id INTEGER PRIMARY KEY, ts TEXT DEFAULT (datetime('now')),
                    key TEXT, reason TEXT, chunk_id INTEGER);
                CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
                -- Distilled observations: one row per durable thing a finished session taught,
                -- written once by the observer. This is the layer recall should prefer -- raw
                -- chunks are the conversation, these are its conclusions.
                CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY,
                    ts TEXT DEFAULT (datetime('now')), session_id TEXT, project TEXT,
                    occurred_on TEXT, text TEXT, kind TEXT, importance INTEGER DEFAULT 1,
                    source_chunk_ids TEXT DEFAULT '[]', model TEXT, meta TEXT DEFAULT '{}',
                    superseded_by INTEGER);
                CREATE VIRTUAL TABLE IF NOT EXISTS observations_fts USING fts5(text, tokenize='porter');
                CREATE INDEX IF NOT EXISTS chunks_session ON chunks(session_id);
                CREATE INDEX IF NOT EXISTS observations_session ON observations(session_id);
                CREATE INDEX IF NOT EXISTS memory_feedback_request ON memory_feedback(request_id);
            """)
            # Additive migrations for databases created before typed temporal graph metadata.
            for table in ("graph_nodes", "graph_edges"):
                columns = {row[1] for row in c.execute(f"PRAGMA table_info({table})")}
                if "meta" not in columns:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN meta TEXT DEFAULT '{{}}'")
            if self._vec:
                c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(embedding float[{self.dim}]);")
                c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(embedding float[{self.dim}]);")
                c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS observations_vec USING vec0(embedding float[{self.dim}]);")
                # Append-only record of every chunk-vector write, so a process holding a warm
                # snapshot can apply exactly what changed instead of re-reading every vector.
                c.execute("""CREATE TABLE IF NOT EXISTS chunks_vec_log(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id INTEGER NOT NULL,
                    op TEXT NOT NULL CHECK(op IN ('put','del')))""")
            c.commit()

    def health(self) -> dict:
        try:
            return {"backend": self.name, "ok": True, "vector": self._vec, "bm25": True,
                    "dim": self.dim, **self.counts()}
        except Exception as e:
            return {"backend": self.name, "ok": False, "error": str(e)}

    # ---- sources & indexing ----
    def get_source(self, path: str) -> dict | None:
        with self._locked():
            r = self._conn.execute("SELECT id,bytes_indexed,mtime,session_id,project FROM sources WHERE path=?",
                                   (path,)).fetchone()
            return dict(r) if r else None

    def get_source_meta(self, path: str) -> dict | None:
        with self._locked():
            r = self._conn.execute("SELECT meta FROM sources WHERE path=?", (path,)).fetchone()
        if not r:
            return None
        try:
            return json.loads(r[0] or "{}")
        except (TypeError, ValueError):
            return {}

    def upsert_source(self, *, path, kind, project, session_id, bytes_indexed, mtime, meta=None) -> int:
        with self._locked():
            cur = self._conn.execute("""INSERT INTO sources(path,kind,project,session_id,bytes_indexed,
                    mtime,last_indexed,meta) VALUES (?,?,?,?,?,?,datetime('now'),?)
                    ON CONFLICT(path) DO UPDATE SET kind=excluded.kind, project=excluded.project,
                    session_id=excluded.session_id, bytes_indexed=excluded.bytes_indexed,
                    mtime=excluded.mtime, last_indexed=datetime('now'), meta=excluded.meta""",
                    (path, kind, project, session_id, bytes_indexed, mtime, json.dumps(meta or {})))
            self._conn.commit()
            r = self._conn.execute("SELECT id FROM sources WHERE path=?", (path,)).fetchone()
            return r["id"]

    def set_bytes_indexed(self, source_id: int, n: int) -> None:
        with self._locked():
            self._conn.execute("UPDATE sources SET bytes_indexed=?, last_indexed=datetime('now') WHERE id=?",
                               (n, source_id))
            self._conn.commit()

    def add_chunks(self, source_id: int, chunks: list[dict]) -> list[int]:
        ids: list[int] = []
        with self._locked():
            for ch in chunks:
                blurb = ch.get("context_blurb")
                search_text = ((blurb + " ") if blurb else "") + ch["content"]
                cur = self._conn.execute("""INSERT INTO chunks(source_id,ordinal,kind,role,session_id,
                        project,cwd,ts,content,context_blurb,search_text,token_est,meta)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (source_id, ch.get("ordinal", 0), ch.get("kind"), ch.get("role"),
                         ch.get("session_id"), ch.get("project"), ch.get("cwd"), _iso(ch.get("ts")),
                         ch["content"], blurb, search_text, ch.get("token_est"),
                         json.dumps(ch.get("meta") or {})))
                cid = cur.lastrowid
                self._conn.execute("INSERT INTO chunks_fts(rowid,search_text) VALUES (?,?)", (cid, search_text))
                ids.append(cid)
            self._conn.commit()
        return ids

    def set_embeddings(self, rows: list[tuple[int, list[float]]]) -> None:
        if not rows or not self._vec:
            return
        import sqlite_vec
        revision = f"{time.time_ns()}-{os.getpid()}-{threading.get_ident()}"
        with self._locked():
            for cid, vec in rows:
                self._conn.execute("DELETE FROM chunks_vec WHERE rowid=?", (cid,))
                self._conn.execute("INSERT INTO chunks_vec(rowid,embedding) VALUES (?,?)",
                                   (cid, sqlite_vec.serialize_float32(vec)))
            self._log_vector_changes(self._conn, [cid for cid, _vec in rows], "put", revision)
            self._conn.commit()

    def chunks_missing_embeddings(self, limit: int) -> list[Chunk]:
        if not self._vec:
            return []
        with self._locked():
            rows = self._conn.execute("""SELECT * FROM chunks WHERE id NOT IN
                    (SELECT rowid FROM chunks_vec) ORDER BY id LIMIT ?""", (limit,)).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    # ---- distilled observations ----
    def add_observation(self, *, session_id: str, project: str, occurred_on: str, text: str,
                        kind: str, importance: int, source_chunk_ids: list[int],
                        model: str, embedding: list[float] | None = None) -> int:
        with self._locked():
            cur = self._conn.execute(
                """INSERT INTO observations(session_id, project, occurred_on, text, kind,
                       importance, source_chunk_ids, model)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (session_id, project, occurred_on, text, kind, int(importance),
                 json.dumps(list(source_chunk_ids or [])), model))
            oid = int(cur.lastrowid)
            self._conn.execute("INSERT INTO observations_fts(rowid, text) VALUES (?,?)", (oid, text))
            if embedding is not None and self._vec:
                import sqlite_vec
                self._conn.execute("INSERT INTO observations_vec(rowid, embedding) VALUES (?,?)",
                                   (oid, sqlite_vec.serialize_float32(embedding)))
            self._conn.commit()
            return oid

    def recent_sessions(self, *, limit: int = 50, min_chunks: int = 4) -> list[str]:
        """Session ids newest-first, skipping ones too thin to have taught anything."""
        try:
            with self._locked():
                rows = self._conn.execute(
                    """SELECT session_id, COUNT(*) n, MAX(ts) last_ts FROM chunks
                       WHERE session_id IS NOT NULL AND session_id <> ''
                       GROUP BY session_id HAVING n >= ?
                       ORDER BY last_ts DESC LIMIT ?""", (int(min_chunks), int(limit))).fetchall()
            return [r[0] for r in rows]
        except Exception:
            return []

    def observed_session_ids(self) -> set[str]:
        """Sessions already distilled — the observer must never pay to redo one."""
        try:
            with self._locked():
                return {r[0] for r in self._conn.execute(
                    "SELECT DISTINCT session_id FROM observations WHERE session_id IS NOT NULL")}
        except Exception:
            return set()

    def search_observations(self, query: str, k: int, *,
                            qvec: list[float] | None = None) -> list[dict]:
        """Keyword + vector over observations, fused by reciprocal rank."""
        scores: dict[int, float] = {}
        try:
            with self._locked():
                expr = _fts_query(query)
                if expr:
                    rows = self._conn.execute(
                        "SELECT rowid FROM observations_fts WHERE observations_fts MATCH ? "
                        "ORDER BY bm25(observations_fts) LIMIT ?", (expr, k * 4)).fetchall()
                    for rank, (rid,) in enumerate(rows):
                        scores[rid] = scores.get(rid, 0.0) + 1.0 / (60 + rank + 1)
                if qvec is not None and self._vec:
                    import sqlite_vec
                    rows = self._conn.execute(
                        "SELECT rowid FROM observations_vec WHERE embedding MATCH ? "
                        "ORDER BY distance LIMIT ?",
                        (sqlite_vec.serialize_float32(qvec), k * 4)).fetchall()
                    for rank, (rid,) in enumerate(rows):
                        scores[rid] = scores.get(rid, 0.0) + 1.0 / (60 + rank + 1)
                if not scores:
                    return []
                ranked = sorted(scores, key=lambda r: -scores[r])[:k]
                placeholders = ",".join("?" * len(ranked))
                rows = self._conn.execute(
                    f"""SELECT id, session_id, project, occurred_on, text, kind, importance
                        FROM observations WHERE id IN ({placeholders}) AND superseded_by IS NULL""",
                    ranked).fetchall()
        except Exception:
            return []
        by_id = {r[0]: r for r in rows}
        out = []
        for rid in ranked:
            r = by_id.get(rid)
            if not r:
                continue
            out.append({"id": r[0], "session_id": r[1], "project": r[2], "occurred_on": r[3],
                        "text": r[4], "kind": r[5], "importance": r[6],
                        "score": round(scores[rid], 6)})
        return out

    def count_observations(self) -> int:
        try:
            with self._locked():
                return int(self._conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
        except Exception:
            return 0

    def list_source_paths(self) -> list[str]:
        """Every indexed source path, so callers can reconcile the index against current scope."""
        try:
            with self._locked():
                return [r[0] for r in self._conn.execute("SELECT path FROM sources").fetchall()]
        except Exception:
            return []

    def delete_source(self, path: str) -> None:
        removed: list[int] = []
        with self._locked():
            r = self._conn.execute("SELECT id FROM sources WHERE path=?", (path,)).fetchone()
            if r:
                sid = r["id"]
                cids = [x["id"] for x in self._conn.execute("SELECT id FROM chunks WHERE source_id=?", (sid,))]
                removed = cids
                for cid in cids:
                    self._conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
                    if self._vec:
                        self._conn.execute("DELETE FROM chunks_vec WHERE rowid=?", (cid,))
                self._conn.execute("DELETE FROM chunks WHERE source_id=?", (sid,))
                self._conn.execute("DELETE FROM sources WHERE id=?", (sid,))
                revision = f"{time.time_ns()}-{os.getpid()}-{threading.get_ident()}"
                if self._vec and removed:
                    self._log_vector_changes(self._conn, removed, "del", revision)
                else:
                    self._conn.execute("""INSERT INTO kv(key,value) VALUES ('chunks_vec:revision',?)
                                          ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                                       (json.dumps({"revision": revision}),))
                self._conn.commit()

    # ---- retrieval ----
    def _filter_ids(self, conn: sqlite3.Connection, ids: list[int], exclude_session, kinds,
                    exclude_kinds=None) -> set[int]:
        if not ids:
            return set()
        ph = ",".join("?" * len(ids))
        q = f"SELECT id FROM chunks WHERE id IN ({ph})"
        params: list = list(ids)
        if exclude_session:
            q += " AND (session_id IS NULL OR session_id<>?)"
            params.append(exclude_session)
        if kinds:
            q += f" AND kind IN ({','.join('?' * len(kinds))})"
            params.extend(kinds)
        if exclude_kinds:
            q += f" AND kind NOT IN ({','.join('?' * len(exclude_kinds))})"
            params.extend(exclude_kinds)
        return {r["id"] for r in conn.execute(q, params)}

    def search_bm25(self, query, k, *, exclude_session=None, kinds=None, exclude_kinds=None) -> list[Candidate]:
        expr = _fts_query(query)
        if not expr:
            return []
        conn = self._read_conn()
        # Widen the window until k ELIGIBLE rows are found or the matches run out. Filtering one
        # fixed top-k*4 starved any minority kind: feed records are ~2.6% of the corpus and a
        # kinds=("feed",) search came back with 1 of 8 requested (measured 2026-09-23). Putting
        # the filter in the SQL (a JOIN on chunks) was correct but cost FTS5 its ordered-limit
        # path: 924 ms median vs 103 ms on the live store. The common recall shape (exclude the
        # 2.6%) finishes in the first window, so the prompt path keeps the fast query.
        filtered = bool(exclude_session or kinds or exclude_kinds)
        limit = k * 4
        while True:
            rows = conn.execute(
                "SELECT rowid, bm25(chunks_fts) AS r FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY r LIMIT ?", (expr, limit)).fetchall()
            ok = (self._filter_ids(conn, [r["rowid"] for r in rows], exclude_session, kinds,
                                   exclude_kinds) if filtered else {r["rowid"] for r in rows})
            out, rank = [], 0
            for r in rows:
                if r["rowid"] in ok:
                    rank += 1
                    out.append(Candidate(chunk_id=r["rowid"], rank=rank, score=-float(r["r"])))
                    if rank >= k:
                        break
            if len(out) >= k or len(rows) < limit:
                return out
            limit *= 4

    def search_vector(self, qvec, k, *, exclude_session=None, kinds=None, exclude_kinds=None) -> list[Candidate]:
        if not qvec or not self._vec:
            return []
        conn = self._read_conn()
        try:
            import numpy as np
            snap = self._chunk_vector_snapshot(conn)
            ids, matrix, norms = snap.ids, snap.matrix, snap.norms
            if not len(ids):
                return []
            query = np.asarray(qvec, dtype=np.float32)
            distance_sq = np.maximum(0.0, norms + float(query @ query) - 2.0 * (matrix @ query))
            # Kind filtering happens BEFORE the top-k. Taking the global top k*4 and filtering
            # after returned 0 of 8 for a feed-only search on real prompts (feed = 2.3% of the
            # rows, 2026-09-23): the eligible rows were simply never in the global top-32.
            mask = snap.kind_mask(kinds, exclude_kinds)
            eligible = len(ids)
            if mask is not None:
                eligible = int(mask.sum())
                if not eligible:
                    return []
                distance_sq = np.where(mask, distance_sq, np.inf)
            candidate_k = min(eligible, max(k * 4, k))
            if candidate_k < len(ids):
                selected = np.argpartition(distance_sq, candidate_k - 1)[:candidate_k]
                selected = selected[np.argsort(distance_sq[selected], kind="stable")]
            else:
                selected = np.argsort(distance_sq, kind="stable")
            rows = [(int(ids[index]), float(distance_sq[index]) ** 0.5) for index in selected]
        except Exception as exc:
            # The snapshot is an optimization, never the availability boundary. Preserve exact
            # sqlite-vec behavior if allocation, revision loading, or NumPy fails.
            log.warning("warm chunk-vector snapshot unavailable; using sqlite-vec: %s", exc)
            return self._search_vector_sqlite(qvec, k, exclude_session=exclude_session, kinds=kinds, exclude_kinds=exclude_kinds)
        ok = self._filter_ids(conn, [rowid for rowid, _distance in rows], exclude_session, kinds, exclude_kinds)
        out, rank = [], 0
        for rowid, distance in rows:
            if rowid in ok:
                rank += 1
                out.append(Candidate(chunk_id=rowid, rank=rank, score=1.0 - distance))
                if rank >= k:
                    break
        return out

    def _search_vector_sqlite(self, qvec, k, *, exclude_session=None, kinds=None,
                              exclude_kinds=None) -> list[Candidate]:
        import sqlite_vec
        conn = self._read_conn()
        # vec0 cannot filter by chunk kind inside the scan, so widen the fetch (k*4, k*64, then
        # every row) until k rows survive the filters or there are no more rows to fetch.
        total = None
        for limit in (k * 4, k * 64, None):
            if limit is None:
                total = conn.execute("SELECT count(*) FROM chunks_vec_rowids").fetchone()[0]
                limit = max(int(total or 0), k)
            rows = conn.execute(
                "SELECT rowid,distance FROM chunks_vec WHERE embedding MATCH ? "
                "ORDER BY distance LIMIT ?",
                (sqlite_vec.serialize_float32(qvec), limit)).fetchall()
            ok = self._filter_ids(conn, [row["rowid"] for row in rows], exclude_session, kinds,
                                  exclude_kinds)
            if len(ok) >= k or len(rows) < limit or total is not None:
                break
        out: list[Candidate] = []
        for row in rows:
            if row["rowid"] not in ok:
                continue
            out.append(Candidate(chunk_id=row["rowid"], rank=len(out) + 1,
                                 score=1.0 - float(row["distance"])))
            if len(out) >= k:
                break
        return out

    @staticmethod
    def _read_chunk_vector_revision(conn: sqlite3.Connection) -> str:
        row = conn.execute("SELECT value FROM kv WHERE key='chunks_vec:revision'").fetchone()
        if not row:
            return "initial"
        try:
            return str(json.loads(row["value"] or "{}").get("revision") or "initial")
        except (TypeError, json.JSONDecodeError, AttributeError):
            return str(row["value"] or "initial")

    @staticmethod
    def _log_vector_changes(conn: sqlite3.Connection, ids, op: str, revision: str) -> None:
        """Record chunk-vector writes in the same transaction as the writes themselves.

        The revision JSON carries the log head, so a reader can tell a logged write (apply the
        delta) from a write by code that does not log (re-read everything). The log keeps the
        last _VECTOR_LOG_KEEP entries; a snapshot older than that falls back to a full reload.
        """
        conn.executemany("INSERT INTO chunks_vec_log(chunk_id,op) VALUES (?,?)",
                         [(int(cid), op) for cid in ids])
        head = conn.execute("SELECT max(seq) FROM chunks_vec_log").fetchone()[0]
        conn.execute("""INSERT INTO kv(key,value) VALUES ('chunks_vec:revision',?)
                        ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                     (json.dumps({"revision": revision, "seq": head}),))
        if head and head % 1000 < len(ids):
            conn.execute("DELETE FROM chunks_vec_log WHERE seq <= ?", (head - _VECTOR_LOG_KEEP,))

    @staticmethod
    def _vector_state(conn: sqlite3.Connection) -> tuple:
        """(revision, log head, vector count): cheap (kv row, PK max, shadow-table count)."""
        revision = SqliteStore._read_chunk_vector_revision(conn)
        try:
            head = int(conn.execute("SELECT coalesce(max(seq), 0) FROM chunks_vec_log")
                       .fetchone()[0])
        except sqlite3.OperationalError:
            head = None  # an un-migrated database: no log, so every change is a full reload
        try:
            count = conn.execute("SELECT count(*) FROM chunks_vec_rowids").fetchone()[0]
        except sqlite3.OperationalError:
            count = conn.execute("SELECT count(*) FROM chunks_vec").fetchone()[0]
        return revision, head, int(count or 0)

    def _chunk_vector_snapshot(self, conn: sqlite3.Connection) -> "_VectorSnapshot":
        """Return a process-warm, exact vector snapshot (ids, vectors, norms, kinds as ONE
        immutable object, so a concurrent swap can never pair one version's ids with another's
        kinds), kept current INCREMENTALLY.

        Until 2026-09-23 any write by another process (the detached `mem index` every SessionEnd
        and PreCompact starts, a feed sync) made the next query re-read every vector -- 109,763
        rows in 2.51 s -- while holding the cache lock, so every concurrent prompt waited behind
        it. Now a changed state is caught up from chunks_vec_log (only the rows written or
        deleted since this snapshot), the new arrays are built outside any lock that readers
        take, and the finished snapshot is swapped in. While one thread catches up, other
        queries use the previous snapshot: at most one write behind, never blocked. Only the
        first load of a process blocks.

        Falls back to a full reload whenever the log cannot account for the change: no log
        yet, a snapshot older than the log's retained window, a revision written by code that
        does not log, a delta larger than _VECTOR_DELTA_MAX, or a row count that does not match
        after the delta (a writer outside the log, such as a direct DELETE).
        """
        snap = self._vector_snapshot
        if snap is not None and snap.state == self._vector_state(conn):
            return snap
        if snap is not None:
            if not self._vector_sync_lock.acquire(blocking=False):
                return snap   # another thread is catching up
        else:
            self._vector_sync_lock.acquire()
        try:
            current = self._vector_snapshot
            if current is not snap and current is not None:
                snap = current            # someone else finished while we waited
                if snap.state == self._vector_state(conn):
                    return snap
            fresh = self._sync_vector_snapshot(conn, snap)
            with self._vector_cache_lock:
                self._vector_snapshot = fresh
            return fresh
        finally:
            self._vector_sync_lock.release()

    def _sync_vector_snapshot(self, conn: sqlite3.Connection, snap):
        import numpy as np
        t0 = time.time()
        reason = "first load" if snap is None else ""
        conn.execute("BEGIN")        # one WAL snapshot for the state, the log and the vectors
        try:
            state = self._vector_state(conn)
            revision, head, count = state
            changes: dict[int, str] = {}
            if snap is not None:
                prev_head = snap.state[1]
                if head is None or prev_head is None:
                    reason = "no change log"
                elif head == prev_head:
                    reason = "revision moved without a logged write (a writer that does not log)"
                else:
                    oldest = conn.execute("SELECT min(seq) FROM chunks_vec_log").fetchone()[0]
                    if oldest is None or oldest > prev_head + 1:
                        reason = "snapshot older than the retained change log"
                    else:
                        n = conn.execute("SELECT count(*) FROM chunks_vec_log WHERE seq > ?",
                                         (prev_head,)).fetchone()[0]
                        if n > max(_VECTOR_DELTA_MAX, len(snap.ids) // 20):
                            reason = f"delta of {n} writes is larger than a reload"
                        else:
                            for cid, op in conn.execute(
                                    "SELECT chunk_id, op FROM chunks_vec_log WHERE seq > ? "
                                    "ORDER BY seq", (prev_head,)):
                                changes[int(cid)] = op
            if reason:
                rows = conn.execute("SELECT rowid,embedding FROM chunks_vec ORDER BY rowid").fetchall()
                kind_of = dict(conn.execute("SELECT id, coalesce(kind,'') FROM chunks").fetchall())
            else:
                puts = [cid for cid, op in changes.items() if op == "put"]
                rows = []
                kind_of = {}
                for i in range(0, len(puts), 500):
                    part = puts[i:i + 500]
                    marks = ','.join('?' * len(part))
                    rows.extend(conn.execute(
                        f"SELECT rowid,embedding FROM chunks_vec WHERE rowid IN ({marks})",
                        part).fetchall())
                    kind_of.update(conn.execute(
                        f"SELECT id, coalesce(kind,'') FROM chunks WHERE id IN ({marks})",
                        part).fetchall())
        finally:
            conn.execute("COMMIT")

        def arrays(rs):
            ids = np.asarray([r["rowid"] for r in rs], dtype=np.int64)
            if rs:
                m = np.frombuffer(b"".join(r["embedding"] for r in rs),
                                  dtype=np.float32).reshape(len(rs), self.dim).copy()
            else:
                m = np.empty((0, self.dim), dtype=np.float32)
            return ids, m, np.einsum("ij,ij->i", m, m)

        vocab = dict(snap.vocab) if (snap is not None and not reason) else {}

        def codes(id_array):
            out = np.empty(len(id_array), dtype=np.int16)
            for i, cid in enumerate(id_array.tolist()):
                kind = kind_of.get(int(cid), "")
                code = vocab.get(kind)
                if code is None:
                    code = vocab[kind] = len(vocab)
                out[i] = code
            return out

        if reason:
            ids, matrix, norms = arrays(rows)
            kinds = codes(ids)
            order = np.argsort(ids, kind="stable")
            fresh = _VectorSnapshot(ids[order], matrix[order], norms[order], kinds[order], vocab,
                                    state)
            log.info("chunk-vector snapshot FULL reload rows=%d in %d ms (%s)",
                     len(ids), int((time.time() - t0) * 1000), reason)
            return fresh
        touched = np.asarray(list(changes), dtype=np.int64)
        add_ids, add_matrix, add_norms = arrays(rows)
        add_kinds = codes(add_ids)
        # Positions of touched ids already in the (sorted) snapshot, found by binary search.
        pos = np.searchsorted(snap.ids, touched)
        pos = pos[(pos < len(snap.ids)) & (snap.ids[np.minimum(pos, len(snap.ids) - 1)] == touched)
                  ] if len(snap.ids) else pos[:0]
        if len(pos):
            keep = np.ones(len(snap.ids), dtype=bool)
            keep[pos] = False
            ids = np.concatenate((snap.ids[keep], add_ids))
            matrix = np.concatenate((snap.matrix[keep], add_matrix))
            norms = np.concatenate((snap.norms[keep], add_norms))
            kinds = np.concatenate((snap.kinds[keep], add_kinds))
        else:
            ids = np.concatenate((snap.ids, add_ids))
            matrix = np.concatenate((snap.matrix, add_matrix))
            norms = np.concatenate((snap.norms, add_norms))
            kinds = np.concatenate((snap.kinds, add_kinds))
        if len(add_ids) and np.any(np.diff(ids) <= 0):
            order = np.argsort(ids, kind="stable")   # a re-put or out-of-order id: re-sort
            ids, matrix, norms, kinds = ids[order], matrix[order], norms[order], kinds[order]
        fresh = _VectorSnapshot(ids, matrix, norms, kinds, vocab, state)
        if len(fresh.ids) != count:
            # The log did not explain the table (a direct DELETE, an older writer): be exact.
            log.warning("chunk-vector delta left %d rows but the table has %d; reloading fully",
                        len(fresh.ids), count)
            return self._sync_vector_snapshot(conn, None)
        log.info("chunk-vector snapshot synced +%d put / -%d del in %d ms (log %s->%s, rows=%d)",
                 len(add_ids), len(changes) - len(add_ids), int((time.time() - t0) * 1000),
                 snap.state[1], head, len(fresh.ids))
        return fresh

    @staticmethod
    def _row_to_chunk(r) -> Chunk:
        return Chunk(id=r["id"], source_id=r["source_id"], kind=r["kind"], role=r["role"],
                     session_id=r["session_id"], project=r["project"], cwd=r["cwd"],
                     ts=_parse_ts(r["ts"]), content=r["content"], context_blurb=r["context_blurb"],
                     ordinal=r["ordinal"] or 0, meta=json.loads(r["meta"] or "{}"))

    def get_chunks(self, ids: Iterable[int]) -> list[Chunk]:
        ids = list(ids)
        if not ids:
            return []
        ph = ",".join("?" * len(ids))
        rows = self._read_conn().execute(f"SELECT * FROM chunks WHERE id IN ({ph})", ids).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def chunks_for_sessions(self, session_ids: Sequence[str], *, limit_per_session: int = 40) -> list[Chunk]:
        session_ids = list(dict.fromkeys(str(value) for value in session_ids if value))
        if not session_ids:
            return []
        ph = ",".join("?" * len(session_ids))
        rows = self._read_conn().execute(
            f"""SELECT * FROM (
                    SELECT chunks.*, row_number() OVER (
                        PARTITION BY session_id ORDER BY ts DESC, id DESC) AS session_rank
                    FROM chunks WHERE session_id IN ({ph})
                ) WHERE session_rank <= ?
                ORDER BY session_id, ts DESC, id DESC""",
            [*session_ids, max(1, limit_per_session)]).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    # ---- curated facts ----
    def upsert_fact(self, *, path, project, name, title, description, type, tags, origin_session_id,
                    body, embedding, mtime, meta=None) -> int:
        search_text = " ".join([name or "", title or "", project or "", " ".join(tags or []),
                                description or "", body or ""])
        with self._locked():
            self._conn.execute("""INSERT INTO facts(path,project,name,title,description,type,tags,
                    origin_session_id,body,search_text,mtime,meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(path) DO UPDATE SET project=excluded.project, name=excluded.name,
                    title=excluded.title, description=excluded.description, type=excluded.type,
                    tags=excluded.tags, origin_session_id=excluded.origin_session_id, body=excluded.body,
                    search_text=excluded.search_text, mtime=excluded.mtime, meta=excluded.meta""",
                    (path, project, name, title, description, type, json.dumps(tags), origin_session_id,
                     body, search_text, mtime, json.dumps(meta or {})))
            fid = self._conn.execute("SELECT id FROM facts WHERE path=?", (path,)).fetchone()["id"]
            self._conn.execute("DELETE FROM facts_fts WHERE rowid=?", (fid,))
            self._conn.execute("INSERT INTO facts_fts(rowid,search_text) VALUES (?,?)", (fid, search_text))
            if embedding and self._vec:
                import sqlite_vec
                self._conn.execute("DELETE FROM facts_vec WHERE rowid=?", (fid,))
                self._conn.execute("INSERT INTO facts_vec(rowid,embedding) VALUES (?,?)",
                                   (fid, sqlite_vec.serialize_float32(embedding)))
            self._conn.commit()
            return fid

    @staticmethod
    def _row_to_fact(r) -> Fact:
        return Fact(id=r["id"], path=r["path"], project=r["project"], name=r["name"], title=r["title"],
                    description=r["description"], type=r["type"], tags=json.loads(r["tags"] or "[]"),
                    origin_session_id=r["origin_session_id"], body=r["body"] or "", mtime=r["mtime"],
                    meta=json.loads(r["meta"] or "{}"))

    def list_facts(self, *, project=None, type=None) -> list[Fact]:
        q, params = "SELECT * FROM facts", []
        cl = []
        if project:
            cl.append("project=?"); params.append(project)
        if type:
            cl.append("type=?"); params.append(type)
        if cl:
            q += " WHERE " + " AND ".join(cl)
        q += " ORDER BY project, type, title"
        with self._locked():
            return [self._row_to_fact(r) for r in self._conn.execute(q, params)]

    def search_facts(self, query, k, *, qvec=None) -> list[Fact]:
        expr = _fts_query(query)
        conn = self._read_conn()
        candidate_k = max(k * 5, 24)
        bm25_ids: list[int] = []
        vector_ids: list[int] = []
        if expr:
            rows = conn.execute("SELECT rowid FROM facts_fts WHERE facts_fts MATCH ? "
                                "ORDER BY bm25(facts_fts) LIMIT ?", (expr, candidate_k)).fetchall()
            bm25_ids = [r["rowid"] for r in rows]
        if qvec and self._vec:
            import sqlite_vec
            rows = conn.execute("SELECT rowid FROM facts_vec WHERE embedding MATCH ? "
                                "ORDER BY distance LIMIT ?",
                                (sqlite_vec.serialize_float32(qvec), candidate_k)).fetchall()
            vector_ids = [r["rowid"] for r in rows]
        ranked = reciprocal_rank_order((bm25_ids, vector_ids), rrf_k=self.cfg.recall.rrf_k)[:k]
        if not ranked:
            return []
        ph = ",".join("?" * len(ranked))
        facts = {r["id"]: self._row_to_fact(r) for r in
                 conn.execute(f"SELECT * FROM facts WHERE id IN ({ph})", ranked)}
        return [facts[fid] for fid in ranked if fid in facts]

    def get_fact(self, fact_id: int) -> Fact | None:
        with self._locked():
            r = self._conn.execute("SELECT * FROM facts WHERE id=?", (fact_id,)).fetchone()
            return self._row_to_fact(r) if r else None

    def update_fact_meta(self, fact_id: int, meta: dict) -> None:
        with self._locked():
            self._conn.execute("UPDATE facts SET meta=? WHERE id=?",
                               (json.dumps(meta or {}), int(fact_id)))
            self._conn.commit()

    def delete_fact(self, path: str) -> None:
        with self._locked():
            r = self._conn.execute("SELECT id FROM facts WHERE path=?", (path,)).fetchone()
            if r:
                self._conn.execute("DELETE FROM facts_fts WHERE rowid=?", (r["id"],))
                if self._vec:
                    self._conn.execute("DELETE FROM facts_vec WHERE rowid=?", (r["id"],))
                self._conn.execute("DELETE FROM facts WHERE id=?", (r["id"],))
                self._conn.commit()

    def facts_titles_map(self) -> dict[str, list[Fact]]:
        from ..lifecycle import fact_is_recallable
        out: dict[str, list[Fact]] = {}
        for f in self.list_facts():
            if not fact_is_recallable(f):
                continue
            out.setdefault(f.project, []).append(f)
        return out

    # ---- graph ----
    def replace_graph(self, nodes, edges) -> None:
        with self._locked():
            self._conn.execute("DELETE FROM graph_edges;")
            self._conn.execute("DELETE FROM graph_nodes;")
            for n in nodes:
                self._conn.execute(
                    "INSERT OR REPLACE INTO graph_nodes(id,label,type,grp,meta) VALUES (?,?,?,?,?)",
                    (n["id"], n.get("label"), n.get("type"), n.get("group"),
                     json.dumps(n.get("meta") or {})))
            for e in edges:
                self._conn.execute(
                    "INSERT INTO graph_edges(source,target,kind,meta) VALUES (?,?,?,?)",
                    (e["source"], e["target"], e.get("kind"), json.dumps(e.get("meta") or {})))
            self._conn.commit()

    def graph(self) -> dict:
        with self._locked():
            nodes = [{"id": r["id"], "label": r["label"], "type": r["type"], "group": r["grp"],
                      "meta": json.loads(r["meta"] or "{}")}
                     for r in self._conn.execute("SELECT * FROM graph_nodes")]
            edges = [{"source": r["source"], "target": r["target"], "kind": r["kind"],
                      "meta": json.loads(r["meta"] or "{}")}
                     for r in self._conn.execute("SELECT * FROM graph_edges")]
        return {"nodes": nodes, "edges": edges}

    # ---- promotion ----
    def add_promotion_candidate(self, *, title, body, type, support, score) -> int:
        with self._locked():
            cur = self._conn.execute("INSERT INTO promotion_candidates(title,body,type,support,score) "
                                     "VALUES (?,?,?,?,?)", (title, body, type, json.dumps(support), score))
            self._conn.commit()
            return cur.lastrowid

    def list_promotions(self, status=None) -> list[dict]:
        with self._locked():
            if status:
                rows = self._conn.execute("SELECT * FROM promotion_candidates WHERE status=? ORDER BY score DESC",
                                          (status,)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM promotion_candidates ORDER BY ts DESC").fetchall()
            out = []
            for row in rows:
                item = dict(row)
                try:
                    item["support"] = json.loads(item.get("support") or "{}")
                except (TypeError, json.JSONDecodeError):
                    item["support"] = {}
                out.append(item)
            return out

    def update_promotion(self, pid, status) -> None:
        with self._locked():
            self._conn.execute("UPDATE promotion_candidates SET status=? WHERE id=?", (status, pid))
            self._conn.commit()

    # ---- anti-memory ----
    def add_anti_memory(self, *, key, reason, chunk_id=None) -> int:
        with self._locked():
            cur = self._conn.execute("INSERT INTO anti_memory(key,reason,chunk_id) VALUES (?,?,?)",
                                     (key, reason, chunk_id))
            self._conn.commit()
            return cur.lastrowid

    def list_anti_memory(self) -> list[dict]:
        return [dict(r) for r in self._read_conn().execute("SELECT * FROM anti_memory ORDER BY ts DESC")]

    # ---- observability ----
    def log_injection(self, *, hook, session_id, prompt_excerpt, n_recalled, n_facts, chars,
                      latency_ms, details=None) -> None:
        with self._locked():
            self._conn.execute("""INSERT INTO injections(hook,session_id,prompt_excerpt,n_recalled,
                    n_facts,chars,latency_ms,details) VALUES (?,?,?,?,?,?,?,?)""",
                    (hook, session_id, prompt_excerpt, n_recalled, n_facts, chars, latency_ms,
                     json.dumps(details or {})))
            self._conn.commit()

    def recent_injections(self, limit=50) -> list[dict]:
        with self._locked():
            rows = []
            for row in self._conn.execute("SELECT * FROM injections ORDER BY ts DESC LIMIT ?", (limit,)):
                item = dict(row)
                try:
                    item["details"] = json.loads(item.get("details") or "{}")
                except (TypeError, json.JSONDecodeError):
                    item["details"] = {}
                rows.append(item)
            return rows

    def log_memory_feedback(self, *, request_id, outcome, session_id=None, reason="",
                            details=None) -> int:
        if outcome not in {"helpful", "neutral", "harmful", "stale"}:
            raise ValueError("invalid memory feedback outcome")
        with self._locked():
            cur = self._conn.execute(
                "INSERT INTO memory_feedback(request_id,session_id,outcome,reason,details) "
                "VALUES (?,?,?,?,?)",
                (request_id, session_id, outcome, reason, json.dumps(details or {})),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def recent_memory_feedback(self, limit=50) -> list[dict]:
        with self._locked():
            rows = []
            for row in self._conn.execute(
                    "SELECT * FROM memory_feedback ORDER BY ts DESC, id DESC LIMIT ?", (limit,)):
                item = dict(row)
                try:
                    item["details"] = json.loads(item.get("details") or "{}")
                except (TypeError, json.JSONDecodeError):
                    item["details"] = {}
                rows.append(item)
            return rows

    def record_metric(self, metric, value, *, run_id=None, details=None) -> None:
        with self._locked():
            self._conn.execute("INSERT INTO metrics(metric,value,run_id,details) VALUES (?,?,?,?)",
                               (metric, value, run_id, json.dumps(details or {})))
            self._conn.commit()

    def metric_series(self, metric) -> list[dict]:
        with self._locked():
            return [dict(r) for r in self._conn.execute(
                "SELECT ts,value,run_id,details FROM metrics WHERE metric=? ORDER BY ts", (metric,))]

    def metric_days(self, metric) -> list[dict]:
        return [dict(r) for r in self._read_conn().execute(
            "SELECT max(ts) AS ts, value FROM metrics WHERE metric=? GROUP BY substr(ts,1,10) "
            "ORDER BY ts", (metric,))]

    # ---- misc ----
    def counts(self) -> dict:
        with self._locked():
            def n(q):
                return self._conn.execute(q).fetchone()[0]
            return {"sources": n("SELECT count(*) FROM sources"),
                    "chunks": n("SELECT count(*) FROM chunks"),
                    "chunks_embedded": n("SELECT count(*) FROM chunks_vec") if self._vec else 0,
                    "facts": n("SELECT count(*) FROM facts"),
                    "injections": n("SELECT count(*) FROM injections"),
                    "feedback": n("SELECT count(*) FROM memory_feedback")}

    def kv_get(self, key: str) -> dict | None:
        with self._locked():
            r = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
            return json.loads(r["value"]) if r else None

    def kv_set(self, key: str, value: dict) -> None:
        with self._locked():
            self._conn.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, json.dumps(value)))
            self._conn.commit()
