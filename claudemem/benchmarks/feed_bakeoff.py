"""Embedding-model bake-off on REAL fleet asks, through the production retriever.

Nothing here is authored for a test. The queries are real questions members asked the fleet
(eval/fleet_asks_leakfree.jsonl: the ask's own context with every sentence that restates the
question removed); the target is the answer the leader actually gave (a feed record). The corpus
is the whole fleet knowledge feed the beacon mirrors (~/.agent-memory/feeds/fleet.jsonl), every
record, no sampling.

Each candidate model gets a throwaway store: the feed is synced into it and embedded with that
model, then every query runs through Retriever.search_feeds -- the path per-prompt recall uses.
BM25 is identical in every store, so the embedder is the only variable. Reported per model:
dense-only and hybrid hit@1/5/10/25 and MRR, hybrid+rerank @1/5, index time and query latency.
The live store and live config are never touched.

    python -m claudemem.benchmarks.feed_bakeoff --out <dir> [--only name,...]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import replace
from pathlib import Path

CANDIDATES = {
    # name: (embeddings overrides, policy note)
    "bge-small-en-v1.5 (live)": (dict(provider="local", model="BAAI/bge-small-en-v1.5", dim=384,
                                      query_prefix="", doc_prefix=""), "BAAI-published: barred"),
    "embeddinggemma-300m fp32": (dict(provider="onnx", model="embeddinggemma-300m-onnx", dim=768,
                                      onnx_file="onnx/model.onnx", max_length=512,
                                      query_prefix="task: search result | query: ",
                                      doc_prefix="title: none | text: "), "Google: allowed"),
    "embeddinggemma-300m int8": (dict(provider="onnx", model="embeddinggemma-300m-onnx", dim=768,
                                      onnx_file="onnx/model_quantized.onnx", max_length=512,
                                      query_prefix="task: search result | query: ",
                                      doc_prefix="title: none | text: "), "Google: allowed"),
    "nomic-embed-text-v1.5": (dict(provider="local", model="nomic-ai/nomic-embed-text-v1.5", dim=768,
                                   query_prefix="search_query: ", doc_prefix="search_document: "),
                              "Nomic (US): allowed"),
    "mxbai-embed-large-v1": (dict(provider="local", model="mixedbread-ai/mxbai-embed-large-v1", dim=1024,
                                  query_prefix="Represent this sentence for searching relevant passages: ",
                                  doc_prefix=""), "Mixedbread (DE): allowed"),
    "arctic-embed-m-v2.0 int8": (dict(provider="onnx", model="snowflake-arctic-embed-m-v2.0-onnx",
                                      dim=768, onnx_file="onnx/model_int8.onnx", max_length=512,
                                      pooling="graph", query_prefix="query: ", doc_prefix=""),
                                 "Snowflake (US) on an Alibaba base: Zac to confirm"),
    "arctic-embed-l-v2.0 int8": (dict(provider="onnx", model="snowflake-arctic-embed-l-v2.0-onnx",
                                      dim=1024, onnx_file="onnx/model_int8.onnx", max_length=512,
                                      pooling="graph", query_prefix="query: ", doc_prefix=""),
                                 "Snowflake (US) on a BAAI base: Zac to confirm"),
}
KS = (1, 5, 10, 25)


def _load_queries(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("q") and r.get("target_id"):
                rows.append(r)
    return rows


def _rank(results, target: str) -> int | None:
    for i, r in enumerate(results, 1):
        if (r.chunk.meta or {}).get("record_id") == target:
            return i
    return None


def _score(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    out = {f"@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 4) for k in KS}
    out["mrr"] = round(sum(1.0 / r for r in ranks if r) / n, 4)
    return out


def run_one(name: str, overrides: dict, queries: list[dict], feeds: Path, work: Path) -> dict:
    from ..config import load_config
    from ..store.factory import _make
    from .. import knowledge_feed
    from ..indexer import embed_pending
    from ..retriever import Retriever

    cfg = load_config()
    db = work / (name.split()[0].replace("/", "_") + "-" + str(abs(hash(name)) % 10**6) + ".db")
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            p.unlink()
    em = dict(overrides)
    cfg = replace(cfg, embeddings=replace(cfg.embeddings, document_microbatch_size=32, **em),
                  store=replace(cfg.store, sqlite=replace(cfg.store.sqlite, path=str(db))))
    store = _make(cfg, "sqlite")
    fs = knowledge_feed.sync(cfg, store, directory=feeds, from_start=True, dry_run=False)
    t = time.perf_counter()
    embedded = embed_pending(cfg, store)
    index_s = time.perf_counter() - t
    ret = Retriever(cfg, store)
    dense, hybrid, rerank, lat = [], [], [], []
    for row in queries:
        q = row["q"]
        t = time.perf_counter()
        qvec = ret.embed_query(q)
        lat.append((time.perf_counter() - t) * 1000)
        dense.append(_rank(ret.search(q, tier="hot", k=25, kinds=("feed",), qvec=qvec,
                                      use_bm25=False, do_rerank=False), row["target_id"]))
        hybrid.append(_rank(ret.search(q, tier="hot", k=25, kinds=("feed",), qvec=qvec,
                                       do_rerank=False), row["target_id"]))
        rerank.append(_rank(ret.search(q, tier="full", k=25, kinds=("feed",), qvec=qvec,
                                       do_rerank=True), row["target_id"]))
    return {"model": name, "records": fs.put, "embedded": embedded, "index_s": round(index_s, 1),
            "docs_per_s": round(embedded / index_s, 1) if index_s else None,
            "query_p50_ms": round(statistics.median(lat), 1),
            "query_p95_ms": round(sorted(lat)[int(len(lat) * 0.95) - 1], 1),
            "dense": _score(dense), "hybrid": _score(hybrid), "hybrid_rerank": _score(rerank),
            "dense_ranks": dense}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(Path(__file__).resolve().parents[2] / "eval"
                                             / "fleet_asks_leakfree.jsonl"))
    ap.add_argument("--feeds", default=os.path.expanduser("~/.agent-memory/feeds"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = _load_queries(Path(a.queries))
    # A private snapshot of the feed: sync() keeps its byte offset BESIDE the feed file, and a run
    # against the live feeds directory would move the live store's offset.
    import shutil
    snap = out / "feeds"
    snap.mkdir(exist_ok=True)
    for f in snap.glob("*"):
        f.unlink()
    for f in Path(a.feeds).glob("*.jsonl"):
        shutil.copy2(f, snap / f.name)
    a.feeds = str(snap)
    names = [n for n in CANDIDATES if not a.only or any(s in n for s in a.only.split(","))]
    print(f"queries={len(queries)} feeds={a.feeds} models={names}", flush=True)
    for name in names:
        overrides, policy = CANDIDATES[name]
        try:
            row = run_one(name, overrides, queries, Path(a.feeds), out)
            row["policy"] = policy
        except Exception as exc:                          # one broken candidate never hides the rest
            row = {"model": name, "policy": policy, "error": f"{type(exc).__name__}: {exc}"}
        with open(out / "results.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        brief = {k: v for k, v in row.items() if k != "dense_ranks"}
        print("RESULT " + json.dumps(brief), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
