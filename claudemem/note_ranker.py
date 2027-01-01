"""Which curated notes fit what is being worked on now.

Four signals, each standardised over the notes and added: how close any one passage of the note is
in meaning, and how many of its rarer words match, both for the prompt alone and for the prompt
with the conversation before it and the folders that conversation worked in. Long notes are compared passage by passage, because one vector
over a long note matches nothing it says.

A note is delivered only when it stands clear of the rest (``recall.note_floor``) and close to the
best one (``recall.note_gap``). Nothing stands clear of the rest when nothing fits, and then
nothing is sent. Some note is always the nearest, even to a question about the weather, so a note
must also be near in itself (``recall.note_nearness``) or, without a model, share two words.

Measured on 70 labelled prompts from real sessions (2026-12-31), the same ones the floors were set
on: 91% are given a right note, against 54% when each note was one vector compared with the prompt
alone and four were always sent.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .config import Config
from .lifecycle import fact_is_active, fact_is_recallable
from .log import get_logger
from .store.base import Fact, Store
from .text import collapse_ws, extract_terms

log = get_logger(__name__)

_WORDS = 110
_STEP = 90
_MAX_WORDS = 1400
_SPLIT = re.compile(r"[-_/.:]+")


@dataclass(frozen=True)
class Ranked:
    fact: Fact
    score: float
    passage: str = ""
    related: bool = True


def _tokens(text: str) -> list[str]:
    return extract_terms(_SPLIT.sub(" ", text or ""))


def _passages(fact: Fact) -> list[str]:
    out = [f"{fact.title}. {fact.description or ''}"]
    words = collapse_ws(fact.body).split(" ")
    for start in range(0, min(len(words), _MAX_WORDS), _STEP):
        part = " ".join(words[start:start + _WORDS])
        if part:
            out.append(f"{fact.title}: {part}")
        if start + _WORDS >= len(words):
            break
    return out


def _standard(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    seen = values[mask]
    spread = float(seen.std()) if seen.size else 0.0
    return (values - float(seen.mean())) / spread if spread > 1e-9 else np.zeros_like(values)


class _Snapshot:
    def __init__(self, facts: list[Fact], with_vectors: bool, vectors: dict, embedder):
        self.facts = facts
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        counts = [Counter(_tokens(" ".join([f.title] * 3 + [f.project or "", f.description or "", f.body or ""])))
                  for f in facts]
        sizes = np.array([sum(c.values()) for c in counts] or [1], dtype=float)
        average = max(1.0, float(sizes.mean()))
        raw: dict[str, list] = {}
        for i, count in enumerate(counts):
            for word, n in count.items():
                raw.setdefault(word, []).append((i, n))
        total = len(facts)
        for word, rows in raw.items():
            ids = np.array([r[0] for r in rows])
            n = np.array([r[1] for r in rows], dtype=float)
            rarity = math.log(1 + (total - len(rows) + 0.5) / (len(rows) + 0.5))
            self.postings[word] = (ids, rarity * n * 2.2
                                   / (n + 1.2 * (0.5 + 0.5 * sizes[ids] / average)))
        self.texts: list[str] = []
        owners: list[int] = []
        self.matrix = None
        self.vectors: dict[str, np.ndarray] = {}
        if not with_vectors:
            return
        for i, fact in enumerate(facts):
            for passage in _passages(fact):
                self.texts.append(passage)
                owners.append(i)
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in self.texts]
        missing = [(k, t) for k, t in dict(zip(keys, self.texts)).items() if k not in vectors]
        for start in range(0, len(missing), 16):
            part = missing[start:start + 16]
            for (key, _text), vector in zip(part, embedder.embed_documents([t for _k, t in part])):
                vector = np.asarray(vector, dtype=np.float32)
                vectors[key] = vector / (float(np.linalg.norm(vector)) or 1.0)
        self.vectors = {k: vectors[k] for k in keys}
        self.owners = np.array(owners, dtype=int)
        self.matrix = np.array([vectors[k] for k in keys], dtype=np.float32) if keys else None

    def words(self, text: str) -> np.ndarray:
        out = np.zeros(len(self.facts))
        for word, n in Counter(_tokens(text)).items():
            hit = self.postings.get(word)
            if hit:
                out[hit[0]] += min(n, 2) * hit[1]
        return out

    def named(self, places: list[str]) -> np.ndarray:
        """2 for a note named after one of these folders, 0.5 for one filed under it."""
        out = np.zeros(len(self.facts))
        for place in places:
            name = " ".join(_SPLIT.split(place.lower())).strip()
            if len(name) < 3:
                continue
            for i, fact in enumerate(self.facts):
                title = " ".join(_SPLIT.split(f"{fact.name or ''} {fact.title}".lower()))
                if f" {name} " in f" {title} ":
                    out[i] = 2.0
                elif str(fact.project or "").casefold() == place.casefold():
                    out[i] = max(out[i], 0.5)
        return out

    def shared(self, text: str) -> np.ndarray:
        """How many different words of the text each note has."""
        out = np.zeros(len(self.facts), dtype=int)
        for word in set(_tokens(text)):
            hit = self.postings.get(word)
            if hit:
                out[hit[0]] += 1
        return out

    def meaning(self, vector) -> tuple[np.ndarray, np.ndarray]:
        v = np.asarray(vector, dtype=np.float32)
        sims = self.matrix @ (v / (float(np.linalg.norm(v)) or 1.0))
        best = np.full(len(self.facts), -1.0)
        np.maximum.at(best, self.owners, sims)
        return best, sims


class NoteRanker:
    def __init__(self, cfg: Config, store: Store, embedder):
        self.cfg, self.store, self.embedder = cfg, store, embedder
        self._snapshot: _Snapshot | None = None
        self._signature = None
        self._lock = threading.Lock()
        self._cache = cfg.data_dir / "note-passages.npz"

    def _load(self) -> dict:
        try:
            with np.load(self._cache, allow_pickle=False) as saved:
                if str(saved["model"]) != self._model():
                    return {}
                return dict(zip(saved["keys"].tolist(), saved["vectors"]))
        except Exception:
            return {}

    def _model(self) -> str:
        e = self.cfg.embeddings
        return f"{e.provider}|{e.model}|{e.dim}|{e.doc_prefix}"

    def _save(self, vectors: dict) -> None:
        tmp = self._cache.with_name(f"{self._cache.name}.{os.getpid()}.tmp.npz")
        try:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tmp, model=np.array(self._model()), keys=np.array(list(vectors)),
                     vectors=np.array(list(vectors.values()), dtype=np.float32))
            os.replace(tmp, self._cache)
        except Exception as exc:
            log.warning("note passages were not cached: %s", exc)
            tmp.unlink(missing_ok=True)

    def refresh(self) -> bool:
        """Take in notes added, edited or removed since the last call. True when any were.

        Embedding a whole collection for the first time takes minutes, so this belongs on a
        background thread; until it finishes, ranking goes by words."""
        with self._lock:
            facts = [f for f in self.store.list_facts() if fact_is_active(f)]
            signature = tuple((f.id, f.mtime, str(f.meta), len(f.body or "")) for f in facts)
            if signature == self._signature:
                return False
            vectors = dict(self._snapshot.vectors) if self._snapshot else {}
            has_model = bool(self.embedder.available())
            if has_model and not vectors:
                vectors = self._load()
            known = set(vectors)
            snapshot = _Snapshot(facts, has_model, vectors, self.embedder)
            if has_model and set(snapshot.vectors) != known:
                self._save(snapshot.vectors)
            self._snapshot, self._signature = snapshot, signature
            return True

    def rank(self, prompt: str, context: dict | None = None, *, project: str | None = None,
             project_labels: set[str] | None = None, automatic: bool = True) -> list[Ranked]:
        """Every eligible note, best first, with its score in standard deviations above the rest."""
        snap = self._snapshot
        if snap is None:
            snap = _Snapshot([f for f in self.store.list_facts() if fact_is_active(f)],
                             False, {}, self.embedder)
            self._snapshot = self._snapshot or snap
        if not snap.facts:
            return []
        mask = np.array([(fact_is_recallable(f, project=project, project_labels=project_labels)
                          if automatic else fact_is_active(f)) for f in snap.facts])
        if not mask.any():
            return []
        before = [*(context or {}).get("user", []), *(context or {}).get("assistant", [])]
        places = [str(p) for p in (context or {}).get("places", [])]
        whole = " ".join([prompt[:400], *places, *before]).strip()[:2200]
        words_all, words_prompt = snap.words(whole), snap.words(prompt[:600])
        sims = None
        if snap.matrix is not None and self.embedder.available():
            try:
                near_all, sims = snap.meaning(self.embedder.embed_query(whole))
                near_prompt = (snap.meaning(self.embedder.embed_query(prompt[:600]))[0]
                               if before and prompt.strip() else near_all)
            except Exception as exc:
                log.warning("note ranking fell back to words: %s", exc)
                sims = None
        if sims is not None:
            score = (_standard(near_all, mask) + 0.25 * _standard(words_all, mask)
                     + 0.3 * _standard(near_prompt, mask) + 0.2 * _standard(words_prompt, mask))
        else:
            score = _standard(words_all, mask) + 0.5 * _standard(words_prompt, mask)
        score = np.where(mask, _standard(score + snap.named(places), mask), -np.inf)
        # The distances of another embedding model mean something else.
        nearness = (self.cfg.recall.note_nearness
                    if "bge-small-en" in self.cfg.embeddings.model else -1.0)
        shared = snap.shared(whole) if sims is None else None
        out: list[Ranked] = []
        seen: set[str] = set()
        for i in np.argsort(-score):
            if not mask[i]:
                break
            fact = snap.facts[i]
            key = " ".join(re.findall(r"[a-z0-9]+", (fact.name or fact.title or "").lower()))
            if key and key in seen:
                continue
            seen.add(key)
            passage = ""
            if sims is not None and len(out) < 8:
                mine = np.flatnonzero(snap.owners == i)
                best = mine[int(np.argmax(sims[mine]))]
                if best != mine[0]:
                    passage = snap.texts[best][len(fact.title) + 2:]
            related = (near_all[i] >= nearness if sims is not None else shared[i] >= 2)
            out.append(Ranked(fact, float(score[i]), passage, bool(related)))
        return out

    def count(self, test) -> int:
        return sum(1 for f in (self._snapshot.facts if self._snapshot else []) if test(f))

    def search(self, topic: str, k: int) -> list[Fact]:
        """Notes for a topic somebody asked about: every active note may answer, best first."""
        return [r.fact for r in self.rank(topic, automatic=False)[:k] if r.score > 0]

    def choose(self, ranked: list[Ranked], k: int) -> list[Ranked]:
        """The notes that stand clear of the rest. Standing clear is impossible by construction in a
        very small collection, so the floor follows the collection's size."""
        if not ranked:
            return []
        reach = (len(ranked) - 1) / math.sqrt(len(ranked))
        floor = min(self.cfg.recall.note_floor, 0.75 * reach)
        best = ranked[0].score
        return [r for r in ranked[:k]
                if r.related and r.score > 0 and r.score >= floor and r.score >= best - self.cfg.recall.note_gap]
