# Memory model

The memory layer is machine-wide and client-neutral. Claude Code and Codex are currently built-in
sources and delivery clients; neither owns the memory model. Other local agent runtimes can join via
the transcript-adapter contract or MCP without changing the core.

## Three useful kinds of memory

- **Semantic** — durable facts, preferences, architectural decisions, and relationships.
- **Episodic** — an observed event or outcome: what happened, in what context, and how it ended.
- **Procedural** — a reusable way of working, including corrections and verified practices.

Every curated Markdown note can carry `memory_kind` and an `importance` from 0 to 1. Older notes are
compatible and default conservatively. These fields influence ranking only slightly; lexical/vector
relevance and lifecycle eligibility remain dominant.

```yaml
---
name: memory-model-selection
description: The embedding model currently approved for production memory.
metadata:
  type: reference
  memory_kind: semantic
  importance: 0.9
  claims:
    - subject: memory.embedding
      predicate: model
      object: BAAI/bge-small-en-v1.5
      cardinality: one
      confidence: 1.0
      valid_from: 2026-08-03T00:00:00Z
      provenance: model-bakeoff-20260803-055032
---
```

## Temporal claims and contradictions

Claims are optional and explicit. A claim has a subject, predicate, object, cardinality (`one` or
`many`), confidence, optional validity interval, status, and provenance. The system does not pretend
that arbitrary prose has been perfectly converted into a knowledge graph.

Two active, overlapping, single-valued claims with the same subject and predicate but different
objects are a conflict. Both notes remain visible for audit and manual search, but both are withheld
from automatic recall. Resolve the conflict by superseding one note, ending a validity interval, or
marking a genuinely multi-valued relation as `many`. Inspect conflicts with `mem conflicts` or the
MCP `memory_conflicts` tool. This is deliberately fail-closed: unresolved truth is not injected as if
it were settled.

## State claims: as-of and verify

A durable fact ("EmployeeId is the HR join key") and a state claim ("Alice still needs the
mail grant", "port 8001 serves the 26B", "verify_agent is red") are different kinds of
knowledge, and prose does not mark the difference. A state claim is true on the day it is written
and decays from then on; nothing edits the note when the world changes, because the person who
changes the world (an admin in a portal, a deploy, a restart) is not the agent that wrote it.
Measured 2026-09-10: three wrong answers in one day, each from a note that was right when written.

So every curated note dates itself at recall, and a state claim says so:

```
- [project] mail_ingest — ... alice and bob still need the tenant-side grant
  STATE as of 2026-08-13 (28 d ago) · UNVERIFIED — no verify line; check the live surface before acting on it
- [reference] gpu-01 :8001 — the alias to the large model
  STATE as of 2026-09-10 (today) · verify before acting: curl http://127.0.0.1:8001/v1/models
- [reference] HR join key — EmployeeId, VARCHAR(50)
  as of 2026-06-01 (101 d ago)
```

* **as-of** is the date the state was last known true: `metadata.asof` (YYYY-MM-DD) if the
  author set it, else the harness's `metadata.modified`, else the file mtime.
* **verify** is the check that returns the current truth: `metadata.verify` or a body line
  `verify: <command or URL>`. Write the check, not the answer. "Run
  `mail_grant_probe <user>`" outlives "Alice lacks the grant".
* A state claim past `recall.stale_days` (default 7) with no verify line is **stale**: it is
  still injected, labelled UNVERIFIED, and ranked slightly below a checked or fresher note of
  equal relevance. It is never hidden: dated narrative has value, and hiding is what made the
  original conflict rule fail-closed for explicit claims only.
* Detection is a literal phrase list (`claudemem.staleness.STATE_PATTERNS`): "still needs",
  "is down", "not yet", "as of 2026-…", "port 8001 serves …", "no user picker". A false STATE
  label costs one extra line; a missed one costs a wrong act, so the list errs toward labelling.

Verbs:

```
mem stale [--days N] [--project P] [--all] [--json]   # state notes with no check, oldest first
mem attest <note> --verify "<command or URL>" [--asof YYYY-MM-DD]
mem retire <note> --superseded-by "<note name, URL, command, or sentence>" [--reason ...]
```

`attest` and `retire` edit the frontmatter `metadata:` block in place and leave every other
byte of the file alone; `retire` sets `status: superseded` (which the lifecycle already withholds
from automatic recall) and prepends a `> RETIRED <date>: superseded by …` line so a human reading
the file sees it first. Both reindex the notes afterwards.

## Consolidation

`mem consolidate` mines durable candidate memories from transcripts. It runs only
when asked: of 59 candidates drafted automatically up to 2027-01-01, one was worth keeping, and
notes worth having are written directly. Setting `consolidation.auto_after_index` brings the
automatic scan back, at most once per configured interval. It creates review candidates only; it never
silently promotes generated text into authoritative notes. Decisions, verified outcomes, explicit
user corrections, and recurring lessons receive stronger evidence than generic progress narration.

Markdown files remain the source of truth. Types, graph metadata, conflict indexes, embeddings, and
ranking signals are all rebuildable derived state.
