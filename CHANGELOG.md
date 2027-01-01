# Changelog

## Unreleased

- Notes for a prompt are now chosen from the prompt **and the conversation before it**, read from the
  tail of the session's transcript. Most prompts ("do it", "is it fixed?") do not say what they are
  about. Long notes are compared passage by passage, and word matches count by how rare the word is.
  On 70 labelled prompts from real sessions, 91% are now given a right note (the old code: 54%),
  the first note is right for 84% (was 31%), and 77% of the notes sent are right (was 24%). The
  floors were tuned on these same prompts. On 45 others, scored afterwards, 41 are given a right note
  (old: 30), the first is right for 38 (old: 17), and 57 of 72 notes sent are right (old: 54 of 180).
- The folders a session's latest commands worked in count too: a note named after that project is
  given first. After a compaction, the summary stands in for the conversation it replaced.
- A note is sent only when it stands clear of the others and is near in itself, so an unrelated
  prompt is given none. Before, every prompt was given four.
- Past sessions are quoted only when an earlier *reply* answers the prompt (at most two). Before, six
  excerpts were sent each time, and most were echoes of the prompt.
- Each note now shows the passage that fits, not just its description.
- When the warm server is away, the keyword fallback ranks the same way by words alone: right note
  first for 77% of the same prompts, in about 10 ms.
- `mem facts`, the dashboard and the MCP search use the same ranking: 20 of 22 golden topics have the
  right note first (was 15).
- The session-start map leaves out notes that the project's own MEMORY.md already lists, puts this
  project first and the rest newest first, and fits several times more titles in the same space.
- Dashboard: a menu on phones (there was none), charts that draw at once (they were sent one point a
  minute for months), a readable graph, the true number of pending candidates, and a memory switch
  that is on when memory is on.
- Notes are no longer guessed from cue phrases after each session: one of 59 was worth keeping.
  `mem promote` still runs the scan by hand.
- A compaction summary is indexed as a summary, not as something the user said.
- The notice about project-scoped notes appears only when a note was really withheld.

- Recall no longer derives staleness labels on the prompt path. The index pass fills them in on rows
  written by an older version, and the phrase scan is cached per text. The notes step fell from about
  1-3 s to about 0.03-0.12 s on a fully loaded machine.
- Background-task events delivered through UserPromptSubmit no longer trigger recall.
- The warm server runs one priority step above normal on Windows.

## 0.3.0 — 2026-08-03

- Added semantic, episodic, and procedural memory kinds plus bounded importance metadata.
- Added explicit temporal claims, deterministic contradiction detection, conflict inspection, and
  fail-closed automatic recall until a conflict is resolved by validity or supersession.
- Added client-neutral transcript adapters through a small protocol and Python entry points; adapter
  extensions load only in the background indexer, never in prompt hooks.
- Added review-first background consolidation for durable decisions, outcomes, and recurring lessons.
- Added delivery-level chunk/fact attribution and a conservative, offline-only feedback learner with
  Bayesian shrinkage, bounded weights, golden-set gates, and no automatic production activation.
- Added read-only rank sweeps, native-dimension embedding bake-offs, and a LongMemEval session-
  retrieval adapter. All experiments write auditable reports and cannot mutate the live index.
- Corrected local embedding calls to use model-specific query and passage semantics.
- Replaced concurrent SQLite flat-vector SQL scans on the warm path with an exact, revision-tracked
  in-memory matrix that updates incrementally during indexing; four-way loaded delivery fell from
  about 3.49s to at most 1.91s across the final repeated gates without changing the 3.0s SLO.
- Extended graph storage with typed node/edge metadata and expanded the regression suite to 53 checks.

## 0.2.0 — 2026-08-02

- Added a canonical, client-neutral `~/.agent-memory/notes` store while preserving legacy Claude
  note compatibility.
- Added temporal lifecycle, provenance, confidence, visibility, and file-preserving supersession.
- Added progressive-disclosure MCP retrieval and request-linked usefulness feedback.
- Removed the remote startup-code carrier and made hook installation clean up old registrations.
- Enforced loopback-only HTTP access, trusted hosts, and safe browser origins.
- Added atomic note writes, lifecycle-aware promotion and graph edges, and hardened backup handling.
- Added concurrent query microbatching and startup retrieval prewarming to keep four-worker loaded
  delivery below the 3-second hybrid SLO, including immediately after restart.
- Added a verified dependency lock, a manual/weekly offline quality workflow, and a release gate.
- Expanded the regression suite from 42 to 48 checks.
