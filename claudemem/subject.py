"""Canonical SUBJECT resolution: what a memory is *about*, independent of where it was written.

WHY THIS EXISTS (measured 2026-09-15). A memory's identity was the working directory. That is a
PROXY for its subject, and a bad one: an unattended responder runs in a git worktree at
``C:\\code\\-wt-responder-<slug>-<id>``, a SIBLING of the checkout it is working on, so
``Path(cwd).name`` produced ``-wt-responder-budget-app-0633`` where the main checkout
produced ``budget-app``. Ten such namespaces exist on this machine. Same repository, same
work, two identities -- and anything scoped by that label silently split in half.

THE RULE: a subject is the normalized ORIGIN REMOTE of the enclosing repository. A worktree shares
its repository's config, so it resolves to the same subject as the main checkout for free. This is
deliberately the SAME definition the fleet hub uses for crossover detection ("_agents\\billing
IS billing, and two apps inside one monorepo are NOT the same project"), reimplemented here
rather than invented, because two definitions of "same project" is how this class of bug returns.

HONEST FAILURE. A directory with no repository, or a repository with no origin, has NO canonical
subject. This module says so (``resolved=False``) instead of guessing, and callers degrade loudly.
A subject we cannot resolve must never masquerade as one we can: that is how a note about one
project leaks into another.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

#: How many parents to search for a repository root before giving up. Matches the fleet gate.
_MAX_PARENTS = 10
#: A monorepo is a root holding at least this many Django apps; below it, the leaf is not a subject.
_MONOREPO_MIN_APPS = 3


@dataclass(frozen=True)
class Subject:
    """What a memory is about.

    ``key`` is the stable identity used for scoping. ``resolved`` says whether it came from a real
    origin remote (trustworthy, shared across checkouts and machines) or from a path fallback
    (local-only, must not be treated as authoritative).
    """

    key: str
    app: str = ""
    resolved: bool = False
    reason: str = ""

    @property
    def scoped_key(self) -> str:
        """The identity including the monorepo app, which is a distinct subject."""
        return f"{self.key}#{self.app}" if self.app else self.key

    def __bool__(self) -> bool:
        return bool(self.key)


def normalize_remote(url: str) -> str:
    """A remote URL reduced to ``host/path`` so every spelling of one repo agrees.

    ``git@h:g/r.git``, ``ssh://git@h/g/r.git`` and ``https://u:tok@h/g/r`` are one subject. The
    credential in an HTTPS remote is stripped: it is not part of the repository's identity, and a
    token must never become half of a cache key.
    """
    u = (url or "").strip()
    if not u:
        return ""
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u)
    if "@" in u and "/" not in u.split("@", 1)[0]:
        u = u.split("@", 1)[1]
    u = u.replace(":", "/", 1) if re.match(r"^[^/]+:[^/\d]", u) else u
    # Trailing separators come off FIRST: `.../r.git/` must still lose its `.git`, or one
    # repository acquires two identities and every subject-scoped decision silently splits.
    u = u.strip("/")
    u = re.sub(r"\.git$", "", u)
    u = u.strip("/")
    u = re.sub(r"/{2,}", "/", u)
    return u.lower()


def _repo_root(start: Path) -> Path | None:
    for cand in [start] + list(start.parents)[:_MAX_PARENTS]:
        try:
            if (cand / ".git").exists():
                return cand
        except OSError:
            continue
    return None


def _git_config_path(root: Path) -> Path | None:
    """The repository's config, following a WORKTREE's ``.git`` file to the shared common dir.

    This single hop is the whole reason a worktree and its main checkout agree on a subject: a
    worktree's ``.git`` is a FILE holding ``gitdir:``, whose ``commondir`` points at the real
    repository. Read the pointer and both land on one config, one origin, one identity.
    """
    git = root / ".git"
    try:
        if git.is_dir():
            return git / "config"
        text = git.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"gitdir:\s*(.+)", text)
    if not m:
        return None
    gd = Path(m.group(1).strip())
    if not gd.is_absolute():
        gd = (root / gd).resolve()
    common = gd / "commondir"
    try:
        if common.is_file():
            cd = Path(common.read_text(encoding="utf-8").strip())
            gd = cd if cd.is_absolute() else (gd / cd).resolve()
    except OSError:
        pass
    return gd / "config"


def _origin_url(cfg_path: Path | None) -> str:
    if cfg_path is None:
        return ""
    try:
        if not cfg_path.is_file():
            return ""
        section = ""
        for line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.strip()
            if t.startswith("["):
                section = t.lower()
            elif section.startswith('[remote "origin"]') and t.lower().startswith("url") and "=" in t:
                return t.split("=", 1)[1].strip()
    except OSError:
        return ""
    return ""


def _monorepo_app(cwd: Path, root: Path) -> str:
    """The app segment, but ONLY inside a real multi-app monorepo.

    Two apps inside django-framework are not the same subject. A single app in its own repo is not
    a monorepo, and calling its directory an "app" would split one subject in two.
    """
    try:
        rel = cwd.relative_to(root)
    except ValueError:
        return ""
    first = rel.parts[0] if rel.parts else ""
    if not first:
        return ""
    try:
        if not (root / first / "apps.py").is_file():
            return ""
        n = 0
        for child in root.iterdir():
            if child.is_dir() and (child / "apps.py").is_file():
                n += 1
                if n >= _MONOREPO_MIN_APPS:
                    return first
    except OSError:
        return ""
    return ""


def resolve_subject(cwd: str | os.PathLike | None) -> Subject:
    """The canonical subject for a working directory. Never raises; says when it could not resolve."""
    if not cwd:
        return Subject(key="", resolved=False, reason="no working directory given")
    try:
        p = Path(str(cwd)).resolve()
    except OSError:
        p = Path(str(cwd))
    root = _repo_root(p)
    if root is None:
        # A real answer, not a guess: this path is not in a repository, so it has no shared subject.
        return Subject(key=_path_fallback(p), resolved=False,
                       reason="no git repository at or above this path")
    url = _origin_url(_git_config_path(root))
    key = normalize_remote(url)
    if not key:
        return Subject(key=_path_fallback(root), app=_monorepo_app(p, root), resolved=False,
                       reason="repository has no origin remote")
    return Subject(key=key, app=_monorepo_app(p, root), resolved=True, reason="origin remote")


def _path_fallback(p: Path) -> str:
    """A stable LOCAL-ONLY key. Prefixed so it can never be mistaken for a resolved remote."""
    name = (p.name or str(p)).strip().lower()
    return f"local:{name}" if name else ""


def authorship(env: dict | None = None) -> dict:
    """Provenance fields for a note being written: attended, or unattended and under which task.

    Read from the environment the launcher already sets (``FLEET_AUTOWORKER=1`` plus the run's
    item/id), so this is CARRIED provenance rather than something a later reader has to infer from
    wording or timing. The same instinct as the fleet's ``via=responder`` marker, which exists
    because an escalation that hides its origin can loop the fleet.
    """
    e = env if env is not None else os.environ
    unattended = str(e.get("FLEET_AUTOWORKER") or "").strip() not in ("", "0", "false", "False")
    out = {"authored_by": "unattended" if unattended else "attended"}
    if unattended:
        task = str(e.get("FLEET_RUN_ITEM") or e.get("FLEET_RUN_ID") or "").strip()
        if task:
            out["authored_task"] = task[:80]
    return out


def subject_key(cwd: str | os.PathLike | None) -> str:
    """The scoped identity string, for callers that only need the label."""
    return resolve_subject(cwd).scoped_key


def same_subject(a: str | os.PathLike | None, b: str | os.PathLike | None) -> bool:
    """Whether two working directories are about the same thing.

    Two UNRESOLVED subjects are never equal even when their fallback keys match: without a remote we
    cannot prove two directories are one project, and a false match leaks notes between them.
    """
    sa, sb = resolve_subject(a), resolve_subject(b)
    if not (sa.resolved and sb.resolved):
        return False
    return sa.scoped_key == sb.scoped_key
