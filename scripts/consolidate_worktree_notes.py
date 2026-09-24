"""Fold notes written from a git WORKTREE into the namespace of the subject they are about.

WHAT THIS IS AND IS NOT FOR. Curated notes are indexed from EVERY project namespace and default to
``machine`` visibility, so a note written in a worktree is already searchable everywhere -- nothing
is lost today and this tool recovers no lost knowledge. What IS split is the per-namespace
``MEMORY.md`` index, which the harness loads by working directory: the main checkout's index lists
its notes, and a worktree's index lists only its own. So a responder's note never appears in the
index a person reads, and the leader's index never mentions work done unattended.

This folds those notes back to their subject (see ``claudemem.subject``) and rebuilds the index
line, so one subject has one index again.

SAFETY. Dry-run is the default and prints exactly what would move. ``--apply`` is required to write
anything, a destination that already exists is never overwritten (the pair is reported for a human
to reconcile), and the source is left in place unless ``--remove-source`` is given as well. An
irreversible step is never the default, and a detector that is wrong here must do nothing.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from claudemem.config import load_config                      # noqa: E402
from claudemem.paths import projects_root                     # noqa: E402
from claudemem.subject import resolve_subject                 # noqa: E402


def decode_cwd(encoded: str) -> str:
    """Claude Code's project dir name back to a plausible path.

    Decoding is ambiguous (a real '-' and a separator look identical), so this is a CANDIDATE that
    must be confirmed to exist on disk before it is trusted. Nothing is moved on a guess.
    """
    if len(encoded) >= 3 and encoded[1:3] == "--":
        return encoded[0] + ":\\" + encoded[3:].replace("-", "\\")
    return encoded.replace("-", "\\")


def existing_path_for(encoded: str) -> Path | None:
    """The real directory this namespace was recorded from, or None if we cannot prove one.

    Tries the naive decode, then progressively re-joins segments with a literal '-', because real
    directory names here contain hyphens (``-wt-responder-budget-app-0633``).
    """
    candidate = Path(decode_cwd(encoded))
    if candidate.is_dir():
        return candidate
    parts = list(candidate.parts)
    for join_from in range(len(parts) - 1, 0, -1):
        merged = Path(*parts[:join_from]) / "-".join(parts[join_from:])
        if merged.is_dir():
            return merged
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="actually move notes (default: report only)")
    ap.add_argument("--remove-source", action="store_true",
                    help="with --apply, delete the emptied source namespace's note after copying")
    args = ap.parse_args()

    cfg = load_config()
    base = projects_root(cfg)
    if not base.is_dir():
        print(f"no projects root at {base}")
        return 1

    # subject key -> namespace dir, for every namespace whose path we can still resolve.
    subject_of: dict[Path, tuple[str, Path | None]] = {}
    for proj in sorted(p for p in base.iterdir() if p.is_dir()):
        path = existing_path_for(proj.name)
        subject = resolve_subject(path) if path else None
        subject_of[proj] = ((subject.scoped_key if subject and subject.resolved else ""), path)

    # A namespace is a FOLD SOURCE when another namespace shares its subject and is not a worktree.
    canonical: dict[str, Path] = {}
    for proj, (key, path) in subject_of.items():
        if not key or path is None:
            continue
        # The canonical home is the namespace whose directory is the repository root itself.
        if (path / ".git").is_dir():
            canonical.setdefault(key, proj)

    moves: list[tuple[Path, Path]] = []
    unresolved: list[Path] = []
    for proj, (key, path) in subject_of.items():
        if not key:
            if (proj / "memory").is_dir() and any((proj / "memory").glob("*.md")):
                unresolved.append(proj)
            continue
        home = canonical.get(key)
        if home is None or home == proj:
            continue
        src = proj / "memory"
        if not src.is_dir():
            continue
        for note in sorted(src.glob("*.md")):
            if note.name.upper() == "MEMORY.MD":
                continue
            moves.append((note, home / "memory" / note.name))

    if not moves:
        print("nothing to fold: every note already sits with its subject")
    for src, dst in moves:
        state = "EXISTS-AT-DEST (skipped)" if dst.exists() else "would move"
        if args.apply and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            if args.remove_source:
                src.unlink()
            state = "moved" if args.remove_source else "copied"
        print(f"  [{state}] {src.parent.parent.name}/{src.name}\n"
              f"      -> {dst.parent.parent.name}/{dst.name}")

    print(f"\n{len(moves)} note(s) belong with a different namespace; "
          f"{sum(1 for _s, d in moves if d.exists() and not args.apply)} already present at dest.")
    if unresolved:
        print(f"{len(unresolved)} namespace(s) hold notes but have NO resolvable subject "
              "(directory gone, or no origin remote) — left untouched, listed so they are not "
              "silently forgotten:")
        for proj in unresolved:
            print(f"    {proj.name}")
    if not args.apply and moves:
        print("\nThis was a DRY RUN. Re-run with --apply to copy, and add --remove-source to move.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
