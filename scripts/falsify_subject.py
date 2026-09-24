"""Falsification harness: break each mechanism, prove the suite NOTICES.

A green suite proves nothing on its own. A suite made mostly of negative assertions passes on a
build where the code path is never reached at all -- so the number that matters is how many checks
go RED when a mechanism is deliberately disabled. Anything that survives its own removal was
pinning nothing.

Run:  .venv/Scripts/python.exe scripts/falsify_subject.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: (label, file, exact text to replace, replacement) -- each disables ONE mechanism.
MUTATIONS = [
    ("worktree commondir hop (a worktree stops finding its repo's config)",
     "claudemem/subject.py",
     '        if git.is_dir():\n            return git / "config"\n        text = git.read_text(encoding="utf-8", errors="replace")',
     '        return git / "config"\n        text = git.read_text(encoding="utf-8", errors="replace")'),

    ("remote normalization order (a trailing slash keeps .git)",
     "claudemem/subject.py",
     '    u = u.strip("/")\n    u = re.sub(r"\\.git$", "", u)\n    u = u.strip("/")',
     '    u = re.sub(r"\\.git$", "", u)\n    u = u.strip("/")'),

    ("subject label widening (project notes match only the cwd leaf again)",
     "claudemem/lifecycle.py",
     "        labels = {str(label).casefold() for label in (project_labels or set()) if label}",
     "        labels = set()"),

    ("carried provenance (an unattended note claims to be attended)",
     "claudemem/subject.py",
     '    out = {"authored_by": "unattended" if unattended else "attended"}',
     '    out = {"authored_by": "attended"}'),

    ("partiality notice (an incomplete recall goes back to silence)",
     "claudemem/recall_format.py",
     '    reasons = [str(r).strip() for r in (notice or []) if str(r).strip()]',
     '    reasons = []'),
]


def run_suite() -> tuple[int, int, set[str]]:
    proc = subprocess.run([sys.executable, "-m", "claudemem.selftest"],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    out = proc.stdout
    failed = set(re.findall(r"\[FAIL\]\s+\d+\.\s+(.+?)\s*(?:\(|$)", out, re.M))
    m = re.search(r"PASS=(\d+)\s+FAIL=(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else (0, -1), failed  # type: ignore[return-value]


def main() -> int:
    print("Falsification: break one mechanism at a time, count what the suite notices.\n")
    (base_pass, base_fail), base_failed = run_suite()
    print(f"BASELINE: PASS={base_pass} FAIL={base_fail}")
    if base_fail != 0:
        print("  baseline is not green; falsification numbers would be meaningless.")
        return 1

    total_detected = 0
    for label, relpath, old, new in MUTATIONS:
        path = ROOT / relpath
        original = path.read_text(encoding="utf-8")
        if old not in original:
            print(f"\n[SKIP] {label}\n  anchor not found in {relpath} — mutation not applied")
            continue
        path.write_text(original.replace(old, new, 1), encoding="utf-8")
        try:
            (_p, f), failed = run_suite()
        finally:
            path.write_text(original, encoding="utf-8")   # always restore
        status = "DETECTED" if f > 0 else "NOT DETECTED"
        if f > 0:
            total_detected += 1
        print(f"\n[{status}] {label}")
        print(f"  tests that went RED: {f}")
        for name in sorted(failed):
            print(f"    - {name}")
        if f == 0:
            print("    !! nothing failed — this mechanism is pinned by no test")

    applied = sum(1 for _l, r, o, _n in MUTATIONS if o in (ROOT / r).read_text(encoding="utf-8"))
    print(f"\nSUMMARY: {total_detected}/{applied} disabled mechanisms were caught by the suite.")
    return 0 if total_detected == applied else 2


if __name__ == "__main__":
    sys.exit(main())
