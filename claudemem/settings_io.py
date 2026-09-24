"""Safe read-modify-write for a client's hook settings file (Claude settings.json, Codex hooks.json).

These files belong to the person and to every other tool that registers hooks there (the fleet
gate, a currency guard, anything). The installer used to read them as strict UTF-8 and treat any
parse failure as an EMPTY document -- so a settings.json that PowerShell had saved with a byte
order mark parsed as {}, and the write that followed kept only claude-memory's hooks and dropped
everyone else's (a shared lesson: "install-hooks drops foreign SessionEnd
hooks").

Four rules, each closing one way that happened or could:

1. Read with ``utf-8-sig`` (a BOM is legal and common here).
2. FAIL CLOSED: a file that exists and does not parse as a JSON object is never written. The
   install aborts and says why; a person fixes the file. Absent file = empty document is fine.
3. Write atomically (temp file + os.replace), after a byte-for-byte backup.
4. Prove it: re-read what was written and assert every hook entry that was not ours before the
   write is still present, unchanged. If not, restore the backup and abort loudly.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path


class SettingsRefused(SystemExit):
    """The install refused to touch the file. Raised as SystemExit so the CLI prints and stops."""


def load(path: Path, *, default: dict | None = None) -> dict:
    if not path.exists():
        return dict(default or {})
    raw = path.read_bytes()
    if not raw.strip():
        return dict(default or {})
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise SettingsRefused(
            f"REFUSING to write {path}: it exists but is not valid JSON ({exc}). Writing now would "
            f"replace every hook and setting in it. Fix the file (or restore {path.name}.bak), "
            f"then re-run.") from exc
    if not isinstance(data, dict):
        raise SettingsRefused(f"REFUSING to write {path}: its top level is "
                              f"{type(data).__name__}, not a JSON object.")
    return data


def _foreign(data: dict, is_ours: Callable[[dict], bool]) -> list[tuple[str, str]]:
    """Every hook entry that is not ours, as (event, canonical JSON) -- the invariant to keep."""
    out = []
    hooks = data.get("hooks") or {}
    if not isinstance(hooks, dict):
        return out
    for event, entries in hooks.items():
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and not is_ours(entry):
                out.append((str(event), json.dumps(entry, sort_keys=True)))
    return sorted(out)


def save(path: Path, data: dict, *, before: dict, is_ours: Callable[[dict], bool],
         trailing_newline: bool = False) -> None:
    """Atomically write ``data``; verify no foreign hook entry was lost; restore on failure."""
    want = _foreign(before, is_ours)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + ".bak") if path.suffix == "" else path.with_suffix(
        path.suffix + ".bak")
    had_file = path.exists()
    if had_file:
        shutil.copy2(path, backup)
    body = json.dumps(data, indent=2) + ("\n" if trailing_newline else "")
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    try:
        got = _foreign(load(path), is_ours)
    except SystemExit:
        got = None
    missing = [e for e in want if got is None or e not in got]
    if missing:
        if had_file:
            shutil.copy2(backup, path)
        else:
            path.unlink(missing_ok=True)
        events = sorted({event for event, _ in missing})
        raise SettingsRefused(
            f"ABORTED: writing {path} would have lost {len(missing)} hook entr"
            f"{'y' if len(missing) == 1 else 'ies'} that are not claude-memory's "
            f"(events: {', '.join(events)}). The original file was restored from {backup.name}.")
