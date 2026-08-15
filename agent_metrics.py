#!/usr/bin/env python3
"""Report lightweight Claude, Codex, and TraeX usage metrics to Herdr."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence


PLUGIN_ID = "herdr-agent-metrics"
SOURCE = "herdr-agent-metrics"
SUPPORTED_AGENTS = {"claude", "codex", "traex"}
SETTLED_STATES = {"idle", "done", "blocked", "unknown"}
TAIL_BYTES = 512 * 1024
BRIDGE_MARKER = "HERDR_AGENT_METRICS_CLAUDE_BRIDGE_V1"
INTEGRATION_STATE_VERSION = 1

# Shared per-pane sidecar contract with the herdr-traex plugin. TraeX panes
# carry no session identity in Herdr's pane API, so herdr-traex records the
# exact rollout it saw in each hook payload under this cache directory, keyed by
# Herdr pane id. Reading it here matches a pane to its own rollout instead of
# guessing the newest thread in the working directory (which would collapse
# several TraeX panes in one directory onto a single rollout).
TRAEX_SIDECAR_SUBDIR = "traex-pane"
# Which session the numbers currently shown on each pane came from, so a new
# session can be detected without re-parsing a rollout on every status change.
PUBLISHED_SESSION_SUBDIR = "published-session"
EMPTY_TOKENS: dict[str, str | None] = {"context": None, "usage": None, "limit": None}


class IntegrationError(RuntimeError):
    """A safe Claude integration precondition failed."""


@dataclass(frozen=True)
class LimitWindow:
    label: str
    used_percent: float


@dataclass(frozen=True)
class Metrics:
    context_tokens: int
    context_window: int | None
    session_tokens: int
    limit: LimitWindow | None = None


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def integer(value: Any) -> int | None:
    result = number(value)
    return int(result) if result is not None else None


def token_total(value: Any) -> int:
    if not isinstance(value, Mapping):
        return 0
    direct = integer(value.get("total_tokens"))
    if direct is not None:
        return direct
    fields = (
        "input_tokens",
        "cache_creation_input_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
    )
    return sum(integer(value.get(field)) or 0 for field in fields)


def compact_count(value: int) -> str:
    if value >= 1_000_000:
        rendered = f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{rendered}m"
    if value >= 1_000:
        rendered = f"{value / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{rendered}k"
    return str(value)


def format_tokens(metrics: Metrics) -> dict[str, str | None]:
    if metrics.context_window and metrics.context_window > 0:
        percent = min(999, round(metrics.context_tokens * 100 / metrics.context_window))
        context = (
            f"{percent}% · {compact_count(metrics.context_tokens)}/"
            f"{compact_count(metrics.context_window)}"
        )
    else:
        context = compact_count(metrics.context_tokens)
    limit = None
    if metrics.limit is not None:
        remaining = max(0, min(100, round(100 - metrics.limit.used_percent)))
        limit = f"{metrics.limit.label} {remaining}% left"
    return {
        "context": context,
        "usage": f"Σ {compact_count(metrics.session_tokens)}",
        "limit": limit,
    }


def json_object(line: str) -> dict[str, Any] | None:
    try:
        value = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def tail_lines(path: Path, size: int = TAIL_BYTES) -> list[str]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            handle.seek(max(0, end - size))
            data = handle.read()
    except OSError:
        return []
    if end > size:
        data = data.split(b"\n", 1)[-1]
    return data.decode("utf-8", errors="ignore").splitlines()


def limit_label(window: Mapping[str, Any]) -> str:
    minutes = integer(window.get("window_minutes"))
    if minutes == 300:
        return "5h"
    if minutes == 10_080:
        return "7d"
    if minutes and minutes % 1_440 == 0:
        return f"{minutes // 1_440}d"
    if minutes and minutes % 60 == 0:
        return f"{minutes // 60}h"
    return "limit"


def codex_limit(raw: Any) -> LimitWindow | None:
    if not isinstance(raw, Mapping):
        return None
    candidates = []
    for name in ("primary", "secondary"):
        item = raw.get(name)
        if not isinstance(item, Mapping):
            continue
        used = number(item.get("used_percent"))
        if used is not None:
            candidates.append((integer(item.get("window_minutes")) or 10**9, item, used))
    if not candidates:
        return None
    _, item, used = min(candidates, key=lambda candidate: candidate[0])
    return LimitWindow(limit_label(item), used)


def parse_rollout(path: Path) -> Metrics | None:
    latest: Metrics | None = None
    latest_limit: LimitWindow | None = None
    for line in tail_lines(path):
        row = json_object(line)
        if not row or row.get("type") != "event_msg":
            continue
        payload = row.get("payload")
        if not isinstance(payload, Mapping) or payload.get("type") != "token_count":
            continue
        info = payload.get("info")
        if not isinstance(info, Mapping):
            continue
        rate_limits = info.get("rate_limits") or payload.get("rate_limits")
        found_limit = codex_limit(rate_limits)
        if found_limit is not None:
            latest_limit = found_limit
        context = token_total(info.get("last_token_usage"))
        if context <= 0:
            continue
        window = integer(info.get("model_context_window"))
        session = token_total(info.get("total_token_usage")) or context
        latest = Metrics(context, window, session, latest_limit)
    if latest is not None and latest.limit is None and latest_limit is not None:
        return Metrics(
            latest.context_tokens,
            latest.context_window,
            latest.session_tokens,
            latest_limit,
        )
    return latest


def first_json_rows(path: Path, count: int = 8) -> Iterable[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for _ in range(count):
                line = handle.readline()
                if not line:
                    return
                row = json_object(line)
                if row:
                    yield row
    except OSError:
        return


def rollout_identity(path: Path) -> tuple[str | None, set[str]]:
    """This rollout's recorded cwd and the ids it answers to, in one read."""
    for row in first_json_rows(path):
        if row.get("type") != "session_meta":
            continue
        payload = row.get("payload")
        if not isinstance(payload, Mapping):
            continue
        cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else None
        ids = {
            str(payload[key])
            for key in ("id", "session_id")
            if isinstance(payload.get(key), str)
        }
        return cwd, ids
    return None, set()


def rollout_cwd(path: Path) -> str | None:
    return rollout_identity(path)[0]


def recent_files(root: Path, pattern: str, limit: int = 250) -> list[Path]:
    try:
        files = [path for path in root.glob(pattern) if path.is_file()]
    except OSError:
        return []
    files.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    return files[:limit]


def resolve_rollout(
    root: Path,
    session: Mapping[str, Any] | None,
    cwd: str,
    claimed: frozenset[str] = frozenset(),
) -> Path | None:
    kind = session.get("kind") if isinstance(session, Mapping) else None
    value = session.get("value") if isinstance(session, Mapping) else None
    if kind == "path" and isinstance(value, str):
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return candidate
    files = recent_files(root, "**/rollout-*.jsonl")
    if isinstance(value, str) and value:
        for path in files:
            if path.name.endswith(f"{value}.jsonl"):
                return path
        for path in files:
            for row in first_json_rows(path):
                payload = row.get("payload")
                if row.get("type") == "session_meta" and isinstance(payload, Mapping):
                    if value in {payload.get("id"), payload.get("session_id")}:
                        return path
    normalized_cwd = os.path.realpath(cwd) if cwd else ""
    if normalized_cwd:
        for path in files:
            # Only the cwd guess is filtered. An id above is authoritative.
            #
            # Several panes routinely share one repo, and this branch picks the
            # most recently written rollout in it. A pane Herdr has not tagged
            # yet -- a brand-new one -- therefore adopts whichever neighbour is
            # busiest and republishes its totals as its own. Skipping sessions
            # another pane already reports leaves the new pane blank for a
            # moment instead, which is the honest answer.
            found, ids = rollout_identity(path)
            # Filename first because it is free, then the recorded ids from the
            # same read -- a filename is not guaranteed to embed the session id,
            # which is why the exact-id lookup above also checks both.
            if ids & claimed or any(
                path.name.endswith(f"{value}.jsonl") for value in claimed
            ):
                continue
            if found and os.path.realpath(found) == normalized_cwd:
                return path
    return None


def list_panes() -> list[dict[str, Any]]:
    try:
        completed = subprocess.run(
            ["herdr", "pane", "list"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    value = json_object(completed.stdout)
    result = value.get("result") if value else None
    panes = result.get("panes") if isinstance(result, Mapping) else None
    if not isinstance(panes, list):
        return []
    return [dict(pane) for pane in panes if isinstance(pane, Mapping)]


def claimed_sessions(pane_id: str) -> frozenset[str]:
    """Session ids other panes are already reporting on."""
    claimed = set()
    for pane in list_panes():
        if pane.get("pane_id") == pane_id:
            continue
        value = pane_session_value(pane)
        if value:
            claimed.add(value)
    return frozenset(claimed)


def cache_root() -> Path:
    configured = os.environ.get("XDG_CACHE_HOME")
    base = Path(configured).expanduser() if configured else Path.home() / ".cache"
    return base / PLUGIN_ID


def traex_sidecar_dir() -> Path:
    return cache_root() / TRAEX_SIDECAR_SUBDIR


def sanitize_pane_id(pane_id: str) -> str:
    """Pane ids contain ':', which is not portable in a filename stem."""
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in pane_id)


def traex_sidecar_key(pane_id: str) -> str:
    """Mirror herdr-traex's pane-id sanitization for the sidecar filename stem."""
    return sanitize_pane_id(pane_id)


def traex_sidecar_rollout(pane_id: str) -> Path | None:
    if not pane_id:
        return None
    path = traex_sidecar_dir() / f"{traex_sidecar_key(pane_id)}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    transcript = raw.get("transcript_path")
    if not isinstance(transcript, str) or not transcript:
        return None
    candidate = Path(transcript).expanduser()
    return candidate if candidate.is_file() else None


def resolve_traex_rollout(
    session: Mapping[str, Any] | None, cwd: str, pane_id: str = ""
) -> Path | None:
    sidecar = traex_sidecar_rollout(pane_id)
    if sidecar is not None:
        return sidecar
    home = Path(os.environ.get("TRAE_HOME", Path.home() / ".trae")).expanduser()
    root = home / "cli" / "sessions"
    direct = resolve_rollout(root, session, cwd)
    if isinstance(session, Mapping) and session.get("value"):
        return direct
    database = home / "cli" / "state_5.sqlite"
    if database.is_file() and cwd:
        normalized_cwd = os.path.realpath(cwd)
        try:
            with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=0.2) as connection:
                rows = connection.execute(
                    "SELECT cwd, rollout_path FROM threads "
                    "ORDER BY COALESCE(updated_at_ms, updated_at * 1000) DESC LIMIT 250"
                ).fetchall()
            for thread_cwd, rollout_path in rows:
                if not isinstance(thread_cwd, str) or not isinstance(rollout_path, str):
                    continue
                # Match on the resolved path so a symlinked home (Herdr may
                # report /home/... while TraeX recorded /data00/home/...) still
                # lines up. Rows are newest-first, so the first hit wins.
                if os.path.realpath(thread_cwd) != normalized_cwd:
                    continue
                candidate = Path(rollout_path).expanduser()
                if candidate.is_file():
                    return candidate
        except (OSError, sqlite3.Error):
            pass
    return direct


def claude_projects_root() -> Path:
    configured = os.environ.get("CLAUDE_PROJECTS_ROOT")
    return Path(configured).expanduser() if configured else Path.home() / ".claude" / "projects"


def claude_row_cwd(row: Mapping[str, Any]) -> str | None:
    cwd = row.get("cwd")
    if isinstance(cwd, str) and cwd:
        return cwd
    return None


def resolve_claude_transcript(session: Mapping[str, Any] | None, cwd: str) -> Path | None:
    root = claude_projects_root()
    kind = session.get("kind") if isinstance(session, Mapping) else None
    value = session.get("value") if isinstance(session, Mapping) else None
    if kind == "path" and isinstance(value, str):
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return candidate
    files = recent_files(root, "**/*.jsonl", 150)
    if isinstance(value, str) and value:
        for path in files:
            if path.name == f"{value}.jsonl":
                return path
    normalized_cwd = os.path.realpath(cwd) if cwd else ""
    if normalized_cwd:
        for path in files:
            for row in first_json_rows(path, 20):
                found = claude_row_cwd(row)
                if found and os.path.realpath(found) == normalized_cwd:
                    return path
    return None


def claude_usage(usage: Any) -> tuple[int, int]:
    if not isinstance(usage, Mapping):
        return 0, 0
    input_tokens = integer(usage.get("input_tokens")) or 0
    cache_read = integer(usage.get("cache_read_input_tokens")) or 0
    cache_creation = integer(usage.get("cache_creation_input_tokens")) or 0
    output = integer(usage.get("output_tokens")) or 0
    return input_tokens + cache_read + cache_creation, input_tokens + cache_read + cache_creation + output


def parse_claude_transcript(path: Path) -> Metrics | None:
    latest_context = 0
    session_tokens = 0
    try:
        handle = path.open(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    with handle:
        for line in handle:
            row = json_object(line)
            if not row or row.get("type") != "assistant" or row.get("isSidechain") is True:
                continue
            message = row.get("message")
            if not isinstance(message, Mapping):
                continue
            context, total = claude_usage(message.get("usage"))
            if total <= 0:
                continue
            latest_context = context
            session_tokens += total
    if latest_context <= 0:
        return None
    return Metrics(latest_context, None, session_tokens)


def claude_cache_dir() -> Path:
    return cache_root() / "claude"


def published_session_path(pane_id: str) -> Path:
    return cache_root() / PUBLISHED_SESSION_SUBDIR / f"{sanitize_pane_id(pane_id)}.json"


def load_published_session(pane_id: str) -> str | None:
    """The session identity behind the numbers currently on this pane."""
    try:
        raw = json.loads(published_session_path(pane_id).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    value = raw.get("session")
    return value if isinstance(value, str) and value else None


def store_published_session(pane_id: str, session: str | None) -> None:
    path = published_session_path(pane_id)
    if session:
        atomic_json(path, {"session": session})
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def pane_session_value(pane: Mapping[str, Any]) -> str | None:
    session = pane.get("agent_session")
    if not isinstance(session, Mapping):
        return None
    value = session.get("value")
    return value if isinstance(value, str) and value else None


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write(path: Path, content: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def pretty_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def plugin_config_dir() -> Path:
    configured = os.environ.get("HERDR_AGENT_METRICS_CONFIG_DIR")
    if configured:
        return Path(configured).expanduser()
    try:
        completed = subprocess.run(
            ["herdr", "plugin", "config-dir", PLUGIN_ID],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        completed = None
    if completed is not None and completed.returncode == 0 and completed.stdout.strip():
        return Path(completed.stdout.strip()).expanduser()
    configured_home = os.environ.get("XDG_CONFIG_HOME")
    base = Path(configured_home).expanduser() if configured_home else Path.home() / ".config"
    return base / "herdr" / "plugins" / "config" / PLUGIN_ID


def claude_settings_path() -> Path:
    explicit = os.environ.get("HERDR_AGENT_METRICS_CLAUDE_SETTINGS")
    if explicit:
        return Path(explicit).expanduser()
    configured = os.environ.get("CLAUDE_CONFIG_DIR")
    root = Path(configured).expanduser() if configured else Path.home() / ".claude"
    return root / "settings.json"


def claude_bridge_path() -> Path:
    return plugin_config_dir() / "claude-statusline.py"


def claude_integration_state_path() -> Path:
    return plugin_config_dir() / "claude-integration.json"


def load_json_document(path: Path, missing: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return dict(missing or {})
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise IntegrationError(f"invalid JSON at {path}: {error}") from error
    except OSError as error:
        raise IntegrationError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise IntegrationError(f"expected a JSON object at {path}")
    return value


def backup_file(path: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = path.with_name(f"{path.name}.{PLUGIN_ID}.bak.{timestamp}")
    try:
        shutil.copy2(path, backup)
    except OSError as error:
        raise IntegrationError(f"cannot back up {path}: {error}") from error
    return backup


def install_claude_bridge(destination: Path) -> bool:
    source = Path(__file__).resolve()
    try:
        content = source.read_bytes()
    except OSError as error:
        raise IntegrationError(f"cannot read plugin bridge source: {error}") from error
    if BRIDGE_MARKER.encode() not in content:
        raise IntegrationError("plugin source is missing its Claude bridge marker")
    if destination.exists():
        try:
            existing = destination.read_bytes()
        except OSError as error:
            raise IntegrationError(f"cannot read existing bridge {destination}: {error}") from error
        if existing == content:
            return False
        if BRIDGE_MARKER.encode() not in existing:
            raise IntegrationError(f"refusing to overwrite unmanaged bridge: {destination}")
    atomic_write(destination, content, 0o700)
    return True


def existing_statusline_command(status_line: Any) -> str | None:
    if status_line is None:
        return None
    if not isinstance(status_line, Mapping):
        raise IntegrationError("Claude statusLine must be a JSON object")
    if status_line.get("type") != "command":
        raise IntegrationError("Claude statusLine is present but is not a command")
    command = status_line.get("command")
    if not isinstance(command, str) or not command.strip():
        raise IntegrationError("Claude statusLine.command must be a non-empty string")
    if PLUGIN_ID in command and "claude-statusline" in command:
        raise IntegrationError(
            "Claude statusLine already references Agent Metrics but no managed state was found"
        )
    return command


def managed_claude_statusline(bridge: Path, existing_command: str | None) -> dict[str, str]:
    command = f"python3 {shlex.quote(str(bridge))} claude-statusline"
    if existing_command:
        command += f" -- sh -c {shlex.quote(existing_command)}"
    return {"type": "command", "command": command}


def load_integration_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    state = load_json_document(path)
    if state.get("version") != INTEGRATION_STATE_VERSION:
        raise IntegrationError(f"unsupported Claude integration state at {path}")
    if not isinstance(state.get("managed_status_line"), dict):
        raise IntegrationError(f"invalid Claude integration state at {path}")
    return state


def setup_claude() -> int:
    settings = claude_settings_path()
    bridge = claude_bridge_path()
    state_path = claude_integration_state_path()
    document = load_json_document(settings)
    state = load_integration_state(state_path)

    if state is not None:
        if str(settings) != state.get("settings_path"):
            raise IntegrationError(
                f"managed state belongs to a different settings file: {state.get('settings_path')}"
            )
        if document.get("statusLine") != state.get("managed_status_line"):
            raise IntegrationError(
                "Claude statusLine changed after setup; refusing to overwrite the user's newer value"
            )
        bridge_changed = install_claude_bridge(bridge)
        print("Claude Agent Metrics integration")
        print(f"  settings: {settings}")
        print(f"  bridge:   {bridge}")
        print("  configured: yes")
        print(f"  bridge updated: {'yes' if bridge_changed else 'no'}")
        return 0

    status_line_present = "statusLine" in document
    original_status_line = document.get("statusLine")
    original_command = existing_statusline_command(original_status_line)
    managed = managed_claude_statusline(bridge, original_command)
    try:
        previous_bridge = bridge.read_bytes() if bridge.exists() else None
        previous_bridge_mode = bridge.stat().st_mode & 0o777 if bridge.exists() else 0o700
    except OSError as error:
        raise IntegrationError(f"cannot inspect existing bridge {bridge}: {error}") from error
    bridge_changed = install_claude_bridge(bridge)
    state_document = {
        "version": INTEGRATION_STATE_VERSION,
        "settings_path": str(settings),
        "status_line_present": status_line_present,
        "original_status_line": original_status_line,
        "managed_status_line": managed,
    }
    updated = dict(document)
    updated["statusLine"] = managed
    mode = settings.stat().st_mode & 0o777 if settings.exists() else 0o600
    try:
        backup = backup_file(settings) if settings.exists() else None
        atomic_json(state_path, state_document)
        atomic_write(settings, pretty_json(updated), mode)
    except (IntegrationError, OSError) as error:
        state_path.unlink(missing_ok=True)
        if bridge_changed:
            if previous_bridge is None:
                bridge.unlink(missing_ok=True)
            else:
                atomic_write(bridge, previous_bridge, previous_bridge_mode)
        if isinstance(error, IntegrationError):
            raise
        raise IntegrationError(f"cannot update Claude settings: {error}") from error

    print("Claude Agent Metrics integration installed")
    print(f"  settings: {settings}")
    print(f"  bridge:   {bridge}")
    print(f"  preserved existing status line: {'yes' if original_command else 'not present'}")
    if backup:
        print(f"  backup:   {backup}")
    print("  running Claude processes were not stopped or restarted")
    return 0


def remove_claude_hook() -> int:
    state_path = claude_integration_state_path()
    state = load_integration_state(state_path)
    if state is None:
        print("Claude Agent Metrics integration is not configured")
        return 0
    settings_value = state.get("settings_path")
    if not isinstance(settings_value, str) or not settings_value:
        raise IntegrationError(f"invalid settings path in {state_path}")
    settings = Path(settings_value)
    document = load_json_document(settings)
    if document.get("statusLine") != state.get("managed_status_line"):
        raise IntegrationError(
            "Claude statusLine changed after setup; refusing to overwrite the user's newer value"
        )

    bridge = claude_bridge_path()
    if bridge.exists():
        try:
            content = bridge.read_bytes()
        except OSError as error:
            raise IntegrationError(f"cannot read managed bridge {bridge}: {error}") from error
        if BRIDGE_MARKER.encode() not in content:
            raise IntegrationError(f"refusing to remove unmanaged bridge: {bridge}")

    updated = dict(document)
    if state.get("status_line_present"):
        updated["statusLine"] = state.get("original_status_line")
    else:
        updated.pop("statusLine", None)
    backup = backup_file(settings) if settings.exists() else None
    mode = settings.stat().st_mode & 0o777 if settings.exists() else 0o600
    atomic_write(settings, pretty_json(updated), mode)

    if bridge.exists():
        bridge.unlink()
    state_path.unlink()

    print("Claude Agent Metrics integration removed")
    print(f"  restored settings: {settings}")
    print(f"  backup: {backup if backup else 'not needed'}")
    print("  bridge and managed state removed")
    return 0


def claude_integration_status() -> str:
    try:
        state = load_integration_state(claude_integration_state_path())
        if state is None:
            return "not configured"
        settings_value = state.get("settings_path")
        if not isinstance(settings_value, str):
            return "invalid managed state"
        document = load_json_document(Path(settings_value))
        bridge = claude_bridge_path()
        if document.get("statusLine") != state.get("managed_status_line"):
            return "settings changed after setup"
        if not bridge.is_file() or BRIDGE_MARKER.encode() not in bridge.read_bytes():
            return "managed bridge missing"
        return "configured"
    except (IntegrationError, OSError):
        return "invalid managed state"


def claude_limit(rate_limits: Any) -> LimitWindow | None:
    if not isinstance(rate_limits, Mapping):
        return None
    for key, label in (("five_hour", "5h"), ("seven_day", "7d")):
        item = rate_limits.get(key)
        if not isinstance(item, Mapping):
            continue
        used = number(item.get("used_percentage"))
        if used is not None:
            return LimitWindow(label, used)
    return None


def parse_claude_statusline(payload: Mapping[str, Any]) -> tuple[str, Metrics] | None:
    session_id = payload.get("session_id")
    context = payload.get("context_window")
    if not isinstance(session_id, str) or not session_id or not isinstance(context, Mapping):
        return None
    current = context.get("current_usage")
    context_tokens, _ = claude_usage(current)
    if context_tokens <= 0:
        context_tokens = integer(context.get("total_input_tokens")) or 0
    total_input = integer(context.get("total_input_tokens")) or context_tokens
    total_output = integer(context.get("total_output_tokens")) or 0
    window = integer(context.get("context_window_size"))
    if context_tokens <= 0:
        return None
    return session_id, Metrics(
        context_tokens,
        window,
        total_input + total_output,
        claude_limit(payload.get("rate_limits")),
    )


def cache_claude_metrics(session_id: str, metrics: Metrics) -> None:
    atomic_json(
        claude_cache_dir() / f"{session_id}.json",
        {
            "context_tokens": metrics.context_tokens,
            "context_window": metrics.context_window,
            "session_tokens": metrics.session_tokens,
            "limit": (
                {"label": metrics.limit.label, "used_percent": metrics.limit.used_percent}
                if metrics.limit else None
            ),
        },
    )


def load_claude_metrics(session_id: str) -> Metrics | None:
    path = claude_cache_dir() / f"{session_id}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    context = integer(raw.get("context_tokens"))
    session = integer(raw.get("session_tokens"))
    if context is None or session is None:
        return None
    limit_raw = raw.get("limit")
    limit = None
    if isinstance(limit_raw, Mapping):
        label = limit_raw.get("label")
        used = number(limit_raw.get("used_percent"))
        if isinstance(label, str) and used is not None:
            limit = LimitWindow(label, used)
    return Metrics(context, integer(raw.get("context_window")), session, limit)


def get_pane(pane_id: str) -> dict[str, Any] | None:
    try:
        completed = subprocess.run(
            ["herdr", "pane", "get", pane_id],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    value = json_object(completed.stdout)
    if not value:
        return None
    result = value.get("result")
    pane = result.get("pane") if isinstance(result, Mapping) else None
    return dict(pane) if isinstance(pane, Mapping) else None


def report_tokens(pane_id: str, agent: str, tokens: Mapping[str, str | None]) -> bool:
    command = [
        "herdr",
        "pane",
        "report-metadata",
        pane_id,
        "--source",
        SOURCE,
        "--agent",
        agent,
    ]
    for name, value in tokens.items():
        if value:
            command.extend(("--token", f"{name}={value}"))
        else:
            command.extend(("--clear-token", name))
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def resolve_metrics(agent: str, pane: Mapping[str, Any]) -> Metrics | None:
    cwd = pane.get("foreground_cwd") or pane.get("cwd") or ""
    cwd = cwd if isinstance(cwd, str) else ""
    session = pane.get("agent_session")
    session = session if isinstance(session, Mapping) else None
    pane_id = pane.get("pane_id")
    pane_id = pane_id if isinstance(pane_id, str) else ""
    if agent == "codex":
        home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser()
        # Only the cwd guess can collide, and only that path pays for the lookup.
        claimed = frozenset() if pane_session_value(pane) else claimed_sessions(pane_id)
        path = resolve_rollout(home / "sessions", session, cwd, claimed)
        return parse_rollout(path) if path else None
    if agent == "traex":
        path = resolve_traex_rollout(session, cwd, pane_id)
        return parse_rollout(path) if path else None
    if agent == "claude":
        transcript = resolve_claude_transcript(session, cwd)
        session_id = None
        if isinstance(session, Mapping) and session.get("kind") == "id":
            value = session.get("value")
            session_id = value if isinstance(value, str) else None
        if session_id is None and transcript is not None:
            session_id = transcript.stem
        if session_id:
            cached = load_claude_metrics(session_id)
            if cached is not None:
                return cached
        return parse_claude_transcript(transcript) if transcript else None
    return None


def refresh(pane_id: str | None, force: bool) -> int:
    pane_id = pane_id or os.environ.get("HERDR_PANE_ID", "").strip()
    if not pane_id:
        return 0
    pane = get_pane(pane_id)
    if pane is None:
        return 0
    agent = pane.get("agent")
    if not isinstance(agent, str) or agent not in SUPPORTED_AGENTS:
        # The agent exited. Herdr drops `agent` but keeps the tokens we last
        # published, so returning here leaves the sidebar advertising a finished
        # session's totals indefinitely -- and no later refresh can clear them,
        # because every one of them stops at this same check.
        if pane.get("tokens"):
            report_tokens(pane_id, agent if isinstance(agent, str) else "", EMPTY_TOKENS)
        store_published_session(pane_id, None)
        return 0

    session = pane_session_value(pane)
    # A new session invalidates the displayed numbers outright -- they describe a
    # different conversation. That outranks the settle gate below, which exists
    # only to avoid re-parsing a rollout on every status change mid-turn: after a
    # /clear the pane goes straight back to "working", so waiting for it to
    # settle can leave the previous session's totals up for a whole turn. On
    # Codex that reads as tens of millions of tokens, since its cumulative total
    # includes cached input.
    changed = session != load_published_session(pane_id)

    state = pane.get("agent_status")
    if not force and not changed and isinstance(state, str) and state not in SETTLED_STATES:
        return 0
    metrics = resolve_metrics(agent, pane)
    tokens = format_tokens(metrics) if metrics else dict(EMPTY_TOKENS)
    published = report_tokens(pane_id, agent, tokens)
    # Record only what actually reached the pane. Latching on a resolve that
    # failed, or on a report Herdr rejected, would make the next working refresh
    # treat the stale numbers as current and skip them.
    store_published_session(pane_id, session if metrics and published else None)
    return 0


def run_claude_statusline(command: Sequence[str]) -> int:
    raw = sys.stdin.read()
    payload = json_object(raw)
    parsed = parse_claude_statusline(payload) if payload else None
    if parsed is not None:
        session_id, metrics = parsed
        cache_claude_metrics(session_id, metrics)
        pane_id = os.environ.get("HERDR_PANE_ID", "").strip()
        if pane_id:
            report_tokens(pane_id, "claude", format_tokens(metrics))
    passthrough = list(command)
    if passthrough and passthrough[0] == "--":
        passthrough.pop(0)
    if not passthrough:
        return 0
    try:
        completed = subprocess.run(passthrough, input=raw, text=True, check=False)
    except OSError as error:
        print(f"Agent Metrics: cannot run existing status line: {error}", file=sys.stderr)
        return 0
    return completed.returncode


def show_setup() -> int:
    print("Agent Metrics")
    print("\nAdd these rows under [ui.sidebar.agents]:")
    print('rows = [')
    print('  ["state_icon", { token = "workspace", bold = true }],')
    print('  ["agent", "$usage"],')
    print('  ["$context", "$limit"],')
    print(']')
    print("\nEnable exact Claude context windows once on this computer:")
    print(f"herdr plugin action invoke setup-claude --plugin {PLUGIN_ID}")
    print("The action backs up settings and preserves the existing status line.")
    print("Remove it with:")
    print(f"herdr plugin action invoke remove-claude-hook --plugin {PLUGIN_ID}")
    print("No Herdr, Claude, Codex, or TraeX configuration was modified.")
    return 0


def show_status() -> int:
    print("Agent Metrics")
    print(f"  Claude transcripts: {claude_projects_root()}")
    print(f"  Claude status-line cache: {claude_cache_dir()}")
    print(f"  Claude exact context: {claude_integration_status()}")
    print(f"  Codex sessions: {Path(os.environ.get('CODEX_HOME', Path.home() / '.codex')).expanduser() / 'sessions'}")
    print(f"  TraeX home: {Path(os.environ.get('TRAE_HOME', Path.home() / '.trae')).expanduser()}")
    print("  supported agents: claude, codex, traex")
    return 0


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    refresh_parser = subparsers.add_parser("refresh")
    refresh_parser.add_argument("--pane-id")
    refresh_parser.add_argument("--force", action="store_true")
    statusline_parser = subparsers.add_parser("claude-statusline")
    statusline_parser.add_argument("passthrough", nargs=argparse.REMAINDER)
    subparsers.add_parser("setup")
    subparsers.add_parser("setup-claude")
    subparsers.add_parser("remove-claude-hook")
    subparsers.add_parser("status")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "refresh":
        return refresh(args.pane_id, args.force)
    if args.command == "claude-statusline":
        return run_claude_statusline(args.passthrough)
    if args.command == "setup":
        return show_setup()
    if args.command == "setup-claude":
        return setup_claude()
    if args.command == "remove-claude-hook":
        return remove_claude_hook()
    if args.command == "status":
        return show_status()
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except IntegrationError as error:
        print(f"Agent Metrics: {error}", file=sys.stderr)
        raise SystemExit(1) from error
