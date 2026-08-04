#!/usr/bin/env python3
"""Report lightweight Claude, Codex, and TraeX usage metrics to Herdr."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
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


def rollout_cwd(path: Path) -> str | None:
    for row in first_json_rows(path):
        if row.get("type") != "session_meta":
            continue
        payload = row.get("payload")
        if isinstance(payload, Mapping) and isinstance(payload.get("cwd"), str):
            return str(payload["cwd"])
    return None


def recent_files(root: Path, pattern: str, limit: int = 250) -> list[Path]:
    try:
        files = [path for path in root.glob(pattern) if path.is_file()]
    except OSError:
        return []
    files.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    return files[:limit]


def resolve_rollout(root: Path, session: Mapping[str, Any] | None, cwd: str) -> Path | None:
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
            found = rollout_cwd(path)
            if found and os.path.realpath(found) == normalized_cwd:
                return path
    return None


def resolve_traex_rollout(session: Mapping[str, Any] | None, cwd: str) -> Path | None:
    home = Path(os.environ.get("TRAE_HOME", Path.home() / ".trae")).expanduser()
    root = home / "cli" / "sessions"
    direct = resolve_rollout(root, session, cwd)
    if isinstance(session, Mapping) and session.get("value"):
        return direct
    database = home / "cli" / "state_5.sqlite"
    if database.is_file() and cwd:
        try:
            with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=0.2) as connection:
                row = connection.execute(
                    "SELECT rollout_path FROM threads WHERE cwd = ? "
                    "ORDER BY COALESCE(updated_at_ms, updated_at * 1000) DESC LIMIT 1",
                    (cwd,),
                ).fetchone()
            if row and isinstance(row[0], str):
                candidate = Path(row[0]).expanduser()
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
    configured = os.environ.get("XDG_CACHE_HOME")
    base = Path(configured).expanduser() if configured else Path.home() / ".cache"
    return base / PLUGIN_ID / "claude"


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
    if agent == "codex":
        home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser()
        path = resolve_rollout(home / "sessions", session, cwd)
        return parse_rollout(path) if path else None
    if agent == "traex":
        path = resolve_traex_rollout(session, cwd)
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
        return 0
    state = pane.get("agent_status")
    if not force and isinstance(state, str) and state not in SETTLED_STATES:
        return 0
    metrics = resolve_metrics(agent, pane)
    tokens = format_tokens(metrics) if metrics else {"context": None, "usage": None, "limit": None}
    report_tokens(pane_id, agent, tokens)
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
    script = Path(__file__).resolve()
    print("Agent Metrics")
    print("\nAdd these rows under [ui.sidebar.agents]:")
    print('rows = [')
    print('  ["state_icon", { token = "workspace", bold = true }],')
    print('  ["agent", "$usage"],')
    print('  ["$context", "$limit"],')
    print(']')
    print("\nClaude exact window support (optional):")
    print("Set Claude Code statusLine.command to a command shaped like:")
    print(f'python3 {script} claude-statusline -- <your-existing-statusline-command>')
    print("The existing command receives the original JSON unchanged.")
    print("No Herdr, Claude, Codex, or TraeX configuration was modified.")
    return 0


def show_status() -> int:
    print("Agent Metrics")
    print(f"  Claude transcripts: {claude_projects_root()}")
    print(f"  Claude status-line cache: {claude_cache_dir()}")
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
    if args.command == "status":
        return show_status()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
