from __future__ import annotations

import json
import io
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import agent_metrics


class AgentMetricsTest(unittest.TestCase):
    def test_parse_codex_rollout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.jsonl"
            rows = [
                {"type": "session_meta", "payload": {"cwd": "/repo"}},
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "last_token_usage": {"total_tokens": 50_000},
                            "total_token_usage": {"total_tokens": 800_000},
                            "model_context_window": 200_000,
                            "rate_limits": {
                                "primary": {"used_percent": 25, "window_minutes": 300}
                            },
                        },
                    },
                },
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            metrics = agent_metrics.parse_rollout(path)
        self.assertEqual(
            metrics,
            agent_metrics.Metrics(
                50_000,
                200_000,
                800_000,
                agent_metrics.LimitWindow("5h", 25),
            ),
        )

    def test_parse_traex_rollout_with_computed_total(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.jsonl"
            row = {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "last_token_usage": {"input_tokens": 90, "output_tokens": 10},
                        "total_token_usage": {"input_tokens": 900, "output_tokens": 100},
                        "model_context_window": 1_000,
                    },
                },
            }
            path.write_text(json.dumps(row) + "\n")
            metrics = agent_metrics.parse_rollout(path)
        self.assertEqual(metrics, agent_metrics.Metrics(100, 1_000, 1_000))

    def test_claude_context_excludes_output_and_session_sums_all_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.jsonl"
            rows = [
                {
                    "type": "assistant",
                    "message": {"usage": {"input_tokens": 10, "output_tokens": 2}},
                },
                {
                    "type": "assistant",
                    "message": {
                        "usage": {
                            "input_tokens": 3,
                            "cache_read_input_tokens": 100,
                            "cache_creation_input_tokens": 7,
                            "output_tokens": 5,
                        }
                    },
                },
                {
                    "type": "assistant",
                    "isSidechain": True,
                    "message": {"usage": {"input_tokens": 999}},
                },
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            metrics = agent_metrics.parse_claude_transcript(path)
        self.assertEqual(metrics, agent_metrics.Metrics(110, None, 127))

    def test_parse_claude_statusline_uses_exact_window(self) -> None:
        parsed = agent_metrics.parse_claude_statusline(
            {
                "session_id": "session-1",
                "context_window": {
                    "current_usage": {
                        "input_tokens": 2,
                        "cache_read_input_tokens": 400,
                        "cache_creation_input_tokens": 8,
                        "output_tokens": 99,
                    },
                    "total_input_tokens": 1_000,
                    "total_output_tokens": 250,
                    "context_window_size": 1_000_000,
                },
                "rate_limits": {"five_hour": {"used_percentage": 40}},
            }
        )
        self.assertEqual(
            parsed,
            (
                "session-1",
                agent_metrics.Metrics(
                    410,
                    1_000_000,
                    1_250,
                    agent_metrics.LimitWindow("5h", 40),
                ),
            ),
        )

    def test_format_tokens(self) -> None:
        tokens = agent_metrics.format_tokens(
            agent_metrics.Metrics(
                50_000,
                200_000,
                1_250_000,
                agent_metrics.LimitWindow("5h", 25),
            )
        )
        self.assertEqual(tokens["context"], "25% · 50k/200k")
        self.assertEqual(tokens["usage"], "Σ 1.2m")
        self.assertEqual(tokens["limit"], "5h 75% left")

    def test_traex_state_database_resolves_latest_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            rollout = home / "cli/sessions/rollout.jsonl"
            rollout.parent.mkdir(parents=True)
            rollout.write_text("{}\n")
            database = home / "cli/state_5.sqlite"
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "CREATE TABLE threads (rollout_path TEXT, cwd TEXT, "
                    "updated_at INTEGER, updated_at_ms INTEGER)"
                )
                connection.execute(
                    "INSERT INTO threads VALUES (?, ?, ?, ?)",
                    (str(rollout), "/repo", 1, 1000),
                )
            with mock.patch.dict(os.environ, {"TRAE_HOME": str(home)}):
                found = agent_metrics.resolve_traex_rollout(None, "/repo")
        self.assertEqual(found, rollout)

    @mock.patch("agent_metrics.subprocess.run")
    def test_report_metadata_places_pane_before_options(self, run: mock.Mock) -> None:
        run.return_value.returncode = 0
        self.assertTrue(
            agent_metrics.report_tokens(
                "w1:p2", "codex", {"context": "25%", "limit": None}
            )
        )
        command = run.call_args.args[0]
        self.assertEqual(command[:5], ["herdr", "pane", "report-metadata", "w1:p2", "--source"])
        self.assertIn("context=25%", command)
        self.assertIn("--clear-token", command)

    def test_claude_statusline_preserves_stdin_for_existing_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            received = root / "received.json"
            payload = json.dumps(
                {
                    "session_id": "session-1",
                    "workspace": {"current_dir": "/private/repo"},
                    "context_window": {
                        "current_usage": {"input_tokens": 10},
                        "total_input_tokens": 20,
                        "total_output_tokens": 5,
                        "context_window_size": 200_000,
                    },
                }
            )
            passthrough = [
                sys.executable,
                "-c",
                "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())",
                str(received),
            ]
            with (
                mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(root / "cache")}, clear=False),
                mock.patch("sys.stdin", io.StringIO(payload)),
            ):
                result = agent_metrics.run_claude_statusline(passthrough)
            self.assertEqual(result, 0)
            self.assertEqual(received.read_text(), payload)
            cached = json.loads(
                (root / "cache/herdr-agent-metrics/claude/session-1.json").read_text()
            )
            self.assertNotIn("workspace", cached)


if __name__ == "__main__":
    unittest.main()
