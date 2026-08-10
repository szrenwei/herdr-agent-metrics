from __future__ import annotations

import json
import io
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import agent_metrics


class AgentMetricsTest(unittest.TestCase):
    def integration_environment(self, root: Path) -> dict[str, str]:
        return {
            "HERDR_AGENT_METRICS_CONFIG_DIR": str(root / "herdr-config"),
            "HERDR_AGENT_METRICS_CLAUDE_SETTINGS": str(root / ".claude/settings.json"),
            "XDG_CACHE_HOME": str(root / "cache"),
        }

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
                (agent_metrics.LimitWindow("5h", 25),),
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
                    (agent_metrics.LimitWindow("5h", 40),),
                ),
            ),
        )

    def test_format_tokens(self) -> None:
        tokens = agent_metrics.format_tokens(
            agent_metrics.Metrics(
                50_000,
                200_000,
                1_250_000,
                (agent_metrics.LimitWindow("5h", 25),),
            )
        )
        self.assertEqual(tokens["context"], "25% · 50k/200k")
        self.assertEqual(tokens["usage"], "Σ 1.2m")
        self.assertEqual(tokens["limit"], "5h 75% left")

    def test_format_tokens_renders_every_window(self) -> None:
        tokens = agent_metrics.format_tokens(
            agent_metrics.Metrics(
                50_000,
                200_000,
                1_250_000,
                (
                    agent_metrics.LimitWindow("5h", 25),
                    agent_metrics.LimitWindow("7d", 60),
                ),
            )
        )
        self.assertEqual(tokens["limit"], "5h 75% · 7d 40% left")

    def test_claude_limits_keeps_both_windows(self) -> None:
        self.assertEqual(
            agent_metrics.claude_limits(
                {
                    "five_hour": {"used_percentage": 13.0},
                    "seven_day": {"used_percentage": 20.0},
                }
            ),
            (
                agent_metrics.LimitWindow("5h", 13.0),
                agent_metrics.LimitWindow("7d", 20.0),
            ),
        )

    def test_claude_limits_without_rate_limits(self) -> None:
        self.assertEqual(agent_metrics.claude_limits(None), ())

    def test_load_claude_metrics_reads_legacy_single_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache)}):
                target = agent_metrics.claude_cache_dir()
                target.mkdir(parents=True, exist_ok=True)
                (target / "session-1.json").write_text(
                    json.dumps(
                        {
                            "context_tokens": 100,
                            "context_window": 1_000,
                            "session_tokens": 200,
                            "limit": {"label": "5h", "used_percent": 25.0},
                        }
                    ),
                    encoding="utf-8",
                )
                metrics = agent_metrics.load_claude_metrics("session-1")
        self.assertEqual(metrics.limits, (agent_metrics.LimitWindow("5h", 25.0),))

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

    def test_traex_state_database_matches_through_symlinked_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "trae"
            rollout = home / "cli/sessions/rollout.jsonl"
            rollout.parent.mkdir(parents=True)
            rollout.write_text("{}\n")
            # TraeX recorded the resolved path; Herdr hands us a symlink to it.
            real_repo = Path(directory) / "data/repo"
            real_repo.mkdir(parents=True)
            link_repo = Path(directory) / "home/repo"
            link_repo.parent.mkdir(parents=True)
            link_repo.symlink_to(real_repo)
            database = home / "cli/state_5.sqlite"
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "CREATE TABLE threads (rollout_path TEXT, cwd TEXT, "
                    "updated_at INTEGER, updated_at_ms INTEGER)"
                )
                connection.execute(
                    "INSERT INTO threads VALUES (?, ?, ?, ?)",
                    (str(rollout), str(real_repo), 1, 1000),
                )
            with mock.patch.dict(os.environ, {"TRAE_HOME": str(home)}):
                found = agent_metrics.resolve_traex_rollout(None, str(link_repo))
        self.assertEqual(found, rollout)

    def test_traex_sidecar_rollout_is_preferred(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rollout = root / "sessions/pane-rollout.jsonl"
            rollout.parent.mkdir(parents=True)
            rollout.write_text("{}\n")
            cache = root / "cache"
            sidecar = cache / agent_metrics.PLUGIN_ID / agent_metrics.TRAEX_SIDECAR_SUBDIR
            sidecar.mkdir(parents=True)
            (sidecar / "wH_p1.json").write_text(
                json.dumps({"version": 1, "transcript_path": str(rollout)})
            )
            # A misleading TRAE_HOME thread must lose to the sidecar match.
            home = root / "trae"
            other = home / "cli/sessions/other.jsonl"
            other.parent.mkdir(parents=True)
            other.write_text("{}\n")
            database = home / "cli/state_5.sqlite"
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "CREATE TABLE threads (rollout_path TEXT, cwd TEXT, "
                    "updated_at INTEGER, updated_at_ms INTEGER)"
                )
                connection.execute(
                    "INSERT INTO threads VALUES (?, ?, ?, ?)",
                    (str(other), "/repo", 1, 1000),
                )
            with mock.patch.dict(
                os.environ,
                {"XDG_CACHE_HOME": str(cache), "TRAE_HOME": str(home)},
            ):
                found = agent_metrics.resolve_traex_rollout(None, "/repo", "wH:p1")
        self.assertEqual(found, rollout)

    def test_traex_sidecar_missing_falls_back_to_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "trae"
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
            with mock.patch.dict(
                os.environ,
                {"XDG_CACHE_HOME": str(root / "empty-cache"), "TRAE_HOME": str(home)},
            ):
                found = agent_metrics.resolve_traex_rollout(None, "/repo", "wH:p1")
        self.assertEqual(found, rollout)

    def test_traex_sidecar_stale_path_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            sidecar = cache / agent_metrics.PLUGIN_ID / agent_metrics.TRAEX_SIDECAR_SUBDIR
            sidecar.mkdir(parents=True)
            (sidecar / "wH_p1.json").write_text(
                json.dumps({"transcript_path": str(root / "gone.jsonl")})
            )
            with mock.patch.dict(
                os.environ,
                {"XDG_CACHE_HOME": str(cache), "TRAE_HOME": str(root / "no-home")},
            ):
                found = agent_metrics.resolve_traex_rollout(None, "", "wH:p1")
        self.assertIsNone(found)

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

    def test_setup_claude_is_idempotent_and_remove_restores_statusline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / ".claude/settings.json"
            settings.parent.mkdir(parents=True)
            original = {
                "permissions": {"allow": ["Read"]},
                "statusLine": {"type": "command", "command": "bash /opt/my-status.sh"},
            }
            settings.write_text(json.dumps(original))
            environment = self.integration_environment(root)
            with (
                mock.patch.dict(os.environ, environment, clear=False),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                self.assertEqual(agent_metrics.setup_claude(), 0)
                managed = json.loads(settings.read_text())
                command = managed["statusLine"]["command"]
                self.assertIn("claude-statusline", command)
                self.assertIn("bash /opt/my-status.sh", command)
                bridge = root / "herdr-config/claude-statusline.py"
                state = root / "herdr-config/claude-integration.json"
                self.assertTrue(bridge.is_file())
                self.assertTrue(state.is_file())
                backups = list(settings.parent.glob("settings.json.herdr-agent-metrics.bak.*"))
                self.assertEqual(len(backups), 1)

                bridge.write_text(f'# {agent_metrics.BRIDGE_MARKER}\n# stale bridge\n')
                self.assertEqual(agent_metrics.setup_claude(), 0)
                self.assertIn("def main", bridge.read_text())
                self.assertEqual(
                    len(list(settings.parent.glob("settings.json.herdr-agent-metrics.bak.*"))),
                    1,
                )

                self.assertEqual(agent_metrics.remove_claude_hook(), 0)
                self.assertEqual(json.loads(settings.read_text()), original)
                self.assertFalse(bridge.exists())
                self.assertFalse(state.exists())
                self.assertEqual(
                    len(list(settings.parent.glob("settings.json.herdr-agent-metrics.bak.*"))),
                    2,
                )

    def test_remove_claude_refuses_to_overwrite_newer_user_statusline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / ".claude/settings.json"
            settings.parent.mkdir(parents=True)
            settings.write_text("{}\n")
            environment = self.integration_environment(root)
            with (
                mock.patch.dict(os.environ, environment, clear=False),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                agent_metrics.setup_claude()
                document = json.loads(settings.read_text())
                document["statusLine"] = {"type": "command", "command": "new-user-command"}
                settings.write_text(json.dumps(document))
                with self.assertRaises(agent_metrics.IntegrationError):
                    agent_metrics.remove_claude_hook()
                self.assertEqual(json.loads(settings.read_text())["statusLine"]["command"], "new-user-command")
                self.assertTrue((root / "herdr-config/claude-integration.json").exists())

    def test_setup_claude_refuses_to_overwrite_unmanaged_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / ".claude/settings.json"
            settings.parent.mkdir(parents=True)
            settings.write_text("{}\n")
            bridge = root / "herdr-config/claude-statusline.py"
            bridge.parent.mkdir(parents=True)
            bridge.write_text("# belongs to somebody else\n")
            environment = self.integration_environment(root)
            with mock.patch.dict(os.environ, environment, clear=False):
                with self.assertRaises(agent_metrics.IntegrationError):
                    agent_metrics.setup_claude()
            self.assertEqual(json.loads(settings.read_text()), {})
            self.assertEqual(bridge.read_text(), "# belongs to somebody else\n")

    def test_installed_claude_bridge_captures_exact_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / ".claude/settings.json"
            settings.parent.mkdir(parents=True)
            settings.write_text("{}\n")
            environment = self.integration_environment(root)
            with (
                mock.patch.dict(os.environ, environment, clear=False),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                agent_metrics.setup_claude()
            managed = json.loads(settings.read_text())["statusLine"]["command"]
            payload = json.dumps(
                {
                    "session_id": "installed-session",
                    "context_window": {
                        "current_usage": {"input_tokens": 25},
                        "total_input_tokens": 30,
                        "total_output_tokens": 5,
                        "context_window_size": 200_000,
                    },
                }
            )
            completed = subprocess.run(
                managed,
                shell=True,
                input=payload,
                text=True,
                env={**os.environ, **environment, "HERDR_PANE_ID": ""},
                check=False,
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            cached = json.loads(
                (root / "cache/herdr-agent-metrics/claude/installed-session.json").read_text()
            )
            self.assertEqual(cached["context_window"], 200_000)


if __name__ == "__main__":
    unittest.main()
