# Herdr Agent Metrics

A deliberately small [Herdr](https://herdr.dev/) plugin that reports current
context occupancy and whole-session token usage for Claude Code, Codex, and
TraeX. When a provider exposes an account window, the shortest window is also
shown.

The plugin publishes three optional sidebar tokens:

- `$context`: current context, for example `80% · 207k/258k`
- `$usage`: cumulative session tokens, for example `Σ 49.5m`
- `$limit`: account allowance remaining, for example `5h 68% left`

It deliberately has no history database, notifications, browser-cookie import,
multi-account UI, or limits pane.

## Requirements

- Herdr 0.8.0 or newer
- Python 3.10 or newer
- Linux or macOS

## Development install

```sh
herdr plugin link . --enabled
```

Add the metric tokens to `~/.config/herdr/config.toml`:

```toml
[ui.sidebar.agents]
row_gap = 0
rows = [
  ["state_icon", { token = "workspace", bold = true }],
  ["agent", "$usage"],
  ["$context", "$limit"],
]
```

Then reload Herdr and refresh the current pane:

```sh
herdr server reload-config
herdr plugin action invoke refresh --plugin herdr-agent-metrics
```

## Data sources

- Codex reads the latest matching `~/.codex/sessions/**/rollout-*.jsonl`.
- TraeX reads its matching rollout, using `$TRAE_HOME/cli/state_5.sqlite` to
  resolve the active thread when Herdr has no session identity.
- Claude reads the matching `~/.claude/projects/**/*.jsonl` transcript.

Herdr agent integrations are recommended because an exact session ID is safer
than selecting the newest session with the same working directory.

### Exact Claude context window

Claude transcripts contain current token counts but do not consistently carry
the context-window size. Agent Metrics can consume Claude Code's official
status-line JSON to capture the exact window and optional subscription limits.

Run this to print the absolute command for the installed plugin:

```sh
herdr plugin action invoke setup --plugin herdr-agent-metrics
```

Set `statusLine.command` in Claude Code settings to the printed command. To
preserve an existing status line, append its executable after `--`:

```text
python3 /absolute/path/agent_metrics.py claude-statusline -- /existing/statusline-command
```

The original JSON is passed to the existing command unchanged. Agent Metrics
prints nothing of its own, so it does not alter the status-line appearance.
This first version only prints setup instructions and never rewrites Claude
settings automatically.

## Actions

```sh
herdr plugin action invoke setup --plugin herdr-agent-metrics
herdr plugin action invoke status --plugin herdr-agent-metrics
herdr plugin action invoke refresh --plugin herdr-agent-metrics
```

## Development

```sh
python3 -m unittest -v test_agent_metrics.py
python3 -m py_compile agent_metrics.py
```

## License

MIT
