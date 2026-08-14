# Herdr Agent Metrics

A deliberately small [Herdr](https://herdr.dev/) plugin that reports current
context occupancy and whole-session token usage for Claude Code, Codex, and
TraeX. When a provider exposes an account window, the shortest window is also
shown.

The plugin publishes three optional sidebar tokens:

- `$context`: current context, for example `80% · 207k/258k`
- `$usage`: session tokens consumed, for example `Σ 709k`
- `$limit`: account allowance remaining, for example `5h 68% left`

`$usage` counts what the session actually consumed: fresh input, cache writes,
and output. Prompt tokens **read back from cache** are excluded, because the
whole conversation prefix is re-reported every turn — counting it would make the
figure grow with the square of the turn count rather than with the work done.
`$context` does include them, since they occupy the window.

It deliberately has no history database, notifications, browser-cookie import,
multi-account UI, or limits pane.

## Requirements

- Herdr 0.8.0 or newer
- Python 3.10 or newer
- Linux or macOS

## Install

```sh
herdr plugin install szrenwei/herdr-agent-metrics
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

For exact Claude context percentages, run the one-time per-computer setup:

```sh
herdr plugin action invoke setup-claude --plugin herdr-agent-metrics
```

## Data sources

- Codex reads the latest matching `~/.codex/sessions/**/rollout-*.jsonl`.
- TraeX reads its matching rollout. When the companion `herdr-traex` plugin is
  installed, it resolves the exact rollout from a per-pane sidecar that plugin
  writes at `$XDG_CACHE_HOME/herdr-agent-metrics/traex-pane/<pane-id>.json`
  (default `~/.cache/...`); otherwise it falls back to
  `$TRAE_HOME/cli/state_5.sqlite` to find the active thread for the pane's
  working directory.
- Claude reads the matching `~/.claude/projects/**/*.jsonl` transcript.

Herdr agent integrations are recommended because an exact session ID is safer
than selecting the newest session with the same working directory. The TraeX
sidecar serves the same purpose for TraeX panes, which Herdr does not tag with a
session identity: it disambiguates multiple TraeX panes that share one working
directory, which the `state_5.sqlite` fallback alone cannot.

### Exact Claude context window

Claude transcripts contain current token counts but do not consistently carry
the context-window size. Agent Metrics can consume Claude Code's official
status-line JSON to capture the exact window and optional subscription limits.

Enable it once on each computer:

```sh
herdr plugin action invoke setup-claude --plugin herdr-agent-metrics
```

The action:

- backs up `~/.claude/settings.json`;
- copies the bridge to Herdr's stable plugin config directory;
- preserves and invokes any existing status-line command;
- changes only the top-level `statusLine` setting;
- is idempotent, and refreshes the managed bridge after plugin upgrades;
- never stops or restarts Claude.

Remove the integration before uninstalling the plugin:

```sh
herdr plugin action invoke remove-claude-hook --plugin herdr-agent-metrics
```

The original JSON is passed to the existing command unchanged. Agent Metrics
prints nothing of its own, so it does not alter the status-line appearance.

Removal restores the exact `statusLine` value captured during setup. If that
setting was changed afterward, removal refuses to overwrite the newer value.
Timestamped settings backups remain beside `settings.json` for recovery.

## Actions

```sh
herdr plugin action invoke setup --plugin herdr-agent-metrics
herdr plugin action invoke setup-claude --plugin herdr-agent-metrics
herdr plugin action invoke remove-claude-hook --plugin herdr-agent-metrics
herdr plugin action invoke status --plugin herdr-agent-metrics
herdr plugin action invoke refresh --plugin herdr-agent-metrics
```

## Development

```sh
herdr plugin link . --enabled
python3 -m unittest -v test_agent_metrics.py
python3 -m py_compile agent_metrics.py
```

## License

MIT
