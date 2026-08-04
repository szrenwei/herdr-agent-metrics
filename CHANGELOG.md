# Changelog

## Unreleased

- Resolve a TraeX pane's rollout from the per-pane sidecar written by the
  `herdr-traex` plugin (`$XDG_CACHE_HOME/herdr-agent-metrics/traex-pane/<pane-id>.json`)
  before falling back to the `state_5.sqlite` working-directory lookup. This
  attaches context and usage to the correct rollout when several TraeX panes
  share one working directory.
- Match the TraeX `state_5.sqlite` fallback on the resolved (realpath) working
  directory instead of an exact string, so a symlinked home (Herdr reporting
  `/home/...` while TraeX recorded `/data00/home/...`) still lines up.

## 0.2.0

First public release.

- Report current context and whole-session token usage for Claude Code, Codex,
  and TraeX.
- Report the shortest account-limit window when the local agent data exposes
  one.
- Resolve exact sessions when Herdr provides an identity, with bounded local
  fallbacks for existing installations.
- Add one-command Claude status-line setup with timestamped settings backups,
  existing-command passthrough, idempotent bridge upgrades, and guarded
  uninstall restoration.
- Publish `$context`, `$usage`, and `$limit` tokens for configurable Herdr
  sidebar rows.
