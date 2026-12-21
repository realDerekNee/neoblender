# Thought channel for interactive agents

Headless runs (`live/agent-live.ts`) read the agent's event stream directly. For an interactive Claude Code
session, a hook does the same job: before each `nb` call (PreToolUse) it posts the agent's latest sentence to the
relay, and on Stop it posts `done`. Nothing here is installed; to use it in one project, merge this into that
project's `.claude/settings.json` (not your user settings):

```json
{
  "hooks": {
    "PreToolUse": [
      { "matcher": "Bash", "hooks": [{ "type": "command", "command": "node live/hooks/claude-thoughts.mjs" }] }
    ],
    "Stop": [{ "hooks": [{ "type": "command", "command": "node live/hooks/claude-thoughts.mjs" }] }]
  }
}
```

Set `NB_RELAY` (default `http://127.0.0.1:7788`), `NB_AGENT` (default `claude-code`), and `NB_HTTP` for the
worker the agent's `nb` calls go to. Codex has no hook for this yet: run it through `agent-live.ts`
(`codex exec --json`), which forwards its messages and reasoning summaries.
