# Connecting agents

Every agent can use the CLI (`cb … --json`). For MCP-capable agents, register the stdio
server `colab-blender-mcp`. Run it **from the repo directory** (or any directory with your
`.env`) so it picks up the configuration. Use the absolute path of the venv executable:
Windows `<repo>\.venv\Scripts\colab-blender-mcp.exe`, macOS/Linux `<repo>/.venv/bin/colab-blender-mcp`.

## Claude Code

Already configured for this repo via `.mcp.json` (Windows path; on macOS/Linux change it to
`.venv/bin/colab-blender-mcp`). The project skill `.claude/skills/colab-blender/SKILL.md` loads
automatically. To use it from other projects:

```bash
claude mcp add colab-blender --scope user -- /abs/path/colab-blender/.venv/bin/colab-blender-mcp
```

Set `COLAB_BLENDER_ENV=/abs/path/colab-blender/.env` in your environment so the config is
found from any directory.

## Codex (CLI / IDE)

`~/.codex/config.toml`:

```toml
[mcp_servers.colab-blender]
command = "/abs/path/colab-blender/.venv/bin/colab-blender-mcp"
args = []
env = { COLAB_BLENDER_ENV = "/abs/path/colab-blender/.env" }
startup_timeout_sec = 30
tool_timeout_sec = 900
```

Codex reads `AGENTS.md` in the repo automatically.

## Antigravity / Gemini CLI

Antigravity: *Agent panel → … → MCP Servers → Manage → View raw config* (`mcp_config.json`).
Gemini CLI: `~/.gemini/settings.json`.

```json
{
  "mcpServers": {
    "colab-blender": {
      "command": "/abs/path/colab-blender/.venv/bin/colab-blender-mcp",
      "args": [],
      "env": { "COLAB_BLENDER_ENV": "/abs/path/colab-blender/.env" }
    }
  }
}
```

Both read `GEMINI.md` / `AGENTS.md` from the workspace.

## Cursor / others

Any client that speaks MCP over stdio can use the same `command` + `env` pair.

## Tools

| tool | args | notes |
|---|---|---|
| `new_job` | name, source_type, directory? | scaffolds job.yaml (+ starter script) |
| `validate_job` | job_file | resolved job with presets |
| `submit_job` | job_file, backend?, gpu?, profile? | detached; returns `job_id` |
| `wait_for_job` | job_id, max_wait_seconds=600 | call again if still running |
| `get_job_status` | job_id | result JSON (see WORKFLOW.md) |
| `get_job_logs` | job_id, tail_chars | Blender output / tracebacks |
| `list_jobs`, `cancel_job`, `list_profiles`, `doctor`, `presets` | | |
| `bridge_*` (6 tools) | | separate queue for speech and model conversion: [GPU_BRIDGE.md](GPU_BRIDGE.md#mcp) |
