# Connecting agents

Every agent can use the CLI (`gpu-bridge … --json`). For MCP-capable agents, register the stdio server `gpu-bridge mcp`. Use
the absolute path of the venv executable: Windows `<repo>\.venv\Scripts\gpu-bridge.exe`, macOS/Linux
`<repo>/.venv/bin/gpu-bridge`. It finds its configuration through `GPU_BRIDGE_ENV`, a `.env` in the working directory, or
`~/.gpu-bridge/.env`.

## Claude Code

Already configured for this repo via `.mcp.json` (Windows path; on macOS/Linux change it to
`.venv/bin/gpu-bridge`). The project skill `.claude/skills/gpu-bridge/SKILL.md` loads
automatically. To use it from other projects:

```bash
claude mcp add gpu-bridge --scope user -- /abs/path/gpu-bridge/.venv/bin/gpu-bridge mcp
```

Set `GPU_BRIDGE_ENV=/abs/path/gpu-bridge/.env` in your environment so the config is
found from any directory.

## Codex (CLI / IDE)

`~/.codex/config.toml`:

```toml
[mcp_servers.gpu-bridge]
command = "/abs/path/gpu-bridge/.venv/bin/gpu-bridge"
args = ["mcp"]
env = { GPU_BRIDGE_ENV = "/abs/path/gpu-bridge/.env" }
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
    "gpu-bridge": {
      "command": "/abs/path/gpu-bridge/.venv/bin/gpu-bridge",
      "args": ["mcp"],
      "env": { "GPU_BRIDGE_ENV": "/abs/path/gpu-bridge/.env" }
    }
  }
}
```

Both read `GEMINI.md` / `AGENTS.md` from the workspace.

## Cursor / others

Any client that speaks MCP over stdio can use the same `command`, `args` and `env`.

The tools are listed in [WORKFLOW.md](WORKFLOW.md#mcp-tools).
