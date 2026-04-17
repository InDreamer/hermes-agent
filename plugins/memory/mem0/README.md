# Mem0 Memory Provider

Mem0 is an optional `MemoryProvider` for Route B. It can run against the Mem0 Platform API
or in Hermes-managed local mode. In both cases it adds server-side fact extraction,
semantic search, reranking, and deduplication through the mem0 library.

This is a Route B MVP integration, not a replacement for Hermes' existing memory stack.

## What Route B Adds

- Optional external memory provider support through the `MemoryProvider` interface
- Mem0-backed recall and storage with Route B identity scoping
- Pre-compression preservation text and session-end/delegation write hooks

## What Route B Does Not Replace

- Built-in Hermes memory still exists and can run alongside mem0
- `SessionDB` and `session_search` still exist and are not replaced by mem0
- Hermes' normal session history and conversation storage remain unchanged

## Current Scope

- Primary target is Platform mode, where Hermes receives a real per-user `user_id`
- `user_id` scopes the human/user identity bucket
- `agent_id` comes from `agent_identity` when available, otherwise mem0 config
- `run_id` currently maps to the active Hermes `session_id`
- Read path prefers `user_id + agent_id + run_id`, then falls back to `user_id + agent_id`, then `user_id`
- Post-turn sync and delegation writes use run scope
- Explicit durable writes use agent scope without `run_id`
- Session-end summaries stay at agent scope, with run context embedded in content

## Explicitly Out Of Scope In This Phase

- OpenMemory integration
- Graph memory
- OSS mode work
- Replacing built-in memory, `SessionDB`, or `session_search`

## Requirements

- `pip install mem0ai`
- **Platform mode:** Mem0 API key from [app.mem0.ai](https://app.mem0.ai)
- **Local mode:** an OpenAI-compatible LLM key via `MEM0_LLM_API_KEY`, `OPENAI_API_KEY`, or Codex auth

## Setup

### Interactive setup (recommended)

```bash
hermes memory setup
hermes memory status
hermes doctor
```

The setup wizard defaults to **platform** mode and only asks for the fields relevant to the
selected mode.

### Platform mode

```bash
hermes config set memory.provider mem0
printf 'MEM0_API_KEY=***\n' >> "$HERMES_HOME/.env"
```

Or use `hermes memory setup` and choose `mem0`.

### Local mode (works without a Mem0 platform key)

```bash
hermes config set memory.provider mem0
cat > "$HERMES_HOME/mem0.json" <<'JSON'
{
  "mode": "local",
  "llm_model": "gpt-5.4-mini",
  "llm_reasoning_effort": "high"
}
JSON
printf 'OPENAI_API_KEY=your-l...y\n' >> "$HERMES_HOME/.env"
```

Local mode reuses `OPENAI_API_KEY` / `OPENAI_BASE_URL` when present, and can also
fall back to the user's Codex auth/config for LLM auth/base URL defaults.

## Configuration

- Non-secret config: `$HERMES_HOME/mem0.json`
- Secrets: `$HERMES_HOME/.env`

| Key | Default | Description |
|-----|---------|-------------|
| `mode` | `platform` | `platform` uses the Mem0 API; `local` uses Hermes-managed local mem0 |
| `user_id` | `hermes-user` | Default fallback user identity when no gateway `user_id` is provided |
| `agent_id` | `hermes` | Default fallback agent identity when `agent_identity` is not provided |
| `rerank` | `true` | Enable reranking for recall |
| `llm_model` | `gpt-5.4-mini` | Local-mode OpenAI-compatible model used for memory extraction |
| `llm_reasoning_effort` | `high` | Local-mode reasoning effort |
| `llm_base_url` | `OPENAI_BASE_URL`/Codex | Local-mode OpenAI-compatible base URL |
| `keyword_search` | `false` | Reserved config passthrough used by the provider loader |

Environment variables:

- `MEM0_API_KEY` — platform mode only
- `MEM0_LLM_API_KEY` — optional explicit local-mode LLM key override
- `OPENAI_API_KEY` — local-mode fallback LLM key
- `OPENAI_BASE_URL` — local-mode fallback base URL
- `MEM0_USER_ID`
- `MEM0_AGENT_ID`

`mem0.json` overrides individual environment-derived defaults when present.

## Operational checks

- `hermes memory status` shows the resolved mem0 mode, `user_id`, `agent_id`, and mode-specific readiness
- `hermes doctor` is mode-aware: local mode checks local LLM auth instead of requiring `MEM0_API_KEY`

## Tools

| Tool | Description |
|------|-------------|
| `mem0_profile` | Return stored memories for the active user scope |
| `mem0_search` | Semantic search across Route B recall scopes |
| `mem0_conclude` | Store a durable fact verbatim without LLM extraction |
