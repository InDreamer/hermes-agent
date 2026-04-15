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
- Mem0 API key from [app.mem0.ai](https://app.mem0.ai)

## Setup

### Platform mode

```bash
hermes config set memory.provider mem0
# then set MEM0_API_KEY in ~/.hermes/.env
```

### Local mode (works without a Mem0 platform key)

```bash
pip install mem0ai
hermes config set memory.provider mem0
cat > ~/.hermes/mem0.json <<'JSON'
{
  "mode": "local",
  "llm_model": "gpt-5.4-mini",
  "llm_reasoning_effort": "high"
}
JSON
```

Local mode reuses `OPENAI_API_KEY` / `OPENAI_BASE_URL` when present, and can also
fall back to the user's Codex auth/config for the LLM settings.

## Configuration

Config file: `$HERMES_HOME/mem0.json`

| Key | Default | Description |
|-----|---------|-------------|
| `api_key` | env only | Mem0 Platform API key |
| `mode` | `platform` | `platform` uses Mem0 API; `local` uses Hermes-managed local mem0 |
| `user_id` | `hermes-user` | Default fallback user identity when no gateway `user_id` is provided |
| `agent_id` | `hermes` | Default fallback agent identity when `agent_identity` is not provided |
| `rerank` | `true` | Enable reranking for recall |
| `llm_model` | `gpt-5.4-mini` | Local-mode OpenAI-compatible model used for memory extraction |
| `llm_reasoning_effort` | `high` | Local-mode reasoning effort |
| `llm_base_url` | `OPENAI_BASE_URL`/Codex | Local-mode OpenAI-compatible base URL |
| `keyword_search` | `false` | Reserved config passthrough used by the provider loader |

Environment variables:

- `MEM0_API_KEY`
- `MEM0_USER_ID`
- `MEM0_AGENT_ID`

`mem0.json` overrides individual environment-derived defaults when present.

## Tools

| Tool | Description |
|------|-------------|
| `mem0_profile` | Return stored memories for the active user scope |
| `mem0_search` | Semantic search across Route B recall scopes |
| `mem0_conclude` | Store a durable fact verbatim without LLM extraction |
