"""Mem0 memory plugin — MemoryProvider interface.

Server-side LLM fact extraction, semantic search with reranking, and
automatic deduplication via the Mem0 Platform API.

Original PR #2933 by kartik-mem0, adapted to MemoryProvider ABC.

Config via environment variables and $HERMES_HOME/mem0.json.

Platform mode:
  MEM0_API_KEY       — Mem0 Platform API key

Shared identity overrides:
  MEM0_USER_ID       — User identifier (default: hermes-user)
  MEM0_AGENT_ID      — Agent identifier (default: hermes)

Local mode:
  MEM0_LLM_API_KEY   — Optional explicit local-mode LLM key
  OPENAI_API_KEY     — Fallback local-mode LLM key
  OPENAI_BASE_URL    — Optional local-mode base URL
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
import tomllib
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

logger = logging.getLogger(__name__)

# Circuit breaker: after this many consecutive failures, pause API calls
# for _BREAKER_COOLDOWN_SECS to avoid hammering a down server.
_BREAKER_THRESHOLD = 5
_BREAKER_COOLDOWN_SECS = 120


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_PLATFORM_MODE = "platform"
_LOCAL_MODE = "local"
_LOCAL_EMBEDDER = "hermes_hash"
_LOCAL_EMBED_DIM = 256


class _HermesHashEmbedding:
    """Deterministic local embedder for mem0 fallback mode.

    This keeps local mem0 usable even when the configured OpenAI-compatible
    endpoint exposes chat completions but not embeddings.
    """

    def __init__(self, config=None):
        self.config = config
        self.dim = int(getattr(config, "embedding_dims", None) or _LOCAL_EMBED_DIM)

    def embed(self, text, memory_action: Optional[str] = None):
        text = (text or "").strip().lower()
        if not text:
            return [0.0] * self.dim

        tokens = [t for t in re.findall(r"\w+|[^\s]", text, flags=re.UNICODE) if t.strip()]
        if not tokens:
            tokens = [text]

        vector = [0.0] * self.dim
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = max(1.0, min(4.0, len(token) / 3.0))
            vector[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vector))
        if norm <= 0:
            return vector
        return [v / norm for v in vector]


def _load_codex_defaults() -> dict:
    """Read local Codex/OpenAI defaults without exposing secrets."""
    defaults = {
        "api_key": "",
        "base_url": "",
        "model": "gpt-5.4-mini",
        "reasoning_effort": "high",
    }

    auth_path = Path.home() / ".codex" / "auth.json"
    if auth_path.exists():
        try:
            auth = json.loads(auth_path.read_text(encoding="utf-8"))
            defaults["api_key"] = auth.get("OPENAI_API_KEY", "") or defaults["api_key"]
        except Exception:
            pass

    config_path = Path.home() / ".codex" / "config.toml"
    if config_path.exists():
        try:
            cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
            defaults["model"] = cfg.get("model") or defaults["model"]
            defaults["reasoning_effort"] = cfg.get("model_reasoning_effort") or defaults["reasoning_effort"]
            provider_name = cfg.get("model_provider")
            provider_cfg = (cfg.get("model_providers") or {}).get(provider_name or "", {})
            defaults["base_url"] = provider_cfg.get("base_url") or defaults["base_url"]
        except Exception:
            pass

    return defaults


def _load_env_file(hermes_home: Optional[str | Path] = None) -> dict:
    """Read $HERMES_HOME/.env for status/setup checks without exposing secrets."""
    from hermes_constants import get_hermes_home

    home = Path(hermes_home) if hermes_home else get_hermes_home()
    env_path = home / ".env"
    values: dict[str, str] = {}

    if not env_path.exists():
        return values

    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    except Exception:
        return {}

    return values



def _load_mem0_json(hermes_home: Optional[str | Path] = None) -> dict:
    """Read $HERMES_HOME/mem0.json if present."""
    from hermes_constants import get_hermes_home

    home = Path(hermes_home) if hermes_home else get_hermes_home()
    config_path = home / "mem0.json"
    if not config_path.exists():
        return {}

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}



def _mem0_package_installed() -> bool:
    try:
        import mem0  # noqa: F401
        return True
    except ImportError:
        return False



def _first_configured_source(*pairs: tuple[str, Any]) -> str:
    for label, value in pairs:
        if value not in (None, ""):
            return label
    return ""



def _load_config(hermes_home: Optional[str | Path] = None) -> dict:
    """Load config from env vars/.env, with $HERMES_HOME/mem0.json overrides."""
    from hermes_constants import get_hermes_home

    home = Path(hermes_home) if hermes_home else get_hermes_home()
    env_file = _load_env_file(home)

    def _env(name: str, default: str = "") -> str:
        return os.environ.get(name, "") or env_file.get(name, default)

    codex_defaults = _load_codex_defaults()
    config = {
        "api_key": _env("MEM0_API_KEY", ""),
        "user_id": _env("MEM0_USER_ID", "hermes-user"),
        "agent_id": _env("MEM0_AGENT_ID", "hermes"),
        "rerank": True,
        "keyword_search": False,
        "mode": _env("MEM0_MODE", ""),
        "llm_provider": _env("MEM0_LLM_PROVIDER", "openai"),
        "llm_api_key": _env("MEM0_LLM_API_KEY", "") or _env("OPENAI_API_KEY", "") or codex_defaults["api_key"],
        "llm_base_url": _env("MEM0_LLM_BASE_URL", "") or _env("OPENAI_BASE_URL", "") or codex_defaults["base_url"],
        "llm_model": _env("MEM0_LLM_MODEL", "") or codex_defaults["model"] or "gpt-5.4-mini",
        "llm_reasoning_effort": _env("MEM0_LLM_REASONING_EFFORT", "") or codex_defaults["reasoning_effort"] or "high",
        "local_embedder": _env("MEM0_LOCAL_EMBEDDER", _LOCAL_EMBEDDER),
    }

    file_cfg = _load_mem0_json(home)
    config.update({k: v for k, v in file_cfg.items() if v is not None and v != ""})

    mode = (config.get("mode") or "").strip().lower()
    if mode not in {_PLATFORM_MODE, _LOCAL_MODE}:
        config["mode"] = _PLATFORM_MODE
    else:
        config["mode"] = mode

    return config



def get_mem0_runtime_state(hermes_home: Optional[str | Path] = None) -> dict:
    """Return resolved mem0 config + readiness info for status/doctor output."""
    from hermes_constants import get_hermes_home

    home = Path(hermes_home) if hermes_home else get_hermes_home()
    file_cfg = _load_mem0_json(home)
    env_file = _load_env_file(home)
    codex_defaults = _load_codex_defaults()
    config = _load_config(home)

    platform_api_key_source = _first_configured_source(
        ("mem0.json", file_cfg.get("api_key")),
        ("MEM0_API_KEY", os.environ.get("MEM0_API_KEY") or env_file.get("MEM0_API_KEY")),
    )
    local_llm_api_key_source = _first_configured_source(
        ("mem0.json", file_cfg.get("llm_api_key")),
        ("MEM0_LLM_API_KEY", os.environ.get("MEM0_LLM_API_KEY") or env_file.get("MEM0_LLM_API_KEY")),
        ("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY") or env_file.get("OPENAI_API_KEY")),
        ("Codex", codex_defaults.get("api_key")),
    )
    local_llm_base_url_source = _first_configured_source(
        ("mem0.json", file_cfg.get("llm_base_url")),
        ("MEM0_LLM_BASE_URL", os.environ.get("MEM0_LLM_BASE_URL") or env_file.get("MEM0_LLM_BASE_URL")),
        ("OPENAI_BASE_URL", os.environ.get("OPENAI_BASE_URL") or env_file.get("OPENAI_BASE_URL")),
        ("Codex", codex_defaults.get("base_url")),
    )
    package_installed = _mem0_package_installed()
    ready = package_installed and (
        (config["mode"] == _PLATFORM_MODE and bool(config.get("api_key")))
        or (config["mode"] == _LOCAL_MODE and bool(config.get("llm_api_key")))
    )

    return {
        "mode": config["mode"],
        "user_id": config.get("user_id", "hermes-user"),
        "agent_id": config.get("agent_id", "hermes"),
        "config_path": str(home / "mem0.json"),
        "package_installed": package_installed,
        "platform_api_key_configured": bool(config.get("api_key")),
        "platform_api_key_source": platform_api_key_source,
        "local_llm_api_key_configured": bool(config.get("llm_api_key")),
        "local_llm_api_key_source": local_llm_api_key_source,
        "local_llm_base_url_configured": bool(config.get("llm_base_url")),
        "local_llm_base_url_source": local_llm_base_url_source,
        "local_llm_model": config.get("llm_model", "gpt-5.4-mini"),
        "local_llm_reasoning_effort": config.get("llm_reasoning_effort", "high"),
        "local_storage_root": str(home / "mem0-local"),
        "ready": ready,
    }


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

PROFILE_SCHEMA = {
    "name": "mem0_profile",
    "description": (
        "Retrieve all stored memories about the user — preferences, facts, "
        "project context. Fast, no reranking. Use at conversation start."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}

SEARCH_SCHEMA = {
    "name": "mem0_search",
    "description": (
        "Search memories by meaning. Returns relevant facts ranked by similarity. "
        "Set rerank=true for higher accuracy on important queries."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "rerank": {"type": "boolean", "description": "Enable reranking for precision (default: false)."},
            "top_k": {"type": "integer", "description": "Max results (default: 10, max: 50)."},
        },
        "required": ["query"],
    },
}

CONCLUDE_SCHEMA = {
    "name": "mem0_conclude",
    "description": (
        "Store a durable fact about the user. Stored verbatim (no LLM extraction). "
        "Use for explicit preferences, corrections, or decisions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "conclusion": {"type": "string", "description": "The fact to store."},
        },
        "required": ["conclusion"],
    },
}


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

class Mem0MemoryProvider(MemoryProvider):
    """Mem0 memory provider with platform and local fallback modes."""

    def __init__(self):
        self._config = None
        self._client = None
        self._client_lock = threading.Lock()
        self._api_key = ""
        self._backend_mode = _PLATFORM_MODE
        self._local_embedder = _LOCAL_EMBEDDER
        self._local_llm_provider = "openai"
        self._local_llm_api_key = ""
        self._local_llm_base_url = ""
        self._local_llm_model = "gpt-5.4-mini"
        self._local_llm_reasoning_effort = "high"
        self._local_qdrant_path = ""
        self._local_history_db_path = ""
        self._user_id = "hermes-user"
        self._agent_id = "hermes"
        self._run_id = ""
        self._session_id = ""
        self._platform = ""
        self._rerank = True
        self._prefetch_result = ""
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread = None
        self._sync_thread = None
        # Circuit breaker state
        self._consecutive_failures = 0
        self._breaker_open_until = 0.0

    @property
    def name(self) -> str:
        return "mem0"

    def is_available(self) -> bool:
        if not _mem0_package_installed():
            return False
        cfg = _load_config()
        mode = cfg.get("mode", _PLATFORM_MODE)
        if mode == _PLATFORM_MODE:
            return bool(cfg.get("api_key"))
        return bool(cfg.get("llm_api_key"))

    def save_config(self, values, hermes_home):
        """Write config to $HERMES_HOME/mem0.json."""
        import json
        from pathlib import Path
        config_path = Path(hermes_home) / "mem0.json"
        existing = {}
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text())
            except Exception:
                pass
        existing.update(values)
        config_path.write_text(json.dumps(existing, indent=2))

    def get_config_schema(self):
        return [
            {"key": "mode", "description": "Backend mode: platform (Mem0 API key) or local (Hermes-managed local mem0)", "default": _PLATFORM_MODE, "choices": [_PLATFORM_MODE, _LOCAL_MODE]},
            {"key": "api_key", "description": "Mem0 Platform API key", "secret": True, "required": False, "env_var": "MEM0_API_KEY", "url": "https://app.mem0.ai", "when": {"mode": _PLATFORM_MODE}},
            {"key": "llm_api_key", "description": "Local mode LLM API key (optional if OPENAI_API_KEY or Codex auth is already configured)", "secret": True, "required": False, "env_var": "MEM0_LLM_API_KEY", "when": {"mode": _LOCAL_MODE}},
            {"key": "llm_model", "description": "Local mode LLM model (OpenAI-compatible)", "default": "gpt-5.4-mini", "when": {"mode": _LOCAL_MODE}},
            {"key": "llm_reasoning_effort", "description": "Local mode reasoning effort", "default": "high", "choices": ["low", "medium", "high"], "when": {"mode": _LOCAL_MODE}},
            {"key": "llm_base_url", "description": "Local mode OpenAI-compatible base URL (falls back to OPENAI_BASE_URL or Codex config)", "default": "", "when": {"mode": _LOCAL_MODE}},
        ]

    def _build_local_memory(self):
        try:
            from mem0 import Memory
            from mem0.configs.base import MemoryConfig
            from mem0.utils.factory import EmbedderFactory
        except ImportError:
            raise RuntimeError("mem0 package not installed. Run: pip install mem0ai")

        EmbedderFactory.provider_to_class.setdefault(
            self._local_embedder,
            f"{__name__}._HermesHashEmbedding",
        )

        cfg = MemoryConfig(
            llm={
                "provider": self._local_llm_provider,
                "config": {
                    "model": self._local_llm_model,
                    "reasoning_effort": self._local_llm_reasoning_effort,
                    "openai_base_url": self._local_llm_base_url or None,
                    "api_key": self._local_llm_api_key,
                },
            },
            vector_store={
                "provider": "qdrant",
                "config": {
                    "path": self._local_qdrant_path,
                    "embedding_model_dims": _LOCAL_EMBED_DIM,
                    "on_disk": False,
                },
            },
            history_db_path=self._local_history_db_path,
        )
        cfg.embedder.provider = self._local_embedder
        cfg.embedder.config = {"embedding_dims": _LOCAL_EMBED_DIM}
        return Memory(config=cfg)

    def _get_client(self):
        """Thread-safe client accessor with lazy initialization."""
        with self._client_lock:
            if self._client is not None:
                return self._client
            if self._backend_mode == _LOCAL_MODE:
                self._client = self._build_local_memory()
                return self._client
            try:
                from mem0 import MemoryClient
                self._client = MemoryClient(api_key=self._api_key)
                return self._client
            except ImportError:
                raise RuntimeError("mem0 package not installed. Run: pip install mem0ai")

    def _is_breaker_open(self) -> bool:
        """Return True if the circuit breaker is tripped (too many failures)."""
        if self._consecutive_failures < _BREAKER_THRESHOLD:
            return False
        if time.monotonic() >= self._breaker_open_until:
            # Cooldown expired — reset and allow a retry
            self._consecutive_failures = 0
            return False
        return True

    def _record_success(self):
        self._consecutive_failures = 0

    def _record_failure(self):
        self._consecutive_failures += 1
        if self._consecutive_failures >= _BREAKER_THRESHOLD:
            self._breaker_open_until = time.monotonic() + _BREAKER_COOLDOWN_SECS
            logger.warning(
                "Mem0 circuit breaker tripped after %d consecutive failures. "
                "Pausing API calls for %ds.",
                self._consecutive_failures, _BREAKER_COOLDOWN_SECS,
            )

    def initialize(self, session_id: str, **kwargs) -> None:
        self._config = _load_config()
        self._api_key = self._config.get("api_key", "")
        self._backend_mode = self._config.get("mode", _PLATFORM_MODE)
        self._local_embedder = self._config.get("local_embedder", _LOCAL_EMBEDDER)
        self._local_llm_provider = self._config.get("llm_provider", "openai")
        self._local_llm_api_key = self._config.get("llm_api_key", "")
        self._local_llm_base_url = self._config.get("llm_base_url", "")
        self._local_llm_model = self._config.get("llm_model", "gpt-5.4-mini")
        self._local_llm_reasoning_effort = self._config.get("llm_reasoning_effort", "high")
        hermes_home = Path(kwargs.get("hermes_home") or Path.home() / ".hermes")
        local_root = hermes_home / "mem0-local"
        local_root.mkdir(parents=True, exist_ok=True)
        self._local_qdrant_path = str(local_root / "qdrant")
        self._local_history_db_path = str(local_root / "history.db")
        self._session_id = session_id or ""
        self._platform = kwargs.get("platform", "")
        self._user_id = kwargs.get("user_id") or self._config.get("user_id", "hermes-user")
        self._agent_id = (
            kwargs.get("agent_identity")
            or self._config.get("agent_id", "hermes")
        )
        self._run_id = session_id or self._config.get("run_id", "")
        self._rerank = self._config.get("rerank", True)

    def _base_identity_filters(self) -> Dict[str, Any]:
        return {"user_id": self._user_id, "agent_id": self._agent_id}

    def _effective_run_id(self, session_id: str = "") -> str:
        return session_id or self._run_id or self._session_id

    def _recall_filter_candidates(self, *, session_id: str = "") -> List[Dict[str, Any]]:
        """Route B recall scope: prefer run-local, then agent, then user."""
        filters = []
        run_id = self._effective_run_id(session_id=session_id)
        if run_id:
            filters.append({
                "user_id": self._user_id,
                "agent_id": self._agent_id,
                "run_id": run_id,
            })
        filters.append(self._base_identity_filters())
        filters.append({"user_id": self._user_id})
        unique = []
        seen = set()
        for item in filters:
            key = tuple(sorted(item.items()))
            if key not in seen:
                seen.add(key)
                unique.append(item)
        return unique

    def _read_filters(self, *, session_id: str = "") -> Dict[str, Any]:
        """Legacy compatibility helper kept user-only; Route B recall uses candidates."""
        return {"user_id": self._user_id}

    def _recall_filters(self, *, session_id: str = "") -> Dict[str, Any]:
        """Most-specific Route B recall scope."""
        return self._recall_filter_candidates(session_id=session_id)[0]

    def _sync_write_filters(self, *, session_id: str = "") -> Dict[str, Any]:
        """Post-turn and delegation writes use user + agent + run."""
        filters = self._base_identity_filters()
        run_id = self._effective_run_id(session_id=session_id)
        if run_id:
            filters["run_id"] = run_id
        return filters

    def _explicit_write_filters(self) -> Dict[str, Any]:
        """Explicit memory writes are durable across runs in the MVP."""
        return self._base_identity_filters()

    def _write_filters(self) -> Dict[str, Any]:
        """Backward-compatible alias for older tests/callers."""
        return self._explicit_write_filters()

    def _session_write_filters(self) -> Dict[str, Any]:
        """Session-end summaries stay at agent scope; run_id remains in content."""
        return self._base_identity_filters()

    @staticmethod
    def _unwrap_results(response: Any) -> list:
        """Normalize Mem0 API response — v2 wraps results in {"results": [...]}"""
        if isinstance(response, dict):
            return response.get("results", [])
        if isinstance(response, list):
            return response
        return []

    @staticmethod
    def _scope_kwargs(filters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "user_id": filters.get("user_id"),
            "agent_id": filters.get("agent_id"),
            "run_id": filters.get("run_id"),
        }

    def system_prompt_block(self) -> str:
        mode_label = "platform" if self._backend_mode == _PLATFORM_MODE else "local"
        return (
            "# Mem0 Memory\n"
            f"Active ({mode_label}). User: {self._user_id}. Agent: {self._agent_id}. "
            f"Run: {self._run_id or 'none'}.\n"
            "Use mem0_search to find memories, mem0_conclude to store facts, "
            "mem0_profile for a full overview."
        )

    def _merge_results(self, responses: List[Any], *, limit: int) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen = set()
        for response in responses:
            for item in self._unwrap_results(response):
                if not isinstance(item, dict):
                    continue
                key = item.get("id") or item.get("memory_id") or item.get("memory")
                if not key or key in seen:
                    continue
                seen.add(key)
                merged.append(item)
                if len(merged) >= limit:
                    return merged
        return merged

    def _search_across_scopes(
        self,
        query: str,
        *,
        top_k: int,
        rerank: bool,
        session_id: str = "",
    ) -> List[Dict[str, Any]]:
        client = self._get_client()
        responses = []
        for filters in self._recall_filter_candidates(session_id=session_id):
            scope_kwargs = self._scope_kwargs(filters)
            if self._backend_mode == _LOCAL_MODE:
                responses.append(client.search(
                    query=query,
                    limit=top_k,
                    rerank=rerank,
                    **scope_kwargs,
                ))
            else:
                responses.append(client.search(
                    query=query,
                    filters=filters,
                    rerank=rerank,
                    top_k=top_k,
                ))
        return self._merge_results(responses, limit=top_k)

    def _get_all_across_scopes(self, *, session_id: str = "") -> List[Dict[str, Any]]:
        client = self._get_client()
        responses = []
        for filters in self._recall_filter_candidates(session_id=session_id):
            scope_kwargs = self._scope_kwargs(filters)
            try:
                if self._backend_mode == _LOCAL_MODE:
                    responses.append(client.get_all(limit=100, **scope_kwargs))
                else:
                    responses.append(client.get_all(filters=filters))
            except TypeError:
                break
        return self._merge_results(responses, limit=100)

    def _add_messages(self, messages: List[Dict[str, str]], *, infer: Optional[bool] = None, **filters) -> None:
        client = self._get_client()
        if self._backend_mode == _LOCAL_MODE:
            kwargs = self._scope_kwargs(filters)
            if infer is not None:
                kwargs["infer"] = infer
            client.add(messages, **kwargs)
            return
        kwargs = dict(filters)
        if infer is not None:
            kwargs["infer"] = infer
        client.add(messages, **kwargs)

    def _delete_memory_by_id(self, client: Any, memory_id: str) -> bool:
        for kwargs in ({"memory_id": memory_id}, {"id": memory_id}):
            try:
                client.delete(**kwargs)
                return True
            except TypeError:
                continue
            except Exception as exc:
                logger.debug("Mem0 delete(%s) failed: %s", kwargs, exc)
                return False
        try:
            client.delete(memory_id)
            return True
        except Exception as exc:
            logger.debug("Mem0 delete(%s) failed: %s", memory_id, exc)
            return False

    def _best_effort_delete(self, content: str) -> None:
        if not content:
            return
        client = self._get_client()
        found = []
        try:
            if self._backend_mode == _LOCAL_MODE:
                found = self._unwrap_results(client.search(
                    query=content,
                    limit=10,
                    rerank=False,
                    **self._scope_kwargs(self._explicit_write_filters()),
                ))
            else:
                found = self._unwrap_results(client.search(
                    query=content,
                    filters=self._explicit_write_filters(),
                    rerank=False,
                    top_k=10,
                ))
        except Exception as exc:
            logger.debug("Mem0 delete search failed: %s", exc)
        deleted = False
        for item in found:
            memory_id = item.get("id") or item.get("memory_id")
            if memory_id:
                deleted = self._delete_memory_by_id(client, str(memory_id)) or deleted
        if deleted:
            return
        if self._backend_mode == _LOCAL_MODE:
            return
        for kwargs in (
            {"query": content, "filters": self._explicit_write_filters()},
            {"memory": content, "filters": self._explicit_write_filters()},
        ):
            try:
                client.delete(**kwargs)
                return
            except TypeError:
                continue
            except Exception as exc:
                logger.debug("Mem0 delete fallback failed: %s", exc)


    @staticmethod
    def _select_messages(messages: List[Dict[str, Any]], *, limit: int = 8) -> List[Dict[str, str]]:
        selected: List[Dict[str, str]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role not in {"user", "assistant", "system"} or not content:
                continue
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            text = text.strip()
            if not text:
                continue
            selected.append({"role": role, "content": text})
        return selected[-limit:]

    def _preservation_text(
        self,
        messages: List[Dict[str, Any]],
        *,
        label: str,
        session_id: str = "",
    ) -> str:
        selected = self._select_messages(messages, limit=6)
        if not selected:
            return ""
        run_id = self._effective_run_id(session_id=session_id)
        lines = [
            f"- {item['role']}: {item['content'][:240]}"
            for item in selected
        ]
        return (
            f"## Mem0 {label}\n"
            f"user_id={self._user_id} agent_id={self._agent_id} run_id={run_id or 'none'}\n"
            + "\n".join(lines)
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=3.0)
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
        if not result:
            return ""
        return f"## Mem0 Memory\n{result}"

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self._is_breaker_open():
            return

        def _run():
            try:
                results = self._search_across_scopes(
                    query,
                    top_k=5,
                    rerank=self._rerank,
                    session_id=session_id,
                )
                if results:
                    lines = [r.get("memory", "") for r in results if r.get("memory")]
                    with self._prefetch_lock:
                        self._prefetch_result = "\n".join(f"- {l}" for l in lines)
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.debug("Mem0 prefetch failed: %s", e)

        self._prefetch_thread = threading.Thread(target=_run, daemon=True, name="mem0-prefetch")
        self._prefetch_thread.start()

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """Send the turn to Mem0 for server-side fact extraction (non-blocking)."""
        if self._is_breaker_open():
            return

        def _sync():
            try:
                client = self._get_client()
                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ]
                client.add(messages, **self._sync_write_filters(session_id=session_id))
                self._record_success()
            except Exception as e:
                self._record_failure()
                logger.warning("Mem0 sync failed: %s", e)

        # Wait for any previous sync before starting a new one
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=5.0)

        self._sync_thread = threading.Thread(target=_sync, daemon=True, name="mem0-sync")
        self._sync_thread.start()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [PROFILE_SCHEMA, SEARCH_SCHEMA, CONCLUDE_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if self._is_breaker_open():
            return json.dumps({
                "error": "Mem0 API temporarily unavailable (multiple consecutive failures). Will retry automatically."
            })

        session_id = kwargs.get("session_id", "")

        try:
            client = self._get_client()
        except Exception as e:
            return tool_error(str(e))

        if tool_name == "mem0_profile":
            try:
                memories = self._get_all_across_scopes(session_id=session_id)
                self._record_success()
                if not memories:
                    return json.dumps({"result": "No memories stored yet."})
                lines = [m.get("memory", "") for m in memories if m.get("memory")]
                return json.dumps({"result": "\n".join(lines), "count": len(lines)})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Failed to fetch profile: {e}")

        elif tool_name == "mem0_search":
            query = args.get("query", "")
            if not query:
                return tool_error("Missing required parameter: query")
            rerank = args.get("rerank", False)
            top_k = min(int(args.get("top_k", 10)), 50)
            try:
                results = self._search_across_scopes(
                    query,
                    top_k=top_k,
                    rerank=rerank,
                    session_id=session_id,
                )
                self._record_success()
                if not results:
                    return json.dumps({"result": "No relevant memories found."})
                items = [{"memory": r.get("memory", ""), "score": r.get("score", 0)} for r in results]
                return json.dumps({"results": items, "count": len(items)})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Search failed: {e}")

        elif tool_name == "mem0_conclude":
            conclusion = args.get("conclusion", "")
            if not conclusion:
                return tool_error("Missing required parameter: conclusion")
            try:
                self._add_messages(
                    [{"role": "user", "content": conclusion}],
                    **self._explicit_write_filters(),
                    infer=False,
                )
                self._record_success()
                return json.dumps({"result": "Fact stored."})
            except Exception as e:
                self._record_failure()
                return tool_error(f"Failed to store: {e}")

        return tool_error(f"Unknown tool: {tool_name}")

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        *,
        old_text: str = "",
        session_id: str = "",
        **kwargs,
    ) -> None:
        if self._is_breaker_open():
            return
        try:
            if action == "remove":
                if not old_text:
                    return
                self._best_effort_delete(old_text)
            elif action == "replace":
                if not old_text or not content:
                    return
                self._best_effort_delete(old_text)
                self._add_messages(
                    [{"role": "user", "content": f"[{target}] {content}"}],
                    infer=False,
                    **self._explicit_write_filters(),
                )
            elif action == "add":
                if not content:
                    return
                self._add_messages(
                    [{"role": "user", "content": f"[{target}] {content}"}],
                    infer=False,
                    **self._explicit_write_filters(),
                )
            self._record_success()
        except Exception as exc:
            self._record_failure()
            logger.debug("Mem0 on_memory_write failed: %s", exc)

    def on_pre_compress(self, messages: List[Dict[str, Any]], *, session_id: str = "", **kwargs) -> str:
        return self._preservation_text(messages, label="Preservation", session_id=session_id)

    def on_session_end(self, messages: List[Dict[str, Any]], *, session_id: str = "", **kwargs) -> None:
        if self._is_breaker_open():
            return
        selected = self._select_messages(messages, limit=8)
        if not selected:
            return
        recap = self._preservation_text(messages, label="Session End", session_id=session_id)
        try:
            self._add_messages(
                [{"role": "system", "content": recap}],
                infer=False,
                **self._session_write_filters(),
            )
            self._record_success()
        except Exception as exc:
            self._record_failure()
            logger.debug("Mem0 on_session_end failed: %s", exc)

    def on_delegation(
        self,
        task: str,
        result: str,
        *,
        child_session_id: str = "",
        session_id: str = "",
        **kwargs,
    ) -> None:
        if self._is_breaker_open() or (not task and not result):
            return
        content = (
            "Delegation outcome\n"
            f"task: {task or '(empty)'}\n"
            f"result: {result or '(empty)'}\n"
            f"child_session_id: {child_session_id or 'none'}"
        )
        try:
            self._add_messages(
                [{"role": "system", "content": content}],
                infer=False,
                **self._sync_write_filters(session_id=session_id),
            )
            self._record_success()
        except Exception as exc:
            self._record_failure()
            logger.debug("Mem0 on_delegation failed: %s", exc)

    def shutdown(self) -> None:
        for t in (self._prefetch_thread, self._sync_thread):
            if t and t.is_alive():
                t.join(timeout=5.0)
        with self._client_lock:
            self._client = None


def register(ctx) -> None:
    """Register Mem0 as a memory provider plugin."""
    ctx.register_memory_provider(Mem0MemoryProvider())
