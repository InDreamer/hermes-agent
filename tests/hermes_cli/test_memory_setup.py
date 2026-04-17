"""Tests for hermes_cli.memory_setup."""

from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace

import hermes_cli.config as config_mod
import hermes_cli.memory_setup as memory_setup
from plugins.memory.mem0 import Mem0MemoryProvider


_DEF_CODEX_DEFAULTS = {
    "api_key": "",
    "base_url": "",
    "model": "gpt-5.4-mini",
    "reasoning_effort": "high",
}


def _configure_mem0_setup(monkeypatch, tmp_path, *, config_state=None):
    home = tmp_path / ".hermes"
    home.mkdir()
    state = config_state or {"memory": {}}
    provider = Mem0MemoryProvider()

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(memory_setup, "get_hermes_home", lambda: home)
    monkeypatch.setattr(memory_setup, "display_hermes_home", lambda: "$HERMES_HOME")
    monkeypatch.setattr(memory_setup, "_install_dependencies", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(config_mod, "load_config", lambda: state)
    monkeypatch.setattr(config_mod, "save_config", lambda config: state.update(config))
    monkeypatch.setattr(memory_setup, "_get_available_providers", lambda: [("mem0", "API key / local", provider)])
    monkeypatch.setattr("plugins.memory.mem0._load_codex_defaults", lambda: dict(_DEF_CODEX_DEFAULTS))

    return home, state, provider



def test_cmd_setup_mem0_platform_mode_only_prompts_for_platform_key(monkeypatch, tmp_path):
    home, state, _provider = _configure_mem0_setup(monkeypatch, tmp_path)
    selections = iter([0, 0])
    prompts: list[str] = []

    monkeypatch.setattr(memory_setup, "_curses_select", lambda *_args, **_kwargs: next(selections))

    def fake_prompt(label, default=None, secret=False):
        prompts.append(label)
        if "Platform API key" in label:
            return "mem0-platform-key"
        return default or ""

    monkeypatch.setattr(memory_setup, "_prompt", fake_prompt)

    memory_setup.cmd_setup(Namespace())

    saved = json.loads((home / "mem0.json").read_text(encoding="utf-8"))
    env_text = (home / ".env").read_text(encoding="utf-8")

    assert state["memory"]["provider"] == "mem0"
    assert saved == {"mode": "platform"}
    assert "MEM0_API_KEY=mem0-platform-key" in env_text
    assert any("Platform API key" in label for label in prompts)
    assert not any("Local mode" in label for label in prompts)



def test_cmd_setup_mem0_local_mode_only_prompts_for_local_fields(monkeypatch, tmp_path):
    home, state, _provider = _configure_mem0_setup(monkeypatch, tmp_path)
    selections = iter([0, 1, 2])
    prompts: list[str] = []

    monkeypatch.setattr(memory_setup, "_curses_select", lambda *_args, **_kwargs: next(selections))

    def fake_prompt(label, default=None, secret=False):
        prompts.append(label)
        if "LLM API key" in label:
            return "mem0-local-key"
        if "LLM model" in label:
            return "gpt-5.4-mini"
        if "base URL" in label:
            return "http://localhost:1234/v1"
        return default or ""

    monkeypatch.setattr(memory_setup, "_prompt", fake_prompt)

    memory_setup.cmd_setup(Namespace())

    saved = json.loads((home / "mem0.json").read_text(encoding="utf-8"))
    env_text = (home / ".env").read_text(encoding="utf-8")

    assert state["memory"]["provider"] == "mem0"
    assert saved["mode"] == "local"
    assert saved["llm_model"] == "gpt-5.4-mini"
    assert saved["llm_reasoning_effort"] == "high"
    assert saved["llm_base_url"] == "http://localhost:1234/v1"
    assert "MEM0_LLM_API_KEY=mem0-local-key" in env_text
    assert "MEM0_API_KEY=" not in env_text
    assert any("Local mode LLM API key" in label for label in prompts)
    assert any("Local mode LLM model" in label for label in prompts)

    assert not any("Platform API key" in label for label in prompts)



def test_cmd_status_shows_mem0_local_details_without_secret(monkeypatch, tmp_path):
    home, _state, provider = _configure_mem0_setup(
        monkeypatch,
        tmp_path,
        config_state={"memory": {"provider": "mem0"}},
    )
    (home / ".env").write_text("OPENAI_API_KEY=super-secret-key\n", encoding="utf-8")
    (home / "mem0.json").write_text(
        json.dumps(
            {
                "mode": "local",
                "user_id": "user-42",
                "agent_id": "coder",
                "llm_model": "gpt-5.4-mini",
                "llm_reasoning_effort": "high",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("plugins.memory.mem0._mem0_package_installed", lambda: True)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        memory_setup.cmd_status(Namespace())
    out = buf.getvalue()

    assert provider.is_available() is True
    assert "resolved mode: local" in out
    assert "user_id: user-42" in out
    assert "agent_id: coder" in out
    assert "local LLM auth: configured ✓ (OPENAI_API_KEY)" in out
    assert "mem0ai package: installed ✓" in out
    assert "config: $HERMES_HOME/mem0.json" in out
    assert "local storage: $HERMES_HOME/mem0-local" in out
    assert "super-secret-key" not in out
