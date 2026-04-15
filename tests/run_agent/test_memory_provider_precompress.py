"""Focused tests for memory provider pre-compression integration."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from run_agent import AIAgent


def _make_tool_defs(*names: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]


def _make_agent() -> AIAgent:
    with (
        patch("run_agent.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            session_id="session-precompress",
        )
    agent.client = MagicMock()
    return agent


def _build_test_compressor():
    compressor = MagicMock()
    compressor.protect_first_n = 1
    compressor.threshold_tokens = 1000
    compressor.compression_count = 0
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor.compress.return_value = []
    return compressor


def test_precompress_memory_context_is_injected_into_compression_input():
    agent = _make_agent()
    agent._memory_manager = MagicMock()
    agent._memory_manager.on_pre_compress.return_value = "remember this detail"
    agent.context_compressor = _build_test_compressor()
    agent._session_db = None
    agent._todo_store = SimpleNamespace(format_for_injection=lambda: "")

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "old user message"},
        {"role": "assistant", "content": "old assistant message"},
        {"role": "user", "content": "latest user message"},
    ]

    with (
        patch.object(agent, "flush_memories"),
        patch.object(agent, "_invalidate_system_prompt"),
        patch.object(agent, "_build_system_prompt", return_value="rebuilt prompt"),
        patch("run_agent.estimate_tokens_rough", return_value=0),
        patch("run_agent.estimate_messages_tokens_rough", return_value=0),
    ):
        compressed, new_system_prompt = agent._compress_context(messages, "system prompt")

    compression_messages = agent.context_compressor.compress.call_args.args[0]
    assert compressed == []
    assert new_system_prompt == "rebuilt prompt"
    assert len(compression_messages) == len(messages) + 1
    assert compression_messages[1]["role"] == "system"
    assert "Memory provider pre-compression context" in compression_messages[1]["content"]
    assert "remember this detail" in compression_messages[1]["content"]
    assert len(messages) == 4


def test_precompress_forwards_current_session_after_rotation():
    agent = _make_agent()
    agent._memory_manager = MagicMock()
    agent._memory_manager.on_pre_compress.return_value = "remember this detail"
    agent.context_compressor = _build_test_compressor()
    agent._session_db = None
    agent._todo_store = SimpleNamespace(format_for_injection=lambda: "")
    agent.session_id = "session-rotated"

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "old user message"},
        {"role": "assistant", "content": "old assistant message"},
        {"role": "user", "content": "latest user message"},
    ]

    with (
        patch.object(agent, "flush_memories"),
        patch.object(agent, "_invalidate_system_prompt"),
        patch.object(agent, "_build_system_prompt", return_value="rebuilt prompt"),
        patch("run_agent.estimate_tokens_rough", return_value=0),
        patch("run_agent.estimate_messages_tokens_rough", return_value=0),
    ):
        agent._compress_context(messages, "system prompt")

    agent._memory_manager.on_pre_compress.assert_called_once_with(
        messages,
        session_id="session-rotated",
    )


def test_precompress_without_memory_provider_keeps_original_messages():
    agent = _make_agent()
    agent._memory_manager = None
    agent.context_compressor = _build_test_compressor()
    agent._session_db = None
    agent._todo_store = SimpleNamespace(format_for_injection=lambda: "")

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "old user message"},
        {"role": "assistant", "content": "old assistant message"},
        {"role": "user", "content": "latest user message"},
    ]

    with (
        patch.object(agent, "flush_memories"),
        patch.object(agent, "_invalidate_system_prompt"),
        patch.object(agent, "_build_system_prompt", return_value="rebuilt prompt"),
        patch("run_agent.estimate_tokens_rough", return_value=0),
        patch("run_agent.estimate_messages_tokens_rough", return_value=0),
    ):
        agent._compress_context(messages, "system prompt")

    compression_messages = agent.context_compressor.compress.call_args.args[0]
    assert compression_messages is messages


def test_shutdown_memory_provider_forwards_current_session_after_rotation():
    agent = _make_agent()
    agent._memory_manager = MagicMock()
    agent.context_compressor = MagicMock()
    agent.session_id = "session-rotated"

    messages = [{"role": "user", "content": "bye"}]
    agent.shutdown_memory_provider(messages)

    agent._memory_manager.on_session_end.assert_called_once_with(
        messages,
        session_id="session-rotated",
    )
