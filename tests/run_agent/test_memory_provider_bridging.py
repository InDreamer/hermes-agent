"""Focused run_agent tests for memory provider runtime plumbing."""

import json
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


def _make_agent(*tool_names: str, session_id: str = "session-123") -> AIAgent:
    with (
        patch("run_agent.get_tool_definitions", return_value=_make_tool_defs(*tool_names)),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            session_id=session_id,
        )
    agent.client = MagicMock()
    return agent


def _make_memory_manager() -> MagicMock:
    manager = MagicMock()
    manager.build_system_prompt.return_value = ""
    manager.prefetch_all.return_value = ""
    manager.get_all_tool_schemas.return_value = []
    manager.get_all_tool_names.return_value = set()
    manager.has_tool.return_value = False
    return manager


def _mock_tool_call(name: str, arguments: dict, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def _mock_response(*, content: str = "done", tool_calls=None, finish_reason: str = "stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def test_run_conversation_passes_session_id_to_memory_manager_runtime_calls():
    agent = _make_agent("web_search", session_id="session-runtime")
    agent._memory_manager = _make_memory_manager()
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="final answer"),
    ]

    result = agent.run_conversation("hello memory")

    assert result["final_response"] == "final answer"
    agent._memory_manager.prefetch_all.assert_called_once_with(
        "hello memory",
        session_id="session-runtime",
    )
    agent._memory_manager.sync_all.assert_called_once_with(
        "hello memory",
        "final answer",
        session_id="session-runtime",
    )
    agent._memory_manager.queue_prefetch_all.assert_called_once_with(
        "hello memory",
        session_id="session-runtime",
    )


def test_memory_remove_bridge_notifies_memory_manager():
    agent = _make_agent("memory", session_id="session-bridge")
    agent._memory_manager = _make_memory_manager()
    agent.client.chat.completions.create.side_effect = [
        _mock_response(
            tool_calls=[
                _mock_tool_call(
                    "memory",
                    {
                        "action": "remove",
                        "target": "memory",
                        "old_text": "stale fact",
                    },
                )
            ],
            finish_reason="tool_calls",
        ),
        _mock_response(content="done"),
    ]

    with patch("tools.memory_tool.memory_tool", return_value=json.dumps({"success": True})):
        result = agent.run_conversation("remove that")

    assert result["final_response"] == "done"
    agent._memory_manager.on_memory_write.assert_called_once_with(
        "remove",
        "memory",
        "",
        old_text="stale fact",
        session_id="session-bridge",
    )


def test_memory_replace_bridge_notifies_memory_manager_with_old_and_new_text():
    agent = _make_agent("memory", session_id="session-bridge")
    agent._memory_manager = _make_memory_manager()
    agent.client.chat.completions.create.side_effect = [
        _mock_response(
            tool_calls=[
                _mock_tool_call(
                    "memory",
                    {
                        "action": "replace",
                        "target": "user",
                        "old_text": "likes long answers",
                        "content": "likes concise answers",
                    },
                )
            ],
            finish_reason="tool_calls",
        ),
        _mock_response(content="done"),
    ]

    with patch("tools.memory_tool.memory_tool", return_value=json.dumps({"success": True})):
        result = agent.run_conversation("update that")

    assert result["final_response"] == "done"
    agent._memory_manager.on_memory_write.assert_called_once_with(
        "replace",
        "user",
        "likes concise answers",
        old_text="likes long answers",
        session_id="session-bridge",
    )


def test_memory_bridge_skips_external_mirror_when_builtin_write_fails():
    agent = _make_agent("memory", session_id="session-bridge")
    agent._memory_manager = _make_memory_manager()
    agent.client.chat.completions.create.side_effect = [
        _mock_response(
            tool_calls=[
                _mock_tool_call(
                    "memory",
                    {
                        "action": "remove",
                        "target": "memory",
                        "old_text": "missing fact",
                    },
                )
            ],
            finish_reason="tool_calls",
        ),
        _mock_response(content="done"),
    ]

    with patch(
        "tools.memory_tool.memory_tool",
        return_value=json.dumps({"success": False, "error": "No entry matched 'missing fact'."}),
    ):
        result = agent.run_conversation("remove that")

    assert result["final_response"] == "done"
    agent._memory_manager.on_memory_write.assert_not_called()


def test_memory_provider_tool_reads_follow_current_session_after_rotation():
    agent = _make_agent("mem0_search", session_id="session-original")
    agent._memory_manager = _make_memory_manager()
    agent._memory_manager.has_tool.side_effect = lambda name: name == "mem0_search"
    agent._memory_manager.handle_tool_call.return_value = json.dumps({"result": "run scoped"})
    agent.session_id = "session-rotated"
    agent.client.chat.completions.create.side_effect = [
        _mock_response(
            tool_calls=[_mock_tool_call("mem0_search", {"query": "fact"})],
            finish_reason="tool_calls",
        ),
        _mock_response(content="done"),
    ]

    result = agent.run_conversation("find it")

    assert result["final_response"] == "done"
    agent._memory_manager.handle_tool_call.assert_called_once_with(
        "mem0_search",
        {"query": "fact"},
        session_id="session-rotated",
    )
