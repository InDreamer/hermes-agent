"""Route B MVP tests for the mem0 memory provider."""

from __future__ import annotations

from plugins.memory.mem0 import Mem0MemoryProvider


class FakeMem0Client:
    def __init__(self):
        self.add_calls = []
        self.search_calls = []
        self.get_all_calls = []
        self.delete_calls = []
        self.search_results = {"results": []}
        self.get_all_results = {"results": []}

    def add(self, messages, **kwargs):
        self.add_calls.append({"messages": messages, **kwargs})

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return self.search_results

    def get_all(self, **kwargs):
        self.get_all_calls.append(kwargs)
        return self.get_all_results

    def delete(self, *args, **kwargs):
        self.delete_calls.append({"args": args, "kwargs": kwargs})


def _make_provider(monkeypatch, client: FakeMem0Client) -> Mem0MemoryProvider:
    provider = Mem0MemoryProvider()
    provider.initialize(
        session_id="sess-parent",
        user_id="user-42",
        agent_identity="coder",
        platform="cli",
    )
    monkeypatch.setattr(provider, "_get_client", lambda: client)
    return provider


def test_sync_turn_uses_run_scope(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    provider.sync_turn("user turn", "assistant turn", session_id="sess-sync")
    provider._sync_thread.join(timeout=2)

    assert client.add_calls[0]["user_id"] == "user-42"
    assert client.add_calls[0]["agent_id"] == "coder"
    assert client.add_calls[0]["run_id"] == "sess-sync"


def test_on_memory_write_add_and_replace_use_explicit_scope(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    provider.on_memory_write("add", "memory", "remember this")
    provider.on_memory_write(
        "replace",
        "user",
        "new user fact",
        old_text="old user fact",
    )

    assert len(client.add_calls) == 2
    assert client.add_calls[0]["user_id"] == "user-42"
    assert client.add_calls[0]["agent_id"] == "coder"
    assert "run_id" not in client.add_calls[0]
    assert client.add_calls[0]["infer"] is False
    assert client.search_calls[0]["query"] == "old user fact"
    assert client.add_calls[1]["messages"][0]["content"] == "[user] new user fact"
    assert client.delete_calls[0]["kwargs"] == {
        "query": "old user fact",
        "filters": {"user_id": "user-42", "agent_id": "coder"},
    }


def test_on_memory_write_remove_searches_and_deletes(monkeypatch):
    client = FakeMem0Client()
    client.search_results = {"results": [{"id": "mem-1", "memory": "remove me"}]}
    provider = _make_provider(monkeypatch, client)

    provider.on_memory_write("remove", "memory", "", old_text="remove me")

    assert client.search_calls[0]["filters"] == {"user_id": "user-42", "agent_id": "coder"}
    assert client.delete_calls[0]["kwargs"] == {"memory_id": "mem-1"}


def test_on_memory_write_remove_safe_when_delete_capability_is_limited(monkeypatch):
    class DeleteTypeErrorClient(FakeMem0Client):
        def delete(self, *args, **kwargs):
            self.delete_calls.append({"args": args, "kwargs": kwargs})
            raise TypeError("signature mismatch")

    client = DeleteTypeErrorClient()
    provider = _make_provider(monkeypatch, client)

    provider.on_memory_write("remove", "memory", "", old_text="missing delete path")

    assert client.search_calls
    assert client.delete_calls


def test_on_pre_compress_returns_preservation_text(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    result = provider.on_pre_compress([
        {"role": "user", "content": "I prefer concise answers."},
        {"role": "assistant", "content": "Understood."},
    ])

    assert "Mem0 Preservation" in result
    assert "I prefer concise answers." in result
    assert "run_id=sess-parent" in result


def test_on_pre_compress_uses_current_session_scope_when_overridden(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    result = provider.on_pre_compress(
        [{"role": "user", "content": "I prefer concise answers."}],
        session_id="sess-rotated",
    )

    assert "run_id=sess-rotated" in result


def test_on_session_end_writes_stable_recap(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    provider.on_session_end([
        {"role": "user", "content": "Ship Route B only."},
        {"role": "assistant", "content": "Focusing on mem0 MVP."},
    ])

    assert len(client.add_calls) == 1
    call = client.add_calls[0]
    assert call["user_id"] == "user-42"
    assert call["agent_id"] == "coder"
    assert "run_id" not in call
    assert "Mem0 Session End" in call["messages"][0]["content"]


def test_on_session_end_embeds_current_session_scope_when_overridden(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    provider.on_session_end(
        [
            {"role": "user", "content": "Ship Route B only."},
            {"role": "assistant", "content": "Focusing on mem0 MVP."},
        ],
        session_id="sess-rotated",
    )

    assert "run_id=sess-rotated" in client.add_calls[0]["messages"][0]["content"]


def test_on_delegation_writes_searchable_record(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    provider.on_delegation("inspect failing tests", "found run-scope bug", child_session_id="child-1")

    assert len(client.add_calls) == 1
    call = client.add_calls[0]
    assert call["user_id"] == "user-42"
    assert call["agent_id"] == "coder"
    assert call["run_id"] == "sess-parent"
    assert "inspect failing tests" in call["messages"][0]["content"]
    assert "child-1" in call["messages"][0]["content"]


def test_on_delegation_uses_current_session_scope_when_overridden(monkeypatch):
    client = FakeMem0Client()
    provider = _make_provider(monkeypatch, client)

    provider.on_delegation(
        "inspect failing tests",
        "found run-scope bug",
        child_session_id="child-1",
        session_id="sess-rotated",
    )

    assert client.add_calls[0]["run_id"] == "sess-rotated"


def test_search_prefers_run_scope_before_fallbacks(monkeypatch):
    client = FakeMem0Client()
    client.search_results = {"results": [{"memory": "run scoped fact", "score": 0.9}]}
    provider = _make_provider(monkeypatch, client)

    result = provider.handle_tool_call("mem0_search", {"query": "fact", "top_k": 3})

    assert "run scoped fact" in result
    assert client.search_calls[0]["filters"] == {
        "user_id": "user-42",
        "agent_id": "coder",
        "run_id": "sess-parent",
    }
    assert client.search_calls[1]["filters"] == {"user_id": "user-42", "agent_id": "coder"}
    assert client.search_calls[2]["filters"] == {"user_id": "user-42"}


def test_search_uses_current_session_scope_when_provided(monkeypatch):
    client = FakeMem0Client()
    client.search_results = {"results": [{"memory": "rotated fact", "score": 0.9}]}
    provider = _make_provider(monkeypatch, client)

    result = provider.handle_tool_call(
        "mem0_search",
        {"query": "fact", "top_k": 3},
        session_id="sess-rotated",
    )

    assert "rotated fact" in result
    assert client.search_calls[0]["filters"] == {
        "user_id": "user-42",
        "agent_id": "coder",
        "run_id": "sess-rotated",
    }


def test_profile_uses_current_session_scope_when_provided(monkeypatch):
    client = FakeMem0Client()
    client.get_all_results = {"results": [{"id": "mem-1", "memory": "rotated fact"}]}
    provider = _make_provider(monkeypatch, client)

    result = provider.handle_tool_call("mem0_profile", {}, session_id="sess-rotated")

    assert "rotated fact" in result
    assert client.get_all_calls[0]["filters"] == {
        "user_id": "user-42",
        "agent_id": "coder",
        "run_id": "sess-rotated",
    }
