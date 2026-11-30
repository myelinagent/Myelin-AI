"""The MCP server that exposes Myelin as memory for an assistant."""

from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from myelin import MemoryClient, __version__
from myelin.serve import mcp


@pytest.fixture
def server():
    client = MemoryClient(user_id="t", cite_learning=True)
    yield mcp.MemoryServer(client)
    client.close()


def _request(server, method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return server.handle(message)


def _recall_id(text):
    return text.split("recall_id: ")[1].split(".")[0]


def _call(server, tool_name, /, **arguments):
    reply = _request(server, "tools/call", {"name": tool_name, "arguments": arguments})
    result = reply["result"]
    return result["content"][0]["text"], result["isError"]


def test_initialize_echoes_a_known_protocol_version_and_names_the_server(server):
    result = _request(server, "initialize", {"protocolVersion": "2024-11-05"})["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["capabilities"] == {"tools": {}}
    assert result["serverInfo"] == {"name": "myelin-ai", "version": __version__}
    assert "recall" in result["instructions"]

    newest = _request(server, "initialize", {"protocolVersion": "1999-01-01"})["result"]
    assert newest["protocolVersion"] == mcp.PROTOCOL_VERSIONS[0]


def test_tools_are_listed_with_schemas(server):
    tools = _request(server, "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == [
        "remember", "recall", "mark_used", "forget", "memory_stats",
        "entity", "neighbors", "flag",
    ]
    for tool in tools:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"


def test_notifications_get_no_reply_and_unknown_methods_an_error(server):
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert _request(server, "ping")["result"] == {}
    assert _request(server, "resources/list")["error"]["code"] == -32601


def test_remember_then_recall_then_forget(server):
    text, error = _call(server, "remember", content="Priya prefers tabs over spaces.")
    assert not error and text.startswith("Remembered (id ")
    _call(server, "remember", content="The staging database is called heron.")

    text, error = _call(server, "recall", query="What does Priya prefer?")
    assert not error
    assert "[1] " in text and "Priya prefers tabs over spaces." in text
    assert _recall_id(text).startswith("r")

    memory_id = text.split("Memory ids:\n[1] ")[1].split("\n")[0]
    assert _call(server, "forget", memory_id=memory_id) == ("Forgotten.", False)
    assert _call(server, "recall", query="Priya tabs") == ("No memories match.", False)
    text, error = _call(server, "forget", memory_id=memory_id)
    assert error and "no memory" in text


def test_mark_used_records_what_the_answer_relied_on(server):
    _call(server, "remember", content="Deploys go out on Tuesday mornings.")
    _call(server, "remember", content="Deploys need two approvals.")
    text, _ = _call(server, "recall", query="deploys")
    assert "[2] " in text
    recall_id = _recall_id(text)

    assert _call(server, "mark_used", recall_id=recall_id, used=[1]) == (
        "Recorded: 1 used, 1 not used.", False,
    )
    counted = server.client.cite_telemetry
    assert counted["cite_learning_enabled"]

    text, error = _call(server, "mark_used", recall_id=recall_id, used=[3])
    assert error and "1 to 2" in text
    text, error = _call(server, "mark_used", recall_id="nope", used=[])
    assert error and "unknown recall_id" in text


def test_bad_arguments_are_reported_to_the_model_not_raised(server):
    assert _call(server, "remember", content="   ") == ("content is empty", True)
    assert _call(server, "recall", query="")[1] is True
    assert _call(server, "remember", content="x", importance=2)[1] is True
    assert _call(server, "remember", content="x", importance="high")[1] is True
    text, error = _call(server, "no_such_tool")
    assert error and "unknown tool" in text


def test_stats_count_and_search_mode(server):
    _call(server, "remember", content="One thing.")
    text, error = _call(server, "memory_stats")
    assert not error
    assert text == "1 memories. Graph: 0 entities, 0 edges, 0 open flags. Search: lexical (words)."


def test_only_recent_recalls_are_kept(server):
    _call(server, "remember", content="Nadia runs the weekly planning meeting.")
    ids = [
        _recall_id(_call(server, "recall", query="planning meeting")[0])
        for _ in range(mcp.RECALLS_KEPT + 1)
    ]
    assert len(set(ids)) == len(ids)
    assert _call(server, "mark_used", recall_id=ids[0], used=[])[1] is True
    assert _call(server, "mark_used", recall_id=ids[-1], used=[1])[1] is False


def test_serve_reads_lines_and_survives_garbage(server):
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        "",
        "not json",
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps([{"jsonrpc": "2.0", "id": 2, "method": "ping"}, 7]),
    ]
    out = io.StringIO()
    mcp.serve(server, io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, None, 2]
    assert replies[1]["error"]["code"] == -32700


def test_the_command_keeps_memories_between_runs(tmp_path):
    db = tmp_path / "nested" / "memory.db"

    def run(*messages):
        done = subprocess.run(
            [sys.executable, "-m", "myelin.serve.mcp", "--db-path", str(db), "--no-embedder"],
            input="".join(json.dumps(m) + "\n" for m in messages),
            capture_output=True, text=True, timeout=60, check=True,
        )
        return [json.loads(line) for line in done.stdout.splitlines()]

    def call(name, **arguments):
        return {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": name, "arguments": arguments}}

    run(call("remember", content="Omar's team ships from the release branch."))
    (reply,) = run(call("recall", query="Where does Omar's team ship from?"))
    assert "release branch" in reply["result"]["content"][0]["text"]


def test_tools_are_scoped_to_one_user():
    client = MemoryClient(user_id="shared", cite_learning=True)
    try:
        ana = mcp.MemoryServer(client, user_id="ana")
        ben = mcp.MemoryServer(client, user_id="ben")
        _call(ana, "remember", content="Ana keeps the release notes in Notion.")
        assert _call(ben, "recall", query="release notes") == ("No memories match.", False)
        assert _call(ben, "memory_stats")[0].startswith("0 memories")

        text, _ = _call(ana, "recall", query="release notes")
        memory_id = text.split("Memory ids:\n[1] ")[1].split("\n")[0]
        # Another user cannot forget it, and is told only that it is not there.
        text, error = _call(ben, "forget", memory_id=memory_id)
        assert error and "no memory" in text
        assert _call(ana, "forget", memory_id=memory_id) == ("Forgotten.", False)
    finally:
        client.close()


def test_memories_are_tagged_with_the_agent_that_stored_them():
    client = MemoryClient(user_id="t")
    try:
        named = mcp.MemoryServer(client, source="My Agent!")
        assert named.source == "my-agent"
        _request(named, "initialize", {"clientInfo": {"name": "claude-code"}})
        assert named.source == "my-agent"  # an explicit label wins

        announced = mcp.MemoryServer(client)
        _call(announced, "remember", content="Stored before any client name is known.")
        _request(announced, "initialize", {"clientInfo": {"name": "Claude Code", "version": "2"}})
        _call(announced, "remember", content="Stored after the client introduced itself.")
        text, _ = _call(announced, "recall", query="stored client")
        ids = text.split("Memory ids:\n")[1].split("\n\n")[0].splitlines()
        assert sum("(from claude-code)" in line for line in ids) == 1
        assert sum("(from" not in line for line in ids) == 1
    finally:
        client.close()


def test_the_embedder_flag_picks_the_embedder_without_loading_it():
    from myelin.embedders import NeuralEmbedder, StaticEmbedder
    from myelin.serve.mcp import _embedder

    assert isinstance(_embedder(), StaticEmbedder)
    assert isinstance(_embedder("neural"), NeuralEmbedder)


def test_graph_read_tools_entity_neighbors_isolation_and_stats():
    from datetime import UTC, datetime
    from myelin import Edge, Entity, Mention
    from myelin.backends.sqlite import SqliteBackend

    client = MemoryClient(user_id="shared", cite_learning=True)
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        t0 = datetime(2026, 7, 1, tzinfo=UTC)
        backend.upsert_entity(
            Entity(
                id="person/jane-doe",
                user_id="ana",
                type="person",
                name="Jane Doe",
                summary="Platform lead.",
                page_path="person/jane-doe.md",
                t_valid=t0,
                aliases=("Jane", "J. Doe"),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/jane-roe",
                user_id="ana",
                type="person",
                name="Jane Roe",
                summary="Design lead.",
                page_path="person/jane-roe.md",
                t_valid=t0,
                aliases=("Jane",),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/john-roe",
                user_id="ana",
                type="person",
                name="John Roe",
                summary="Engineering VP.",
                page_path="person/john-roe.md",
                t_valid=t0,
            )
        )
        backend.upsert_edge(
            Edge(
                id="e1",
                user_id="ana",
                src_id="person/jane-doe",
                predicate="reports_to",
                dst_id="person/john-roe",
                origin="stated",
                event_id="ev_3f9a",
                t_valid=t0,
                recorded_at=t0,
            )
        )
        mem = client.add("Jane Doe shipped v2.", user_id="ana")
        backend.add_mentions(
            [Mention(memory_id=mem.id, entity_id="person/jane-doe", user_id="ana", method="alias")]
        )
        backend.add_flag(user_id="ana", target_kind="entity", target_id="person/jane-doe", note="Check title")

        ana = mcp.MemoryServer(client, user_id="ana")
        ben = mcp.MemoryServer(client, user_id="ben")

        # entity lookup by alias returns metadata, grouped links, live mention count
        text, error = _call(ana, "entity", name="J. Doe")
        assert not error
        assert "[person] Jane Doe (person/jane-doe)" in text
        assert "Summary: Platform lead." in text
        assert "Page: person/jane-doe.md" in text
        assert "reports_to" in text and "person/john-roe" in text and "ev_3f9a" in text
        assert "Mentions: 1 live memory" in text

        # Ambiguous alias returns disambiguation list
        amb_text, amb_err = _call(ana, "entity", name="Jane")
        assert not amb_err
        assert "Multiple entities match" in amb_text
        assert "person/jane-doe" in amb_text and "person/jane-roe" in amb_text

        # neighbors formats source, predicate, target, since, evidence
        nb_text, nb_err = _call(ana, "neighbors", entity="person/jane-doe", direction="out", depth=1)
        assert not nb_err
        assert "person/jane-doe -[reports_to]-> person/john-roe" in nb_text
        assert "since 2026-07-01" in nb_text
        assert "evidence ev_3f9a" in nb_text

        # Cross-user entity reads report identically to missing
        ben_ent, ben_err = _call(ben, "entity", name="person/jane-doe")
        missing_ent, miss_err = _call(ana, "entity", name="person/jane-missing")
        assert not ben_err and not miss_err
        assert ben_ent == "No entity matching 'person/jane-doe'."
        assert missing_ent == "No entity matching 'person/jane-missing'."
        assert _call(ben, "neighbors", entity="person/jane-doe") == (
            "No entity matching 'person/jane-doe'.", False
        )

        # Bad arguments return isError=True (including bad as_of, float depth, limit bounds)
        assert _call(ana, "entity", name="  ")[1] is True
        assert _call(ana, "entity", name="person/jane-doe", as_of="not-a-date")[1] is True
        assert _call(ana, "neighbors", entity="person/jane-doe", depth=3)[1] is True
        assert _call(ana, "neighbors", entity="person/jane-doe", depth=1.9)[1] is True
        assert _call(ana, "neighbors", entity="person/jane-doe", limit=0)[1] is True
        assert _call(ana, "neighbors", entity="person/jane-doe", limit=501)[1] is True

        # Explicit JSON null for optional fields uses defaults cleanly
        null_nb, null_err = _call(
            ana, "neighbors", entity="person/jane-doe", depth=None, limit=None, predicate=None
        )
        assert not null_err and "person/john-roe" in null_nb

        # Found entity with zero links reports cleanly
        no_links, no_links_err = _call(ana, "neighbors", entity="person/jane-roe")
        assert not no_links_err and "No links found for Jane Roe (person/jane-roe)." == no_links

        # Depth 2 formats hop tags
        backend.upsert_entity(
            Entity(id="org/eng", user_id="ana", type="organization", name="Eng", t_valid=t0)
        )
        backend.upsert_edge(
            Edge(
                id="e2",
                user_id="ana",
                src_id="person/john-roe",
                predicate="member_of",
                dst_id="org/eng",
                origin="stated",
                t_valid=t0,
                recorded_at=t0,
            )
        )
        nb2, nb2_err = _call(ana, "neighbors", entity="person/jane-doe", direction="out", depth=2)
        assert not nb2_err
        assert "hop 1" in nb2 and "hop 2" in nb2 and "org/eng" in nb2

        # memory_stats reports entity, edge, and open-flag counts scoped per user
        ana_stats, err = _call(ana, "memory_stats")
        assert not err
        assert "Graph: 4 entities, 2 edges, 1 open flags." in ana_stats
        ben_stats, err = _call(ben, "memory_stats")
        assert not err
        assert "Graph: 0 entities, 0 edges, 0 open flags." in ben_stats

        # recall(about=...) distinguishes missing entity, ambiguous entity, and 0 matching memories
        about_hit, err = _call(ana, "recall", query="shipped", about="J. Doe")
        assert not err and "Jane Doe shipped v2." in about_hit

        about_miss_ent, err = _call(ana, "recall", query="shipped", about="person/nobody")
        assert not err and about_miss_ent == "No entity matching 'person/nobody'."

        about_cross_user, err = _call(ben, "recall", query="shipped", about="person/jane-doe")
        assert not err and about_cross_user == "No entity matching 'person/jane-doe'."

        about_ambig, err = _call(ana, "recall", query="shipped", about="Jane")
        assert not err and "Multiple entities match 'Jane'" in about_ambig

        about_no_mem, err = _call(ana, "recall", query="shipped", about="person/john-roe")
        assert not err and about_no_mem == "No memories match."

        # Empty/whitespace or non-string about returns isError=True (never silently unfiltered)
        assert _call(ana, "recall", query="shipped", about="   ")[1] is True
        assert _call(ana, "recall", query="shipped", about=123)[1] is True
    finally:
        client.close()


def test_graph_flag_tool_targets_isolation_source_and_stats():
    from datetime import UTC, datetime
    from myelin import Edge, Entity
    from myelin.backends.sqlite import SqliteBackend

    client = MemoryClient(user_id="shared", cite_learning=True)
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        t0 = datetime(2026, 7, 1, tzinfo=UTC)
        backend.upsert_entity(
            Entity(
                id="person/jane-doe",
                user_id="ana",
                type="person",
                name="Jane Doe",
                t_valid=t0,
                aliases=("J. Doe", "Jane"),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/jane-roe",
                user_id="ana",
                type="person",
                name="Jane Roe",
                t_valid=t0,
                aliases=("Jane",),
            )
        )
        backend.upsert_edge(
            Edge(
                id="edge-mgr-1",
                user_id="ana",
                src_id="person/jane-doe",
                predicate="reports_to",
                dst_id="person/jane-roe",
                origin="stated",
                t_valid=t0,
                recorded_at=t0,
            )
        )
        mem = client.add("Jane Doe runs platform deploys.", user_id="ana")

        ana = mcp.MemoryServer(client, user_id="ana", source="brief-bot")
        ana_announced = mcp.MemoryServer(client, user_id="ana")
        _request(ana_announced, "initialize", {"clientInfo": {"name": "Claude Code", "version": "1.0"}})
        ben = mcp.MemoryServer(client, user_id="ben", source="bens-agent")

        # Flag without target -> missing
        res, err = _call(ana, "flag", note="Need onboarding date for Jane Doe")
        assert not err and res == "Flagged missing knowledge (flag id 1)."

        # Flag by entity id, unique alias, edge id, memory id
        res_ent, err = _call(ana, "flag", note="Check role", target="person/jane-doe")
        assert not err and res_ent == "Flagged entity person/jane-doe (flag id 2)."

        res_alias, err = _call(ana_announced, "flag", note="Check email", target="J. Doe")
        assert not err and res_alias == "Flagged entity person/jane-doe (flag id 3)."

        res_edge, err = _call(ana, "flag", note="Manager changed", target="edge-mgr-1")
        assert not err and res_edge == "Flagged edge edge-mgr-1 (flag id 4)."

        res_mem, err = _call(ana, "flag", note="Outdated note", target=mem.id)
        assert not err and res_mem == f"Flagged memory {mem.id} (flag id 5)."

        # Verify source attribution and memory_stats open_flags count
        ana_flags = client.flags(user_id="ana")
        assert len(ana_flags) == 5
        assert ana_flags[0].target_kind == "missing" and ana_flags[0].source == "brief-bot"
        assert ana_flags[2].source == "claude-code"

        stats, err = _call(ana, "memory_stats")
        assert not err and "5 open flags." in stats

        # Ambiguous alias, unknown/cross-user target, and bad args return isError=True
        amb_text, amb_err = _call(ana, "flag", note="Unclear", target="Jane")
        assert amb_err is True
        assert "Multiple entities match" in amb_text
        assert "person/jane-doe" in amb_text and "person/jane-roe" in amb_text

        cross_text, cross_err = _call(ben, "flag", note="Probe", target="person/jane-doe")
        miss_text, miss_err = _call(ben, "flag", note="Probe", target="person/missing")
        assert cross_err is True and miss_err is True
        assert "no entity, edge, or memory matching" in cross_text
        assert "no entity, edge, or memory matching" in miss_text

        assert _call(ana, "flag", note="   ")[1] is True
        assert _call(ana, "flag", note=123)[1] is True
        assert _call(ana, "flag", note="Valid", target="   ")[1] is True
        assert _call(ana, "flag", note="Valid", target=123)[1] is True

        # Cross-user resolve_flag is refused; resolving decrements open_flags in memory_stats
        assert client.resolve_flag(ana_flags[0].id, resolution="nope", user_id="ben") is False
        assert client.resolve_flag(ana_flags[0].id, resolution="added onboarding date", user_id="ana") is True
        stats_after, err = _call(ana, "memory_stats")
        assert not err and "4 open flags." in stats_after
    finally:
        client.close()


def test_graph_flag_tool_returns_error_on_non_graph_backend():
    from tests.test_flags import _NonGraphBackend

    client = MemoryClient(backend=_NonGraphBackend(), user_id="u1")  # type: ignore[arg-type]
    server = mcp.MemoryServer(client)
    text, err = _call(server, "flag", note="Missing entity")
    assert err is True
    assert "GraphBackend" in text
