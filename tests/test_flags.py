"""Tests for MemoryClient flags API: flag(), flags(), resolve_flag() (PR 6)."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from myelin import AmbiguousEntityError, Edge, Entity, Flag, Memory, MemoryClient
from myelin.backends.sqlite import SqliteBackend


class _NonGraphBackend:
    """Minimal Backend stub that does not implement GraphBackend."""

    def add_memory(self, *, content, user_id, metadata=None, event=None, t_valid=None, confidence=0.5, importance=0.5):
        raise NotImplementedError

    def search(self, *, query, user_id, top_k=10, as_of=None):
        return []

    def get(self, memory_id):
        return None

    def update(self, memory_id, *, content=None, metadata=None):
        raise KeyError(memory_id)

    def delete(self, memory_id):
        return False

    def list_memories(self, *, user_id, include_tombstoned=False, only_healthy=False):
        return []

    def transition_state(self, memory_id, *, new_state, quarantine_entered_at=None):
        return False

    def record_cite(self, *, memory_id, answer_correct, session_id, query, now):
        return None

    def record_abstain(self, *, query, session_id, now):
        return None


def _dt(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 7, day, hour, 0, tzinfo=UTC)


def test_flag_auto_resolution_explicit_kinds_and_clock():
    now = _dt(10, 9)
    client = MemoryClient(user_id="ana", clock=lambda: now)
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        backend.upsert_entity(
            Entity(
                id="person/jane-doe",
                user_id="ana",
                type="person",
                name="Jane Doe",
                t_valid=_dt(1),
                aliases=("J. Doe", "Jane"),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/jane-roe",
                user_id="ana",
                type="person",
                name="Jane Roe",
                t_valid=_dt(1),
                aliases=("Jane",),
            )
        )
        backend.upsert_edge(
            Edge(
                id="edge-reports-1",
                user_id="ana",
                src_id="person/jane-doe",
                predicate="reports_to",
                dst_id="person/jane-roe",
                origin="stated",
                t_valid=_dt(1),
                recorded_at=_dt(1),
            )
        )
        mem = client.add("Jane moved teams in July.")

        # Without target -> missing knowledge
        f_missing = client.flag("  Need onboarding date for Jane  ", source="brief-bot")
        assert isinstance(f_missing, Flag)
        assert f_missing.user_id == "ana"
        assert f_missing.target_kind == "missing"
        assert f_missing.target_id is None
        assert f_missing.note == "Need onboarding date for Jane"
        assert f_missing.source == "brief-bot"
        assert f_missing.created_at == now
        assert f_missing.resolved_at is None

        # Auto-infer entity by exact id and by unique alias
        f_ent_id = client.flag("Check title", target="person/jane-doe")
        assert (f_ent_id.target_kind, f_ent_id.target_id) == ("entity", "person/jane-doe")

        f_ent_alias = client.flag("Update alias", target="J. Doe")
        assert (f_ent_alias.target_kind, f_ent_alias.target_id) == ("entity", "person/jane-doe")

        # Auto-infer edge and memory by exact id
        f_edge = client.flag("Verify manager change", target="edge-reports-1")
        assert (f_edge.target_kind, f_edge.target_id) == ("edge", "edge-reports-1")

        f_mem = client.flag("Possible duplicate", target=mem.id)
        assert (f_mem.target_kind, f_mem.target_id) == ("memory", mem.id)

        # Explicit target_kind succeeds for matching target
        f_exp_ent = client.flag("Explicit entity", target="J. Doe", target_kind="entity")
        assert (f_exp_ent.target_kind, f_exp_ent.target_id) == ("entity", "person/jane-doe")
        f_exp_edge = client.flag("Explicit edge", target="edge-reports-1", target_kind="edge")
        assert (f_exp_edge.target_kind, f_exp_edge.target_id) == ("edge", "edge-reports-1")
        f_exp_mem = client.flag("Explicit mem", target=mem.id, target_kind="memory")
        assert (f_exp_mem.target_kind, f_exp_mem.target_id) == ("memory", mem.id)
        f_exp_missing = client.flag("Explicit missing", target=None, target_kind="missing")
        assert (f_exp_missing.target_kind, f_exp_missing.target_id) == ("missing", None)
    finally:
        client.close()


def test_flag_validation_and_ambiguity_errors():
    client = MemoryClient(user_id="ana")
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        backend.upsert_entity(
            Entity(
                id="person/jane-doe",
                user_id="ana",
                type="person",
                name="Jane Doe",
                t_valid=_dt(1),
                aliases=("Jane",),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/jane-roe",
                user_id="ana",
                type="person",
                name="Jane Roe",
                t_valid=_dt(1),
                aliases=("Jane",),
            )
        )
        backend.upsert_edge(
            Edge(
                id="edge-1",
                user_id="ana",
                src_id="person/jane-doe",
                predicate="works_with",
                dst_id="person/jane-roe",
                origin="stated",
                t_valid=_dt(1),
                recorded_at=_dt(1),
            )
        )
        mem = client.add("Ana fact.")

        # Blank or non-string note / target / source / resolution
        with pytest.raises(ValueError, match="note"):
            client.flag("   ")
        with pytest.raises(ValueError, match="note"):
            client.flag(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="source"):
            client.flag("bad source", source=99)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="target"):
            client.flag("blank target", target="   ")
        with pytest.raises(ValueError, match="target"):
            client.flag("non-string target", target=123)  # type: ignore[arg-type]

        blank_source = client.flag("blank source", source="   ")
        assert blank_source.source is None

        # target_kind validation & mismatches
        with pytest.raises(ValueError, match="target_kind"):
            client.flag("bad kind", target_kind="unknown")
        with pytest.raises(ValueError, match="target_kind"):
            client.flag("unhashable kind", target_kind=["entity"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="target is required"):
            client.flag("missing target", target_kind="entity")
        with pytest.raises(ValueError, match="target must be None"):
            client.flag("missing with target", target="person/jane-doe", target_kind="missing")
        with pytest.raises(ValueError, match="no entity"):
            client.flag("wrong kind", target="edge-1", target_kind="entity")
        with pytest.raises(ValueError, match="no edge"):
            client.flag("wrong kind", target=mem.id, target_kind="edge")
        with pytest.raises(ValueError, match="no memory"):
            client.flag("wrong kind", target="person/jane-doe", target_kind="memory")
        with pytest.raises(ValueError, match="no entity, edge, or memory"):
            client.flag("unknown target", target="does-not-exist")

        # Ambiguous alias raises AmbiguousEntityError
        with pytest.raises(AmbiguousEntityError) as exc_info:
            client.flag("which jane?", target="Jane")
        assert {m.id for m in exc_info.value.matches} == {"person/jane-doe", "person/jane-roe"}

        with pytest.raises(AmbiguousEntityError):
            client.flag("which jane?", target="Jane", target_kind="entity")

        # Invalid flag_id / resolution on resolve_flag()
        created = client.flag("open item")
        with pytest.raises(ValueError, match="flag_id"):
            client.resolve_flag(0, resolution="done")
        with pytest.raises(ValueError, match="flag_id"):
            client.resolve_flag(-1, resolution="done")
        with pytest.raises(ValueError, match="flag_id"):
            client.resolve_flag(True, resolution="done")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="flag_id"):
            client.resolve_flag("1", resolution="done")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="resolution"):
            client.resolve_flag(created.id, resolution="   ")
        with pytest.raises(ValueError, match="resolution"):
            client.resolve_flag(created.id, resolution=123)  # type: ignore[arg-type]
    finally:
        client.close()


def test_flag_cross_user_isolation_and_resolve_lifecycle():
    clock_now = _dt(12, 14)
    client = MemoryClient(user_id="ana", clock=lambda: clock_now)
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        backend.upsert_entity(
            Entity(id="person/secret", user_id="ana", type="person", name="Secret Person", t_valid=_dt(1))
        )
        backend.upsert_edge(
            Edge(
                id="ana-edge",
                user_id="ana",
                src_id="person/secret",
                predicate="works_with",
                dst_id="person/other",
                origin="stated",
                t_valid=_dt(1),
                recorded_at=_dt(1),
            )
        )
        ana_mem = client.add("Ana private note.", user_id="ana")

        # User ben cannot target ana's entity, edge, or memory (auto or explicit)
        for bad_target in ("person/secret", "ana-edge", ana_mem.id):
            with pytest.raises(ValueError, match="no entity, edge, or memory"):
                client.flag("probe", target=bad_target, user_id="ben")
        with pytest.raises(ValueError, match="no memory"):
            client.flag("probe", target=ana_mem.id, target_kind="memory", user_id="ben")

        # Create flags for ana and ben
        f1 = client.flag("Flag 1", target="person/secret", user_id="ana")
        f2 = client.flag("Flag 2", user_id="ana")
        f_ben = client.flag("Ben flag", user_id="ben")

        assert [f.id for f in client.flags(user_id="ana")] == [f1.id, f2.id]
        assert [f.id for f in client.flags(user_id="ben")] == [f_ben.id]

        # User ben cannot resolve ana's flag
        assert client.resolve_flag(f1.id, resolution="hijack", user_id="ben") is False
        assert len(client.flags(user_id="ana")) == 2

        # Resolve f1 as ana; double resolve returns False
        assert client.resolve_flag(f1.id, resolution="  updated page  ", user_id="ana") is True
        assert client.resolve_flag(f1.id, resolution="again", user_id="ana") is False

        assert [f.id for f in client.flags(user_id="ana")] == [f2.id]
        all_ana = client.flags(include_resolved=True, user_id="ana")
        assert [f.id for f in all_ana] == [f1.id, f2.id]
        assert all_ana[0].resolution == "updated page"
        assert all_ana[0].resolved_at == clock_now
        assert client.graph_stats(user_id="ana").open_flags == 1
    finally:
        client.close()


def test_flag_methods_require_graph_backend():
    client = MemoryClient(backend=_NonGraphBackend(), user_id="u1")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="GraphBackend"):
        client.flag("gap")
    with pytest.raises(NotImplementedError, match="GraphBackend"):
        client.flags()
    with pytest.raises(NotImplementedError, match="GraphBackend"):
        client.resolve_flag(1, resolution="fixed")


def test_flag_retired_entity_by_exact_id_only_and_user_isolated():
    client = MemoryClient(user_id="ana")
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        backend.upsert_entity(
            Entity(
                id="person/former-lead",
                user_id="ana",
                type="person",
                name="Former Lead",
                t_valid=_dt(1),
                aliases=("Former",),
            )
        )
        assert backend.close_entity("person/former-lead", user_id="ana", t_invalid=_dt(5)) is True

        # Exact ID works for both target_kind=None and target_kind="entity"
        f_auto = client.flag("Retired by mistake", target="person/former-lead")
        assert (f_auto.target_kind, f_auto.target_id) == ("entity", "person/former-lead")
        f_exp = client.flag("Re-check date", target="person/former-lead", target_kind="entity")
        assert (f_exp.target_kind, f_exp.target_id) == ("entity", "person/former-lead")

        # Aliases of retired entities stay inactive and do not match
        with pytest.raises(ValueError, match="no entity, edge, or memory"):
            client.flag("By alias", target="Former")
        with pytest.raises(ValueError, match="no entity"):
            client.flag("By alias", target="Former", target_kind="entity")

        # Cross-user closed entity stays isolated
        with pytest.raises(ValueError, match="no entity, edge, or memory"):
            client.flag("Cross-user", target="person/former-lead", user_id="ben")
        with pytest.raises(ValueError, match="no entity"):
            client.flag("Cross-user", target="person/former-lead", target_kind="entity", user_id="ben")
    finally:
        client.close()
