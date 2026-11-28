"""Tests for MemoryClient read API: entity(), neighbors(), graph_stats() (PR 3)."""
from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

import myelin
from myelin import Edge, Entity, EntityResult, GraphStats, MemoryClient, Mention, NeighborsResult
from myelin.backends.sqlite import SqliteBackend


def _dt(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=UTC)


def _seed_sample_graph(client: MemoryClient, *, user_id: str = "u1") -> None:
    backend = client._backend
    assert isinstance(backend, SqliteBackend)
    t0 = _dt(2026, 1, 1)
    entities = [
        Entity(
            id="person/jane-doe",
            user_id=user_id,
            type="person",
            name="Jane Doe",
            summary="Platform delivery lead.",
            page_path="person/jane-doe.md",
            t_valid=t0,
            aliases=("Jane", "J. Doe"),
        ),
        Entity(
            id="person/jane-roe",
            user_id=user_id,
            type="person",
            name="Jane Roe",
            summary="Design lead.",
            page_path="person/jane-roe.md",
            t_valid=t0,
            aliases=("Jane", "J. Roe"),
        ),
        Entity(
            id="person/john-smith",
            user_id=user_id,
            type="person",
            name="John Smith",
            summary="VP Engineering.",
            page_path="person/john-smith.md",
            t_valid=t0,
            aliases=("John",),
        ),
        Entity(
            id="org/platform",
            user_id=user_id,
            type="organization",
            name="Platform Team",
            summary="Core platform engineering.",
            page_path="org/platform.md",
            t_valid=t0,
            aliases=("Platform",),
        ),
        Entity(
            id="project/apollo",
            user_id=user_id,
            type="project",
            name="Project Apollo",
            summary="Next-gen runtime.",
            page_path="project/apollo.md",
            t_valid=t0,
            aliases=("Apollo",),
        ),
    ]
    for ent in entities:
        backend.upsert_entity(ent)

    edges = [
        Edge(
            id="e_jane_old_mgr",
            user_id=user_id,
            src_id="person/jane-doe",
            predicate="reports_to",
            dst_id="person/jane-roe",
            origin="stated",
            event_id="ev_jan",
            t_valid=_dt(2026, 1, 1),
            t_invalid=_dt(2026, 6, 1),
            recorded_at=t0,
        ),
        Edge(
            id="e_jane_new_mgr",
            user_id=user_id,
            src_id="person/jane-doe",
            predicate="reports_to",
            dst_id="person/john-smith",
            origin="stated",
            event_id="ev_jun",
            t_valid=_dt(2026, 6, 1),
            recorded_at=_dt(2026, 6, 1),
        ),
        Edge(
            id="e_jane_member",
            user_id=user_id,
            src_id="person/jane-doe",
            predicate="member_of",
            dst_id="org/platform",
            origin="observed",
            event_id="ev_org",
            t_valid=_dt(2026, 2, 1),
            recorded_at=_dt(2026, 2, 1),
        ),
        Edge(
            id="e_org_owns_apollo",
            user_id=user_id,
            src_id="org/platform",
            predicate="owns",
            dst_id="project/apollo",
            origin="stated",
            event_id="ev_apollo",
            t_valid=_dt(2026, 3, 1),
            recorded_at=_dt(2026, 3, 1),
        ),
        Edge(
            id="e_john_owns_apollo",
            user_id=user_id,
            src_id="person/john-smith",
            predicate="owns",
            dst_id="project/apollo",
            origin="stated",
            event_id="ev_apollo2",
            t_valid=_dt(2026, 6, 15),
            recorded_at=_dt(2026, 6, 15),
        ),
        # 2-cycle back from org/platform -> person/jane-doe
        Edge(
            id="e_org_back",
            user_id=user_id,
            src_id="org/platform",
            predicate="depends_on",
            dst_id="person/jane-doe",
            origin="observed",
            t_valid=_dt(2026, 4, 1),
            recorded_at=_dt(2026, 4, 1),
        ),
    ]
    for edge in edges:
        backend.upsert_edge(edge)


def test_public_read_exports():
    assert "EntityResult" in myelin.__all__
    assert "NeighborsResult" in myelin.__all__
    assert "EntityResult" in myelin.types.__all__
    assert "NeighborsResult" in myelin.types.__all__


def test_entity_resolution_disambiguation_as_of_and_live_mentions():
    client = MemoryClient(user_id="u1")
    try:
        _seed_sample_graph(client, user_id="u1")
        backend = client._backend
        assert isinstance(backend, SqliteBackend)

        # Exact id, exact name, and unique normalized alias all resolve cleanly
        by_id = client.entity("person/jane-doe")
        by_name = client.entity("Jane Doe")
        by_alias = client.entity("j. doe!")
        assert isinstance(by_id, EntityResult)
        assert by_id.entity is not None and by_id.entity.id == "person/jane-doe"
        assert by_name is not None and by_name.entity == by_id.entity
        assert by_alias is not None and by_alias.entity == by_id.entity
        assert not by_id.ambiguous

        # Live links grouped by predicate exclude closed e_jane_old_mgr
        assert set(by_id.links.keys()) == {"depends_on", "member_of", "reports_to"}
        assert [e.id for e in by_id.links["reports_to"]] == ["e_jane_new_mgr"]

        # Historical as_of bare date ("2026-05-15" -> 23:59:59+00:00) sees old manager
        hist = client.entity("person/jane-doe", as_of="2026-05-15")
        assert hist is not None and hist.entity is not None
        assert [e.id for e in hist.links["reports_to"]] == ["e_jane_old_mgr"]

        # Exact boundary date "2026-06-01" (end of day): old manager closed at 00:00:00, new manager live
        boundary = client.entity("person/jane-doe", as_of=date(2026, 6, 1))
        assert boundary is not None
        assert [e.id for e in boundary.links["reports_to"]] == ["e_jane_new_mgr"]

        # Ambiguous alias ("Jane") returns explicit disambiguation list
        amb = client.entity("Jane")
        assert amb is not None and amb.ambiguous
        assert amb.entity is None
        assert {m.id for m in amb.matches} == {"person/jane-doe", "person/jane-roe"}

        # Missing entity and cross-user isolation both return None
        assert client.entity("person/nobody") is None
        assert client.entity("person/jane-doe", user_id="u2") is None

        # Mention count excludes tombstoned memories
        m1 = client.add("Jane Doe leads the runtime rollout.")
        m2 = client.add("Jane Doe reviewed the Q2 budget.")
        backend.add_mentions(
            [
                Mention(memory_id=m1.id, entity_id="person/jane-doe", user_id="u1", method="alias"),
                Mention(memory_id=m2.id, entity_id="person/jane-doe", user_id="u1", method="alias"),
            ]
        )
        assert client.entity("person/jane-doe").mention_count == 2  # type: ignore[union-attr]
        backend.transition_state(m2.id, new_state="tombstoned")
        assert client.entity("person/jane-doe").mention_count == 1  # type: ignore[union-attr]
    finally:
        client.close()


def test_neighbors_depth_direction_as_of_cycles_diamonds_and_isolation():
    client = MemoryClient(user_id="u1")
    try:
        _seed_sample_graph(client, user_id="u1")

        # Depth 1 outgoing from Jane Doe
        res1 = client.neighbors("Jane Doe", direction="out", depth=1)
        assert isinstance(res1, NeighborsResult)
        assert res1.found and not res1.ambiguous
        assert {(h, e.id) for h, e in res1} == {
            (1, "e_jane_new_mgr"),
            (1, "e_jane_member"),
        }

        # Depth 2 outgoing reaches Project Apollo via BOTH org/platform and john-smith (diamond)
        # without re-entering person/jane-doe via e_org_back
        res2 = client.neighbors("Jane Doe", direction="out", depth=2)
        edge_depths = {e.id: h for h, e in res2}
        assert edge_depths["e_jane_new_mgr"] == 1
        assert edge_depths["e_jane_member"] == 1
        assert edge_depths["e_org_owns_apollo"] == 2
        assert edge_depths["e_john_owns_apollo"] == 2
        assert "e_org_back" not in edge_depths

        # Historical as_of at depth 2: on 2026-05-15, e_jane_new_mgr and e_john_owns_apollo
        # are NOT valid yet, so only e_jane_old_mgr + e_jane_member + e_org_owns_apollo appear
        hist2 = client.neighbors("Jane Doe", direction="out", depth=2, as_of="2026-05-15")
        assert {e.id for _, e in hist2} == {
            "e_jane_old_mgr",
            "e_jane_member",
            "e_org_owns_apollo",
        }

        # Predicate filter + incoming direction
        inc = client.neighbors("Project Apollo", predicate="owns", direction="in", depth=1)
        assert {e.src_id for _, e in inc} == {"org/platform", "person/john-smith"}

        # Ambiguous query surfaces disambiguation
        amb = client.neighbors("Jane")
        assert amb.ambiguous and not amb.found
        assert len(amb.matches) == 2
        assert len(amb) == 0

        # Cross-user and missing return empty not-found
        missing = client.neighbors("Jane Doe", user_id="u2")
        assert not missing.found and not missing.ambiguous and len(missing) == 0

        # Validation errors
        with pytest.raises(ValueError, match="depth"):
            client.neighbors("Jane Doe", depth=3)
        with pytest.raises(ValueError, match="depth"):
            client.neighbors("Jane Doe", depth=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="depth"):
            client.neighbors("Jane Doe", depth=1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="direction"):
            client.neighbors("Jane Doe", direction="sideways")
        with pytest.raises(ValueError, match="limit"):
            client.neighbors("Jane Doe", limit=-1)
        with pytest.raises(ValueError, match="limit"):
            client.neighbors("Jane Doe", limit=True)  # type: ignore[arg-type]

        # Full UTC timestamps, non-UTC offsets, datetime objects, and invalid as_of
        assert client.entity("person/jane-doe", as_of="2026-05-15T12:00:00Z") is not None
        assert client.entity("person/jane-doe", as_of="2026-05-15T07:00:00-05:00") is not None
        assert client.entity("person/jane-doe", as_of=_dt(2026, 5, 15, 12)) is not None
        with pytest.raises(ValueError):
            client.entity("person/jane-doe", as_of="   ")
        with pytest.raises(ValueError):
            client.entity("person/jane-doe", as_of="not-a-date")

        # Exact-name beats alias collision
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        backend.upsert_entity(
            Entity(
                id="person/jane-exact",
                user_id="u1",
                type="person",
                name="Jane",
                t_valid=_dt(2026, 1, 1),
            )
        )
        resolved = client.entity("Jane")
        assert resolved is not None and not resolved.ambiguous
        assert resolved.entity is not None and resolved.entity.id == "person/jane-exact"

        # Graph stats
        stats = client.graph_stats()
        assert isinstance(stats, GraphStats)
        assert stats.entities == 6
        assert stats.edges == 5  # excludes closed e_jane_old_mgr
        assert stats.open_flags == 0
        assert client.graph_stats(user_id="u2") == GraphStats()
    finally:
        client.close()
