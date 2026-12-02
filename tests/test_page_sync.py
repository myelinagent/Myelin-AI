"""Tests for OKF page sync, ontology.yaml loader, and deterministic rebuild (PR 2)."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import myelin
from myelin import Event, MemoryClient, SyncReport, SyncWarning
from myelin.backends.sqlite import SqliteBackend
from myelin.graph import (
    SyncError,
    deterministic_edge_id,
    load_ontology,
    parse_page,
    parse_utc_timestamp,
)

ONTOLOGY_V01 = """\
version: "0.1.0"
entity_types:
  person:
    storage: page
  organization:
    storage: page
  project:
    storage: page
  workflow:
    storage: page
  tool:
    storage: page
  decision:
    storage: page
  commitment:
    storage: page
  principle:
    storage: page
  episode:
    storage: event
predicates:
  works_with:
    cardinality: many
    from_types: [person]
    to_types: [person]
  reports_to:
    cardinality: one
    from_types: [person]
    to_types: [person]
  member_of:
    cardinality: many
    from_types: [person, organization]
    to_types: [organization]
  owns:
    cardinality: many
    from_types: [person, organization]
    to_types: [project, workflow, tool]
  contributes_to:
    cardinality: many
    from_types: [person]
    to_types: [organization, project]
  decided_in:
    cardinality: one
    from_types: [decision]
    to_types: [episode]
  owed_to:
    cardinality: one
    from_types: [commitment]
    to_types: [person, organization]
  owed_by:
    cardinality: one
    from_types: [commitment]
    to_types: [person, organization]
  uses:
    cardinality: many
    from_types: [person, organization, project, workflow]
    to_types: [tool, workflow]
  evidenced_by:
    cardinality: many
    from_types: [person, organization, project, decision, commitment, principle]
    to_types: [episode]
origins:
  stated: {}
  observed: {}
  inferred: {}
"""


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _git(repo: Path, *args: str, date_iso: str | None = None) -> str:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "Test User")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test User")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    if date_iso is not None:
        env["GIT_AUTHOR_DATE"] = date_iso
        env["GIT_COMMITTER_DATE"] = date_iso
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")


def _build_fixture_repo(repo: Path, *, with_git: bool = True) -> None:
    if with_git:
        _init_git_repo(repo)
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    _write(repo / "README.md", "# Knowledge Graph Fixture\n")
    _write(
        repo / "person" / "jane-doe.md",
        """\
---
type: person
title: Jane Doe
x-id: person/jane-doe
x-aliases:
  - Jane
  - J. Doe
  - "Jane D."
x-status: active
x-relationship: Delivery lead and platform engineer
x-last-contact: 2026-11-18
x-links:
  - {rel: reports_to, to: person/john-roe, since: 2026-07-01, origin: stated, source: ev_3f9a}
  - {rel: member_of, to: organization/platform-team, since: 2026-07-01, until: 2026-10-15, origin: observed, source: ev_4a12, role: Core Engineer}
  - {rel: contributes_to, to: organization/platform-team, since: 2026-10-16, origin: observed, source: ev_5b21}
sources:
  - ev_3f9a
  - ev_4a12
  - ev_5b21
generated: 2026-11-24
verified: 2026-11-24
stale_after: 90d
---

# Jane Doe

## Summary

Delivery lead and platform engineer who served on the Platform Team from July through mid-October 2026.

## Working Context

- Reports to `person/john-roe` since `2026-07-01`.
""",
    )
    _write(
        repo / "person" / "john-roe.md",
        """\
---
type: person
title: John Roe
x-id: person/john-roe
x-aliases:
  - John
x-status: active
x-links:
  - {rel: owns, to: project/alpha, since: 2026-05-01, origin: stated}
  - {rel: owns, to: project/beta, since: 2026-06-01, origin: stated}
generated: 2026-11-24
---

# John Roe

## Summary

Engineering director owning Alpha and Beta projects.
""",
    )
    _write(
        repo / "organization" / "platform-team.md",
        """\
---
type: organization
title: Platform Team
x-id: organization/platform-team
x-aliases:
  - Platform
  - "Platform Eng."
x-status: active
x-kind: team
x-links:
  - {rel: owns, to: workflow/onboarding, since: 2026-07-15, origin: stated, source: ev_3f9a}
  - {rel: uses, to: tool/myelin-ai, since: 2026-08-01, origin: observed, source: ev_4b08}
generated: 2026-11-24
---

# Platform Team

## Summary

Internal engineering team responsible for onboarding workflows and tooling.
""",
    )
    _write(
        repo / "project" / "alpha.md",
        """\
---
type: project
title: Project Alpha
x-id: project/alpha
x-status: active
generated: 2026-11-24
---

# Project Alpha

First concurrent project.
""",
    )
    _write(
        repo / "project" / "beta.md",
        """\
---
type: project
title: Project Beta
x-id: project/beta
x-status: active
generated: 2026-11-24
---

# Project Beta

Second concurrent project.
""",
    )
    _write(
        repo / "workflow" / "onboarding.md",
        """\
---
type: workflow
title: Onboarding Workflow
x-id: workflow/onboarding
x-status: active
generated: 2026-11-24
---

# Onboarding Workflow

Automated onboarding workflow.
""",
    )
    _write(
        repo / "tool" / "myelin-ai.md",
        """\
---
type: tool
title: Myelin-AI
x-id: tool/myelin-ai
x-status: active
generated: 2026-11-24
---

# Myelin-AI

Memory layer for AI agents.
""",
    )
    if with_git:
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "Seed fixture pages", date_iso="2026-11-24T12:00:00+00:00")


def test_public_sync_exports_and_lazy_pyyaml_guard(monkeypatch, tmp_path):
    assert "SyncReport" in myelin.__all__
    assert "SyncWarning" in myelin.__all__
    assert "SyncReport" in myelin.types.__all__
    assert "SyncWarning" in myelin.types.__all__

    # Blocking PyYAML proves core MemoryClient works without [graph]
    # and page sync raises an actionable ImportError.
    monkeypatch.setitem(sys.modules, "yaml", None)
    client = MemoryClient(db_path=":memory:", user_id="u1")
    try:
        mem = client.add("Core client stays zero-dependency.")
        assert mem.id
        assert client.search("zero-dependency")

        with pytest.raises(ImportError, match=r"myelin-ai\[graph\]"):
            client.sync_pages(tmp_path)
    finally:
        client.close()


def test_ontology_loader_v01_compact_and_invalid(tmp_path):
    v01 = _write(tmp_path / "ontology.yaml", ONTOLOGY_V01)
    ont = load_ontology(v01)
    assert ont.version == "0.1.0"
    assert ont.is_one_cardinality("reports_to")
    assert ont.is_one_cardinality("decided_in")
    assert ont.is_one_cardinality("owed_to")
    assert ont.is_one_cardinality("owed_by")
    assert not ont.is_one_cardinality("owns")
    assert not ont.is_one_cardinality("member_of")
    assert ont.allows_episode_target("decided_in")
    assert ont.allows_episode_target("evidenced_by")
    assert not ont.allows_episode_target("reports_to")

    compact = _write(
        tmp_path / "compact.yaml",
        "version: '1.0'\nentity_types: [person, project]\npredicates:\n  reports_to: one\n  owns: many\n",
    )
    ont2 = load_ontology(compact)
    assert ont2.is_one_cardinality("reports_to")
    assert not ont2.is_one_cardinality("owns")

    bad = _write(
        tmp_path / "bad.yaml",
        "predicates:\n  reports_to:\n    cardinality: sometimes\n",
    )
    with pytest.raises(ValueError, match="invalid cardinality"):
        load_ontology(bad)


def test_timestamp_normalization_and_deterministic_edge_ids():
    assert parse_utc_timestamp("2026-07-01") == datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)
    assert parse_utc_timestamp("2026-07-01", end_of_day=True) == datetime(
        2026, 7, 1, 23, 59, 59, tzinfo=UTC
    )
    assert parse_utc_timestamp("2026-07-01T10:00:00-05:00") == datetime(
        2026, 7, 1, 15, 0, 0, tzinfo=UTC
    )
    assert parse_utc_timestamp("2026-07-01T15:00:00Z") == datetime(
        2026, 7, 1, 15, 0, 0, tzinfo=UTC
    )

    e1 = deterministic_edge_id(
        "person/jane-doe",
        "reports_to",
        "person/john-roe",
        datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
    )
    e2 = deterministic_edge_id(
        "person/jane-doe",
        "reports_to",
        "person/john-roe",
        parse_utc_timestamp("2026-07-01T00:00:00+00:00"),
    )
    assert e1 == e2
    assert e1.startswith("edge_")


def _snapshot_graph_tables(backend: SqliteBackend) -> dict[str, list[tuple]]:
    snap: dict[str, list[tuple]] = {}
    cur = backend._conn.cursor()
    for table, order_by in (
        ("entities", "user_id, id"),
        ("entity_aliases", "user_id, alias_norm, entity_id"),
        ("edges", "user_id, id"),
    ):
        snap[table] = cur.execute(
            f"SELECT * FROM {table} ORDER BY {order_by}"
        ).fetchall()
    return snap


def test_sync_pages_idempotent_and_lossless_drop_and_rebuild(tmp_path):
    repo = tmp_path / "pages"
    _build_fixture_repo(repo, with_git=True)
    db_file = tmp_path / "brain.db"

    now_1 = datetime(2026, 11, 25, 10, 0, 0, tzinfo=UTC)
    now_2 = datetime(2026, 11, 26, 18, 30, 0, tzinfo=UTC)
    current_time = [now_1]

    client = MemoryClient(
        db_path=str(db_file),
        user_id="u1",
        clock=lambda: current_time[0],
    )
    try:
        report1 = client.sync_pages(repo, strict=True)
        assert isinstance(report1, SyncReport)
        assert report1.entities_synced == 7
        assert report1.edges_synced == 7
        assert report1.warnings == []
        assert report1.commit is not None and len(report1.commit) == 40

        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        snap1 = _snapshot_graph_tables(backend)

        # Verify Jane Doe entity, aliases, summary, and edge attrs
        jane = backend.get_entity("person/jane-doe", user_id="u1")
        assert jane is not None
        assert jane.name == "Jane Doe"
        assert "Delivery lead and platform engineer" in jane.summary
        assert "j doe" in jane.aliases
        assert "jane" in jane.aliases
        assert "jane d" in jane.aliases

        # Many-cardinality `owns` preserves BOTH concurrent projects on John Roe
        owns_edges = backend.list_edges(
            user_id="u1", entity_id="person/john-roe", predicate="owns", direction="out"
        )
        assert {e.dst_id for e in owns_edges} == {"project/alpha", "project/beta"}
        assert all(e.t_invalid is None for e in owns_edges)

        # All recorded_at timestamps anchored to the Git commit timestamp (not sync wall clock)
        expected_recorded = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
        all_edges = backend.list_edges(user_id="u1", include_closed=True)
        assert all(e.recorded_at == expected_recorded for e in all_edges)

        # Second sync at a later wall clock time is strictly idempotent
        current_time[0] = now_2
        report2 = client.sync_pages(repo, strict=True)
        assert report2.entities_synced == 7
        assert report2.edges_synced == 7
        assert _snapshot_graph_tables(backend) == snap1

        # Drop all 5 graph tables and rebuild at a later clock time -> IDENTICAL rows!
        cur = backend._conn.cursor()
        for tbl in ("mentions", "flags", "edges", "entity_aliases", "entities"):
            cur.execute(f"DROP TABLE {tbl}")
        backend._conn.commit()
        backend._apply_migrations()

        report3 = client.sync_pages(repo, strict=True)
        assert report3.entities_synced == 7
        assert report3.edges_synced == 7
        assert _snapshot_graph_tables(backend) == snap1
    finally:
        client.close()


def test_one_predicate_chronological_supersession_and_preserved_explicit_until(tmp_path):
    repo = tmp_path / "pages"
    _init_git_repo(repo)
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    for slug, name in (
        ("person/mgr-1", "Manager One"),
        ("person/mgr-2", "Manager Two"),
        ("person/mgr-3", "Manager Three"),
    ):
        _write(
            repo / f"{slug}.md",
            f"---\ntype: person\ntitle: {name}\nx-id: {slug}\ngenerated: 2026-01-01\n---\n\n# {name}\n",
        )

    # Deliberately out-of-order links (newest first):
    # - mgr-1 has explicit earlier until (2026-03-15) BEFORE mgr-2 starts (2026-04-01) -> MUST BE PRESERVED!
    # - mgr-2 has no until -> MUST BE CLOSED at mgr-3's since (2026-09-01)!
    # - mgr-3 remains active (t_invalid is None).
    _write(
        repo / "person" / "worker.md",
        """\
---
type: person
title: Worker
x-id: person/worker
x-links:
  - {rel: reports_to, to: person/mgr-3, since: 2026-09-01, origin: stated}
  - {rel: reports_to, to: person/mgr-1, since: 2026-01-01, until: 2026-03-15, origin: stated}
  - {rel: reports_to, to: person/mgr-2, since: 2026-04-01, origin: stated}
generated: 2026-01-01
---

# Worker
""",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add worker reporting chain", date_iso="2026-09-02T00:00:00+00:00")

    client = MemoryClient(db_path=":memory:", user_id="u1")
    try:
        report = client.sync_pages(repo, strict=True)
        assert report.edges_closed == 1
        backend = client._backend
        assert isinstance(backend, SqliteBackend)

        edges = {
            e.dst_id: e
            for e in backend.list_edges(
                user_id="u1",
                entity_id="person/worker",
                predicate="reports_to",
                direction="out",
                include_closed=True,
            )
        }
        assert edges["person/mgr-1"].t_invalid == datetime(2026, 3, 15, 0, 0, tzinfo=UTC)
        assert edges["person/mgr-2"].t_invalid == datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
        assert edges["person/mgr-3"].t_invalid is None

        # Historical as_of queries match the gap and transitions
        feb = backend.list_edges(
            user_id="u1",
            entity_id="person/worker",
            predicate="reports_to",
            as_of=datetime(2026, 2, 1, 0, 0, tzinfo=UTC),
        )
        assert [e.dst_id for e in feb] == ["person/mgr-1"]

        gap = backend.list_edges(
            user_id="u1",
            entity_id="person/worker",
            predicate="reports_to",
            as_of=datetime(2026, 3, 20, 0, 0, tzinfo=UTC),
        )
        assert gap == []

        june = backend.list_edges(
            user_id="u1",
            entity_id="person/worker",
            predicate="reports_to",
            as_of=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        )
        assert [e.dst_id for e in june] == ["person/mgr-2"]

        october = backend.list_edges(
            user_id="u1",
            entity_id="person/worker",
            predicate="reports_to",
            as_of=datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        )
        assert [e.dst_id for e in october] == ["person/mgr-3"]
    finally:
        client.close()


def test_retired_page_missing_page_warning_and_git_revert(tmp_path):
    repo = tmp_path / "pages"
    _init_git_repo(repo)
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    _write(
        repo / "person" / "alice.md",
        """\
---
type: person
title: Alice
x-id: person/alice
x-status: active
x-links:
  - {rel: owns, to: project/gamma, since: 2026-01-01, origin: stated}
generated: 2026-01-01
---

# Alice
""",
    )
    _write(
        repo / "project" / "gamma.md",
        """\
---
type: project
title: Project Gamma
x-id: project/gamma
x-status: retired
until: 2026-06-30
generated: 2026-01-01
---

# Project Gamma
""",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Commit 1", date_iso="2026-07-01T00:00:00+00:00")

    client = MemoryClient(db_path=":memory:", user_id="u1")
    try:
        report = client.sync_pages(repo, strict=True)
        assert report.entities_retired == 1

        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        # Retired entity is hidden from live get_entity(), visible as_of earlier date
        assert backend.get_entity("project/gamma", user_id="u1") is None
        historical = backend.get_entity(
            "project/gamma",
            user_id="u1",
            as_of=datetime(2026, 3, 1, 0, 0, tzinfo=UTC),
        )
        assert historical is not None
        assert historical.t_invalid == datetime(2026, 6, 30, 0, 0, tzinfo=UTC)

        # Commit 2 adds a second link on Alice, then git revert removes it
        _write(
            repo / "person" / "alice.md",
            """\
---
type: person
title: Alice
x-id: person/alice
x-status: active
x-links:
  - {rel: owns, to: project/gamma, since: 2026-01-01, origin: stated}
  - {rel: works_with, to: person/alice, since: 2026-07-05, origin: stated}
generated: 2026-01-01
---

# Alice
""",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "Commit 2 add link", date_iso="2026-07-05T00:00:00+00:00")
        client.sync_pages(repo, strict=True)
        assert len(backend.list_edges(user_id="u1", entity_id="person/alice", direction="out")) == 2

        _git(repo, "revert", "--no-edit", "HEAD", date_iso="2026-07-06T00:00:00+00:00")
        revert_report = client.sync_pages(repo, strict=True)
        assert revert_report.edges_pruned == 1
        assert len(backend.list_edges(user_id="u1", entity_id="person/alice", direction="out")) == 1

        # Deleting a file triggers missing_page warning instead of silently deleting history
        (repo / "project" / "gamma.md").unlink()
        warn_report = client.sync_pages(repo, strict=False)
        codes = {w.code for w in warn_report.warnings}
        assert "missing_page" in codes
        # Historical entity row stays preserved
        assert backend.get_entity(
            "project/gamma",
            user_id="u1",
            as_of=datetime(2026, 3, 1, 0, 0, tzinfo=UTC),
        ) is not None

        with pytest.raises(SyncError, match="missing_page"):
            client.sync_pages(repo, strict=True)
    finally:
        client.close()


def test_events_validation_since_fallback_dangling_and_duplicate_xid(tmp_path):
    repo = tmp_path / "pages"
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    _write(
        repo / "decision" / "use-sqlite.md",
        """\
---
type: decision
title: Use SQLite Graph Tables
x-id: decision/use-sqlite
x-status: active
x-links:
  - {rel: decided_in, to: episode/ev_arch_01, origin: stated, source: ev_arch_01}
  - {rel: evidenced_by, to: ev_arch_01, origin: observed}
---

# Use SQLite Graph Tables
""",
    )
    _write(
        repo / "person" / "bob.md",
        """\
---
type: person
title: Bob
x-id: person/bob
x-links:
  - {rel: reports_to, to: person/missing-boss, origin: stated}
---

# Bob
""",
    )

    fixed_now = datetime(2026, 11, 25, 14, 0, 0, tzinfo=UTC)
    client = MemoryClient(db_path=":memory:", user_id="u1", clock=lambda: fixed_now)
    try:
        # Insert the episode into Myelin-AI's events table
        ev_time = datetime(2026, 11, 23, 16, 30, 0, tzinfo=UTC)
        client.add(
            "Architecture review settled on additive SQLite tables.",
            event=Event(event_id="ev_arch_01", type="meeting", anchor_datetime=ev_time),
        )

        # Non-strict sync validates event targets cleanly, warns on dangling target & missing_since_fallback
        report = client.sync_pages(repo, strict=False)
        assert report.entities_synced == 2
        assert report.edges_synced == 3
        codes = {w.code for w in report.warnings}
        assert "dangling_target" in codes
        assert "missing_since_fallback" in codes
        # No dangling_target warning for decision/use-sqlite's event targets!
        dangling_entities = {w.entity_id for w in report.warnings if w.code == "dangling_target"}
        assert dangling_entities == {"person/bob"}

        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        # decision/use-sqlite links inherited events.anchor_datetime as since!
        dec_edges = backend.list_edges(
            user_id="u1", entity_id="decision/use-sqlite", direction="out"
        )
        assert len(dec_edges) == 2
        assert all(e.t_valid == ev_time for e in dec_edges)

        # Strict mode rejects dangling targets
        with pytest.raises(SyncError, match="dangling_target"):
            client.sync_pages(repo, strict=True)

        # Duplicate x-id across two files raises SyncError even in non-strict mode
        _write(
            repo / "person" / "bob-dup.md",
            "---\ntype: person\ntitle: Bob Dup\nx-id: person/bob\n---\n# Bob Dup\n",
        )
        with pytest.raises(SyncError, match="duplicate x-id"):
            client.sync_pages(repo, strict=False)
    finally:
        client.close()


def test_pr1_polish_close_entity_pipe_ids_and_temporal_validation():
    backend = SqliteBackend()
    try:
        # close_entity on missing id must not leave an unclosed implicit transaction
        assert backend.close_entity(
            "person/nobody",
            user_id="u1",
            t_invalid=datetime(2026, 1, 10, tzinfo=UTC),
        ) is False
        assert backend._conn.in_transaction is False

        # Temporal validation raises ValueError (not AssertionError / silent NULL)
        with pytest.raises(ValueError, match="t_invalid"):
            backend.close_entity("person/a", user_id="u1", t_invalid=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="t_invalid"):
            backend.close_edge("edge_1", user_id="u1", t_invalid=None)  # type: ignore[arg-type]

        # Entity IDs containing '|' work cleanly in depth-2 neighbors() CTE
        t0 = datetime(2026, 1, 1, tzinfo=UTC)
        for eid in ("a|1", "b|2", "c|3"):
            backend.upsert_entity(
                myelin.Entity(id=eid, user_id="u1", type="person", name=eid, t_valid=t0)
            )
        backend.upsert_edge(
            myelin.Edge(
                id="e1",
                user_id="u1",
                src_id="a|1",
                predicate="works_with",
                dst_id="b|2",
                origin="stated",
                t_valid=t0,
                recorded_at=t0,
            )
        )
        backend.upsert_edge(
            myelin.Edge(
                id="e2",
                user_id="u1",
                src_id="b|2",
                predicate="works_with",
                dst_id="c|3",
                origin="stated",
                t_valid=t0,
                recorded_at=t0,
            )
        )
        # 2-cycle back to origin must not expand origin again
        backend.upsert_edge(
            myelin.Edge(
                id="e_back",
                user_id="u1",
                src_id="b|2",
                predicate="works_with",
                dst_id="a|1",
                origin="stated",
                t_valid=t0,
                recorded_at=t0,
            )
        )
        hops = backend.neighbors("a|1", user_id="u1", direction="out", depth=2)
        assert [(h, e.id) for h, e in hops] == [(1, "e1"), (2, "e2")]
    finally:
        backend.close()


def test_retired_page_with_superseded_and_open_links_strict_and_multicommit_rebuild(tmp_path):
    repo = tmp_path / "pages"
    _init_git_repo(repo)
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    for slug, name in (("person/mgr-a", "Mgr A"), ("person/mgr-b", "Mgr B")):
        _write(
            repo / f"{slug}.md",
            f"---\ntype: person\ntitle: {name}\nx-id: {slug}\ngenerated: 2026-01-01\n---\n\n# {name}\n",
        )
    # Active page with planned x-end MUST remain live (not retired) and empty ## Summary
    # MUST NOT bleed into ## Notes.
    _write(
        repo / "project" / "planned.md",
        """\
---
type: project
title: Planned Project
x-id: project/planned
x-status: active
x-end: 2027-01-01
generated: 2026-01-01
---

# Planned Project

## Summary

## Notes

Should not bleed into summary.
""",
    )
    # Retired page with two historical one-cardinality links (neither with explicit until)
    _write(
        repo / "person" / "departed.md",
        """\
---
type: person
title: Departed Member
x-id: person/departed
x-status: retired
until: 2026-12-01
x-links:
  - {rel: reports_to, to: person/mgr-a, since: 2026-01-01, origin: stated}
  - {rel: reports_to, to: person/mgr-b, since: 2026-06-01, origin: stated}
generated: 2026-01-01
---

# Departed Member
""",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Commit 1", date_iso="2026-01-02T00:00:00+00:00")

    client = MemoryClient(db_path=":memory:", user_id="u1")
    try:
        # Strict sync succeeds cleanly: no spurious overlapping_one_predicate warning!
        r1 = client.sync_pages(repo, strict=True)
        assert r1.warnings == []
        assert r1.entities_retired == 1

        backend = client._backend
        assert isinstance(backend, SqliteBackend)

        # Planned active project with x-end is live and has empty summary
        planned = backend.get_entity("project/planned", user_id="u1")
        assert planned is not None
        assert planned.t_invalid is None
        assert planned.summary == ""

        # Departed member's earlier reports_to closed at 2026-06-01, later closed at retirement 2026-12-01
        dep_edges = {
            e.dst_id: e
            for e in backend.list_edges(
                user_id="u1", entity_id="person/departed", direction="out", include_closed=True
            )
        }
        assert dep_edges["person/mgr-a"].t_invalid == datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        assert dep_edges["person/mgr-b"].t_invalid == datetime(2026, 12, 1, 0, 0, tzinfo=UTC)

        # Multi-commit edit on person/mgr-a -> incremental sync vs drop-and-rebuild stay identical!
        _write(
            repo / "person" / "mgr-a.md",
            """\
---
type: person
title: Mgr A
x-id: person/mgr-a
x-links:
  - {rel: works_with, to: person/mgr-b, since: 2026-02-01, origin: stated, confidence: null}
generated: 2026-01-01
---

# Mgr A
""",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "Commit 2 edit mgr-a", date_iso="2026-02-05T00:00:00+00:00")

        client.sync_pages(repo, strict=True)
        snap_incremental = _snapshot_graph_tables(backend)

        cur = backend._conn.cursor()
        for tbl in ("mentions", "flags", "edges", "entity_aliases", "entities"):
            cur.execute(f"DROP TABLE {tbl}")
        backend._conn.commit()
        backend._apply_migrations()

        client.sync_pages(repo, strict=True)
        assert _snapshot_graph_tables(backend) == snap_incremental
    finally:
        client.close()


def test_ontology_warnings_overlap_duplicate_tvalid_and_malformed_pages(tmp_path):
    repo = tmp_path / "pages"
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    _write(repo / "notes.md", "# Plain notes without front matter\nJust text.\n")
    _write(repo / "broken.md", "---\ntype: person\n---\n# Missing x-id\n")
    _write(
        repo / "person" / "mgr1.md",
        "---\ntype: person\ntitle: M1\nx-id: person/mgr1\ngenerated: 2026-01-01\n---\n# M1\n",
    )
    _write(
        repo / "person" / "mgr2.md",
        "---\ntype: person\ntitle: M2\nx-id: person/mgr2\ngenerated: 2026-01-01\n---\n# M2\n",
    )
    _write(
        repo / "tool" / "hammer.md",
        "---\ntype: tool\ntitle: Hammer\nx-id: tool/hammer\ngenerated: 2026-01-01\n---\n# Hammer\n",
    )
    _write(
        repo / "widget" / "odd.md",
        """\
---
type: gadget
title: Odd Widget
x-id: widget/odd
x-links:
  - {rel: invents, to: tool/hammer, since: 2026-05-01, until: 2026-04-01, origin: rumor}
generated: 2026-01-01
---
# Odd Widget
""",
    )
    _write(
        repo / "person" / "conflicted.md",
        """\
---
type: person
title: Conflicted
x-id: person/conflicted
x-links:
  - {rel: reports_to, to: tool/hammer, since: 2026-01-01, until: 2026-08-01, origin: stated}
  - {rel: reports_to, to: person/mgr1, since: 2026-06-01, origin: stated}
  - {rel: reports_to, to: person/mgr2, since: 2026-06-01, origin: stated}
generated: 2026-01-01
---
# Conflicted
""",
    )

    client = MemoryClient(db_path=":memory:", user_id="u1")
    try:
        report = client.sync_pages(repo, strict=False)
        codes = {w.code for w in report.warnings}
        assert "invalid_page" in codes
        assert "unknown_entity_type" in codes
        assert "unknown_predicate" in codes
        assert "unknown_origin" in codes
        assert "invalid_time_range" in codes
        assert "ontology_type_mismatch" in codes
        assert "overlapping_one_predicate" in codes
        assert "duplicate_one_predicate_t_valid" in codes
    finally:
        client.close()


def test_batched_sync_equivalence_rollback_and_scale(tmp_path, monkeypatch):
    import time

    # 1. Batched sync matches unbatched state identically (entities, aliases, edges, recorded_at, pruning).
    repo = tmp_path / "equiv"
    _init_git_repo(repo)
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    _write(
        repo / "person" / "boss.md",
        "---\ntype: person\ntitle: Boss\nx-id: person/boss\nx-aliases: [The Boss]\ngenerated: 2026-01-01\n---\n# Boss\n",
    )
    _write(
        repo / "person" / "worker.md",
        """\
---
type: person
title: Worker
x-id: person/worker
x-aliases: [W1]
x-links:
  - {rel: reports_to, to: person/boss, since: 2026-01-01, origin: stated}
generated: 2026-01-01
---

# Worker
""",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Seed", date_iso="2026-01-02T00:00:00+00:00")

    fixed_ts = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    client = MemoryClient(db_path=":memory:", user_id="u1", clock=lambda: fixed_ts)
    unbatched = MemoryClient(db_path=":memory:", user_id="u1", clock=lambda: fixed_ts)
    try:
        monkeypatch.setattr(unbatched._backend, "sync_graph_batch", None)
        r1 = client.sync_pages(repo, strict=True)
        r1_un = unbatched.sync_pages(repo, strict=True)
        assert r1.entities_synced == r1_un.entities_synced == 2
        assert r1.edges_synced == r1_un.edges_synced == 1
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        assert isinstance(unbatched._backend, SqliteBackend)
        assert _snapshot_graph_tables(backend) == _snapshot_graph_tables(unbatched._backend)

        # Modify worker aliases & remove edge in a second commit; verify batch pruning matches unbatched.
        _write(
            repo / "person" / "worker.md",
            "---\ntype: person\ntitle: Worker\nx-id: person/worker\nx-aliases: [W2]\ngenerated: 2026-01-01\n---\n# Worker\n",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "Drop edge", date_iso="2026-01-03T00:00:00+00:00")
        r2 = client.sync_pages(repo, strict=True)
        r2_un = unbatched.sync_pages(repo, strict=True)
        assert r2.edges_pruned == r2_un.edges_pruned == 1
        assert _snapshot_graph_tables(backend) == _snapshot_graph_tables(unbatched._backend)
        assert backend.list_edges(user_id="u1", entity_id="person/worker", direction="out") == []

        # Invalid batch item raises ValueError and rolls back cleanly without partial mutations.
        snap_before_err = _snapshot_graph_tables(backend)
        with pytest.raises(ValueError, match="entity.name"):
            backend.sync_graph_batch(
                [
                    myelin.Entity(
                        id="person/valid",
                        user_id="u1",
                        type="person",
                        name="Valid",
                        t_valid=datetime(2026, 1, 1, tzinfo=UTC),
                    ),
                    myelin.Entity(
                        id="person/broken",
                        user_id="u1",
                        type="person",
                        name="",
                        t_valid=datetime(2026, 1, 1, tzinfo=UTC),
                    ),
                ],
                {},
                user_id="u1",
            )
        assert _snapshot_graph_tables(backend) == snap_before_err
    finally:
        client.close()
        unbatched.close()

    # 2. Scale test: 600 linked OKF pages sync comfortably under 2.0s.
    big_repo = tmp_path / "scale600"
    _init_git_repo(big_repo)
    _write(big_repo / "ontology.yaml", ONTOLOGY_V01)
    _write(
        big_repo / "person" / "scott.md",
        "---\ntype: person\ntitle: Scott\nx-id: person/scott\ngenerated: 2026-01-01\n---\n# Scott\n",
    )
    for i in range(599):
        _write(
            big_repo / "commitment" / f"com-{i:04d}.md",
            f"---\ntype: commitment\ntitle: Commitment {i}\nx-id: commitment/com-{i:04d}\nx-links:\n  - {{rel: owed_by, to: person/scott, since: 2026-11-01, origin: stated}}\ngenerated: 2026-11-01\n---\n# Commitment {i}\n",
        )
    _git(big_repo, "add", ".")
    _git(big_repo, "commit", "-m", "Seed 600 pages", date_iso="2026-11-02T00:00:00+00:00")

    scale_db = tmp_path / "scale600.db"
    scale_client = MemoryClient(db_path=str(scale_db), user_id="u1")
    try:
        t0 = time.monotonic()
        scale_rep = scale_client.sync_pages(big_repo, strict=True)
        elapsed = time.monotonic() - t0
        assert scale_rep.entities_synced == 600
        assert scale_rep.edges_synced == 599
        assert elapsed < 2.0, f"600-page sync took {elapsed:.3f}s (>= 2.0s)"
    finally:
        scale_client.close()


def test_backfilled_entity_t_valid_uses_earliest_incident_link_before_generated(tmp_path):
    """Backfilled pages with later `generated` dates resolve at historical `as_of` via incident edges."""
    repo = tmp_path / "backfill-repo"
    _init_git_repo(repo)
    _write(repo / "ontology.yaml", ONTOLOGY_V01)
    _write(
        repo / "person" / "alice.md",
        """\
---
type: person
title: Alice
x-id: person/alice
x-links:
  - {rel: uses, to: tool/gamma, since: 2026-11-04, origin: observed}
  - {rel: owns, to: project/delta, since: 2026-11-20, origin: observed}
generated: 2026-12-01
---
# Alice
""",
    )
    _write(
        repo / "tool" / "gamma.md",
        """\
---
type: tool
title: Gamma Tool
x-id: tool/gamma
generated: 2026-12-01
---
# Gamma Tool
""",
    )
    _write(
        repo / "project" / "delta.md",
        """\
---
type: project
title: Project Delta
x-id: project/delta
generated: 2026-12-01
---
# Project Delta
""",
    )
    _write(
        repo / "decision" / "2026-11-15-adopt-gamma.md",
        """\
---
type: decision
title: Adopt Gamma
x-id: decision/2026-11-15-adopt-gamma
x-decided-at: 2026-11-15
generated: 2026-12-01
---
# Adopt Gamma
""",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Backfilled pages", date_iso="2026-12-01T12:00:00+00:00")

    client = MemoryClient(db_path=str(tmp_path / "backfill.db"), user_id="u1")
    try:
        rep = client.sync_pages(repo, strict=True)
        assert rep.entities_synced == 4

        # Both outgoing (Alice) and incoming-only (Gamma) entities resolve at 2026-11-10.
        alice_10 = client.entity("person/alice", as_of="2026-11-10")
        assert alice_10 is not None and alice_10.entity is not None
        assert "uses" in alice_10.links and "owns" not in alice_10.links

        gamma_10 = client.entity("tool/gamma", as_of="2026-11-10")
        assert gamma_10 is not None and gamma_10.entity is not None

        # 2026-11-20 edge (project/delta) is hidden at 2026-11-10 and visible at 2026-11-25.
        nb_10 = client.neighbors("person/alice", depth=1, as_of="2026-11-10")
        assert {edge.dst_id for _, edge in nb_10.hops} == {"tool/gamma"}
        nb_25 = client.neighbors("person/alice", depth=1, as_of="2026-11-25")
        assert {edge.dst_id for _, edge in nb_25.hops} == {"tool/gamma", "project/delta"}

        # Explicit x-decided-at overrides generated and keeps decision hidden before its date.
        assert client.entity("decision/2026-11-15-adopt-gamma", as_of="2026-11-10") is None
        dec_15 = client.entity("decision/2026-11-15-adopt-gamma", as_of="2026-11-15")
        assert dec_15 is not None and dec_15.entity is not None
    finally:
        client.close()
