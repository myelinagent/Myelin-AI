"""Tests for zero-LLM mention linking (link_mentions) and recall(about=...) (PR 5)."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

import myelin
from myelin import AmbiguousEntityError, Entity, MemoryClient, Mention, MentionLinkReport
from myelin.backends.sqlite import SqliteBackend


def _dt(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 6, day, hour, 0, tzinfo=UTC)


def test_public_mention_exports():
    assert "AmbiguousEntityError" in myelin.__all__
    assert "MentionLinkReport" in myelin.__all__
    assert "AmbiguousEntityError" in myelin.types.__all__
    assert "MentionLinkReport" in myelin.types.__all__


def test_link_mentions_precision_guards_boundaries_length_case_and_ambiguity():
    client = MemoryClient(user_id="u1")
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        t0 = _dt(1)

        # Unique entity with:
        # - short initial "J." (norm "j", < 3 chars -> ignored)
        # - paired initial "J. Doe" (norm "j doe", >= 3 chars -> matched)
        # - ambiguous first name "Jane" (shared with Jane Roe -> skipped)
        backend.upsert_entity(
            Entity(
                id="person/jane-doe",
                user_id="u1",
                type="person",
                name="Jane Doe",
                t_valid=t0,
                aliases=("J.", "J. Doe", "Jane"),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/jane-roe",
                user_id="u1",
                type="person",
                name="Jane Roe",
                t_valid=t0,
                aliases=("Jane",),
            )
        )
        # Entity with short alias "Ali" (3 chars) to test word-boundary guard vs "California"/"alignment"
        backend.upsert_entity(
            Entity(
                id="person/ali-khan",
                user_id="u1",
                type="person",
                name="Ali Khan",
                t_valid=t0,
                aliases=("Ali", "Al"),  # "Al" is 2 chars -> ignored
            )
        )
        # Entities with common-word single-token aliases ("Mark", "Bill", "May") + stopword ("the")
        backend.upsert_entity(
            Entity(
                id="person/mark-chen",
                user_id="u1",
                type="person",
                name="Mark Chen",
                t_valid=t0,
                aliases=("Mark", "the"),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/bill-wu",
                user_id="u1",
                type="person",
                name="Bill Wu",
                t_valid=t0,
                aliases=("Bill",),
            )
        )
        backend.upsert_entity(
            Entity(
                id="person/may-lin",
                user_id="u1",
                type="person",
                name="May Lin",
                t_valid=t0,
                aliases=("May",),
            )
        )

        # False-positive traps:
        m_sub = client.add("California alignment review with Al and J went well.")
        m_lower = client.add("We may mark the bill before the Friday deadline.")
        m_ambig = client.add("Jane sent the quarterly roadmap.")

        # True-positive matches:
        m_paired = client.add("J. Doe reviewed the migration checklist.")
        m_cap = client.add("Spoke with Mark and Bill about May's proposal.")
        m_ali = client.add("Ali presented the latency benchmarks.")
        m_index = client.add("Updated the release notes.", index_text="owner: Jane Doe")

        report = client.link_mentions()
        assert isinstance(report, MentionLinkReport)
        assert report.memories_scanned == 7

        # Substring, 1-2 char initials, lowercase common words, stopwords, ambiguous "Jane" -> ZERO mentions
        assert backend.mentions_for_memory(m_sub.id, user_id="u1") == []
        assert backend.mentions_for_memory(m_lower.id, user_id="u1") == []
        assert backend.mentions_for_memory(m_ambig.id, user_id="u1") == []

        # Paired initial, capitalized common-word names, word-boundary Ali, and index_text -> matched!
        assert [m.entity_id for m in backend.mentions_for_memory(m_paired.id, user_id="u1")] == [
            "person/jane-doe"
        ]
        assert {m.entity_id for m in backend.mentions_for_memory(m_cap.id, user_id="u1")} == {
            "person/mark-chen",
            "person/bill-wu",
            "person/may-lin",
        }
        assert [m.entity_id for m in backend.mentions_for_memory(m_ali.id, user_id="u1")] == [
            "person/ali-khan"
        ]
        assert [m.entity_id for m in backend.mentions_for_memory(m_index.id, user_id="u1")] == [
            "person/jane-doe"
        ]
    finally:
        client.close()


def test_link_mentions_incremental_watermark_since_and_targeted_entity_rescan():
    client = MemoryClient(user_id="u1")
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        t0 = _dt(1)

        backend.upsert_entity(
            Entity(
                id="project/orion",
                user_id="u1",
                type="project",
                name="Orion",
                t_valid=t0,
            )
        )

        # Two memories: one mentions Orion, one mentions no entity at all
        client.add("General lunch note with no entity.", t_valid=_dt(1))
        client.add("Orion launch review scheduled.", t_valid=_dt(2))
        client.add("Discussed Nova migration earlier.", t_valid=_dt(3))

        r1 = client.link_mentions()
        assert r1.memories_scanned == 3
        assert r1.mentions_added == 1
        assert r1.watermark_rowid is not None

        # Second incremental run scans ZERO memories (does not re-scan non-mentioning memories!)
        r2 = client.link_mentions()
        assert r2.memories_scanned == 0
        assert r2.mentions_added == 0

        # Adding one new memory scans ONLY that 1 new memory
        client.add("Orion hit its latency target.", t_valid=_dt(4))
        r3 = client.link_mentions()
        assert r3.memories_scanned == 1
        assert r3.mentions_added == 1
        assert len(backend.mentions_for_entity("project/orion", user_id="u1")) == 2

        # New entity added later -> targeted rescan catches historical mention without regressing watermark
        backend.upsert_entity(
            Entity(
                id="project/nova",
                user_id="u1",
                type="project",
                name="Nova",
                t_valid=t0,
            )
        )
        r_targeted = client.link_mentions(entity_ids=["project/nova"])
        assert r_targeted.memories_scanned == 4
        assert r_targeted.mentions_added == 1
        assert len(backend.mentions_for_entity("project/nova", user_id="u1")) == 1

        # Subsequent incremental run STILL scans 0 (watermark preserved)
        r4 = client.link_mentions()
        assert r4.memories_scanned == 0

        # since= filter scans only memories on/after given date
        r_since = client.link_mentions(since="2026-06-03")
        assert r_since.memories_scanned == 2
        assert r_since.mentions_added == 0  # already linked
    finally:
        client.close()


class _ToyEmbedder:
    """Deterministic 3-D embedder for testing hybrid vector + FTS pre-filtering."""

    def encode(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if "deploy" in low else 0.1,
            1.0 if "orion" in low else 0.05,
            1.0 if "urgent" in low else 0.2,
        ]


def test_recall_about_lexical_hybrid_prefilter_edge_cases_and_no_regression():
    client = MemoryClient(user_id="u1", embedder=_ToyEmbedder())
    try:
        backend = client._backend
        assert isinstance(backend, SqliteBackend)
        t0 = _dt(1)

        backend.upsert_entity(
            Entity(id="project/orion", user_id="u1", type="project", name="Orion", t_valid=t0)
        )
        backend.upsert_entity(
            Entity(id="person/jane-doe", user_id="u1", type="person", name="Jane Doe", t_valid=t0, aliases=("Jane",))
        )
        backend.upsert_entity(
            Entity(id="person/jane-roe", user_id="u1", type="person", name="Jane Roe", t_valid=t0, aliases=("Jane",))
        )
        backend.upsert_entity(
            Entity(id="project/empty", user_id="u1", type="project", name="Empty Project", t_valid=t0)
        )

        # Create 90 high-scoring distractor memories matching "deploy urgent" (exceeding
        # FTS shortlist top_k*2+50=70 for top_k=10) so post-filtering would starve Orion!
        for i in range(90):
            client.add(f"Urgent deploy deploy deploy runbook item {i} for general cluster.")

        # Sparse memory mentioning Orion with weaker raw TF on "deploy"
        m_orion = client.add("Orion had a minor deploy note on Tuesday.")
        m_tomb = client.add("Orion old tombstoned deploy note.")
        client.link_mentions()
        backend.transition_state(m_tomb.id, new_state="tombstoned")

        # Hybrid search with about="Orion" pre-filters BEFORE vector/FTS shortlisting
        hits_hybrid = client.recall("urgent deploy", about="Orion")
        assert [h.memory.id for h in hits_hybrid] == [m_orion.id]

        # Pure lexical (FTS5) search without embedder also avoids shortlist starvation
        lexical_client = MemoryClient(backend=backend, user_id="u1", cite_ranking=False)
        hits_fts = lexical_client.search("urgent deploy", top_k=5, about="Orion")
        assert [h.memory.id for h in hits_fts] == [m_orion.id]

        # Tombstoned mention is excluded even though mentions row stays for audit
        assert m_tomb.id not in {h.memory.id for h in hits_fts}

        # 0-match entity returns [] cleanly
        assert client.recall("deploy", about="project/nonexistent") == []
        # Existing entity with 0 mentions returns [] cleanly
        assert client.recall("deploy", about="Empty Project") == []

        # >1-match ambiguous entity raises AmbiguousEntityError (never merges memories)
        with pytest.raises(AmbiguousEntityError) as exc_info:
            client.recall("deploy", about="Jane")
        assert {m.id for m in exc_info.value.matches} == {
            "person/jane-doe",
            "person/jane-roe",
        }

        # When about is None, search ranking matches backend.search() without allowed_ids
        baseline = backend.search(query="urgent deploy", user_id="u1", top_k=5)
        unchanged = lexical_client.search("urgent deploy", top_k=5)
        assert [(h.memory.id, h.score) for h in unchanged] == [
            (h.memory.id, h.score) for h in baseline
        ]
    finally:
        client.close()
