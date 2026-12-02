"""SQLite-backed Backend implementation.

Single-file persistence with bi-temporal append-only fact storage,
event-anchored provenance, and apoptosis state tracking. Pure stdlib —
no compile step, no native deps. Layout:

  memories       : the live + quarantined substrate; tombstoned rows
                   move to `tombstones` so the active retrieval view
                   stays small.
  tombstones     : audit-trail rows. `search()` never reads from here.
  events         : event-provenance nodes referenced by memories.event_id.
  cite_events    : v1.2 — append-only cite event audit (FR-A1, FR-A6).
  abstain_events : v1.2 — append-only abstain event audit (FR-A6).

Indexes target the hot retrieval path: user_id + state for `search()`
and `list_memories()`, and the (user_id, t_valid) ordering used by
`as_of=t` reconstruction.

Retrieval is BM25 over a SQLite FTS5 index (``memories_fts``) kept in
step with the ``memories`` table, with English stemming. FTS5 ships with
the SQLite bundled in CPython, so the backend stays dependency-free; on a
SQLite built without it, search falls back to a token-overlap scan of the
user's memories.

When memories are stored with embedding vectors (``memory_vectors``) and a
query vector is supplied, search fuses the BM25 ranking with a cosine
ranking over those vectors. Vectors are compared by a full scan, which is
fast at the scale of one user's memories and needs no index; numpy is
used when installed.

v1.2 migration discipline: ``_apply_migrations`` is idempotent on every
connect. ``PRAGMA table_info`` introspection adds missing columns; new
tables use ``CREATE TABLE IF NOT EXISTS``. A v1 substrate opens cleanly
under v1.2 code with no data loss; equation collapses to v1 form when
new fields default to 0/NULL.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from array import array
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from myelin.types import Edge, Entity, Event, Flag, GraphStats, Memory, Mention, SearchResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    content         TEXT NOT NULL,
    metadata_json   TEXT NOT NULL,
    event_id        TEXT,
    t_valid         TEXT NOT NULL,
    t_invalid       TEXT,
    confidence      REAL NOT NULL DEFAULT 0.5,
    importance      REAL NOT NULL DEFAULT 0.5,
    health_state    TEXT NOT NULL DEFAULT 'healthy',
    quarantine_entered_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_user_state
    ON memories(user_id, health_state);
CREATE INDEX IF NOT EXISTS idx_memories_user_tvalid
    ON memories(user_id, t_valid);

CREATE TABLE IF NOT EXISTS tombstones (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    content         TEXT NOT NULL,
    metadata_json   TEXT NOT NULL,
    event_id        TEXT,
    t_valid         TEXT NOT NULL,
    t_invalid       TEXT,
    confidence      REAL NOT NULL DEFAULT 0.5,
    importance      REAL NOT NULL DEFAULT 0.5,
    health_state    TEXT NOT NULL DEFAULT 'tombstoned',
    quarantine_entered_at TEXT,
    tombstoned_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    event_id        TEXT PRIMARY KEY,
    type            TEXT NOT NULL DEFAULT '',
    anchor_datetime TEXT,
    location        TEXT NOT NULL DEFAULT '',
    participant_ids TEXT NOT NULL DEFAULT '[]',
    evidence_turn_ids TEXT NOT NULL DEFAULT '[]'
);
"""

# v1.2 new tables. CREATE IF NOT EXISTS is idempotent on its own; this
# block runs after the original _SCHEMA. ALTER TABLE additions on the
# pre-existing memories and tombstones tables are handled separately
# via PRAGMA introspection in ``_apply_migrations`` because SQLite has
# no native "ALTER TABLE IF NOT EXISTS COLUMN".
_SCHEMA_V1_2_NEW_TABLES = """
CREATE TABLE IF NOT EXISTS cite_events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id           TEXT    NOT NULL,
    answer_correct      INTEGER NOT NULL CHECK (answer_correct IN (0, 1)),
    session_id          TEXT,
    query_hash_or_text  TEXT,
    cited_at            TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cite_events_memory_id
    ON cite_events(memory_id);
CREATE INDEX IF NOT EXISTS idx_cite_events_cited_at
    ON cite_events(cited_at);

CREATE TABLE IF NOT EXISTS abstain_events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    query_hash_or_text  TEXT,
    session_id          TEXT,
    recorded_at         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_abstain_events_recorded_at
    ON abstain_events(recorded_at);
"""

# v1.2 cite-signal columns added to memories and tombstones via
# idempotent ALTER. Each tuple is (column_name, sql_fragment).
_V1_2_CITE_COLUMNS = (
    ("cite_correct_count",   "cite_correct_count INTEGER NOT NULL DEFAULT 0"),
    ("cite_incorrect_count", "cite_incorrect_count INTEGER NOT NULL DEFAULT 0"),
    ("last_cited_at",        "last_cited_at TEXT"),
)

# Full-text index over live memories. Only ``content`` is searchable;
# ``user_id`` rides along as a filter. ``memories_fts_rows`` maps each
# memory to its row in the index so one memory can be updated or removed
# without scanning the index.
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    user_id UNINDEXED,
    tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS memories_fts_rows (
    memory_id   TEXT PRIMARY KEY,
    fts_rowid   INTEGER NOT NULL UNIQUE
);
"""

# Embedding vectors for hybrid search, unit length, float32.
_VECTOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_id   TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    vector      BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_vectors_user ON memory_vectors(user_id);
"""

_SCHEMA_GRAPH = """
CREATE TABLE IF NOT EXISTS entities (
    id          TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    type        TEXT NOT NULL,
    name        TEXT NOT NULL,
    summary     TEXT NOT NULL DEFAULT '',
    page_path   TEXT NOT NULL DEFAULT '',
    page_commit TEXT,
    attrs_json  TEXT NOT NULL DEFAULT '{}',
    t_valid     TEXT NOT NULL,
    t_invalid   TEXT,
    PRIMARY KEY (user_id, id)
);
CREATE INDEX IF NOT EXISTS idx_entities_user_type
    ON entities(user_id, type);

CREATE TABLE IF NOT EXISTS entity_aliases (
    user_id     TEXT NOT NULL,
    alias_norm  TEXT NOT NULL,
    entity_id   TEXT NOT NULL,
    PRIMARY KEY (user_id, alias_norm, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_entity_aliases_entity
    ON entity_aliases(user_id, entity_id);

CREATE TABLE IF NOT EXISTS edges (
    id          TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    src_id      TEXT NOT NULL,
    predicate   TEXT NOT NULL,
    dst_id      TEXT NOT NULL,
    origin      TEXT NOT NULL,
    attrs_json  TEXT NOT NULL DEFAULT '{}',
    confidence  REAL NOT NULL DEFAULT 0.5,
    event_id    TEXT,
    page_commit TEXT,
    t_valid     TEXT NOT NULL,
    t_invalid   TEXT,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (user_id, id)
);
CREATE INDEX IF NOT EXISTS idx_edges_src
    ON edges(user_id, src_id, predicate);
CREATE INDEX IF NOT EXISTS idx_edges_dst
    ON edges(user_id, dst_id, predicate);

CREATE TABLE IF NOT EXISTS mentions (
    memory_id   TEXT NOT NULL,
    entity_id   TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    method      TEXT NOT NULL,
    PRIMARY KEY (memory_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_mentions_entity
    ON mentions(user_id, entity_id);

CREATE TABLE IF NOT EXISTS flags (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    target_id   TEXT,
    note        TEXT NOT NULL,
    source      TEXT,
    created_at  TEXT NOT NULL,
    resolved_at TEXT,
    resolution  TEXT
);
CREATE INDEX IF NOT EXISTS idx_flags_user_open
    ON flags(user_id, resolved_at);

CREATE TABLE IF NOT EXISTS graph_meta (
    user_id     TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);
"""

_VALID_EDGE_ORIGINS = frozenset({"stated", "observed", "inferred"})
_VALID_DIRECTIONS = frozenset({"out", "in", "both"})
_VALID_MENTION_METHODS = frozenset({"alias", "model", "curator"})
_VALID_FLAG_KINDS = frozenset({"entity", "edge", "memory", "missing"})

# Reciprocal-rank fusion of the lexical and vector rankings, in two
# parts (bench/results/fusion.md):
#
# * The body of the list uses a vector-heavy fusion with a large rank
#   constant. It finds the most evidence deep in the list, which is what
#   a token-budgeted context needs.
# * The first ``_HEAD_SIZE`` places use equal weights and a small rank
#   constant, so each ranking's best hits stay on top. The vector-heavy
#   fusion alone pushed the right short messages out of the top 10
#   (LoCoMo, all evidence in the top 10: 39.6% against 51.8%).
_RRF_K = 60
_LEXICAL_WEIGHT = 1.0
_VECTOR_WEIGHT = 2.0
_HEAD_SIZE = 20
_HEAD_RRF_K = 10
# How far down each ranking fusion looks.
_FUSION_DEPTH = 300

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+")
_QUERY_TERM_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset(
    "a an the is are was were be been being of in on at to for with and or not "
    "what who where when why how do does did this that these those i you he she "
    "it we they me him her us them my your his its our their s".split()
)


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _TOKEN_RE.findall(text)
        if t.lower() not in _STOPWORDS
    }


def _fuse(
    by_words: Sequence[str],
    by_vector: Sequence[str],
    lexical_weight: float,
    vector_weight: float,
    rank_constant: int,
) -> dict[str, float]:
    """Reciprocal-rank fusion of two rankings of memory ids."""
    fused: dict[str, float] = defaultdict(float)
    for weight, ranking in ((lexical_weight, by_words), (vector_weight, by_vector)):
        for rank, memory_id in enumerate(ranking):
            fused[memory_id] += weight / (rank_constant + rank)
    return fused


def _fts_query(text: str) -> str:
    """Turn free text into an FTS5 query matching any of its terms.

    Terms are quoted so punctuation and FTS5 operators in the text are
    never parsed as syntax. Returns "" when no searchable term is left.
    """
    terms = dict.fromkeys(
        t.lower()
        for t in _QUERY_TERM_RE.findall(text)
        if t.lower() not in _STOPWORDS
    )
    return " OR ".join(f'"{t}"' for t in terms)


# SQLite caps bound parameters per statement (999 on builds before
# 3.32), so IN (...) lookups are issued in chunks below that limit.
_MAX_SQL_PARAMS = 900


def _chunks(items: list[str]) -> Iterator[list[str]]:
    for start in range(0, len(items), _MAX_SQL_PARAMS):
        yield items[start : start + _MAX_SQL_PARAMS]


def _placeholders(n: int) -> str:
    return ",".join("?" * n)


def _unit_vector_bytes(vector: Sequence[float]) -> bytes:
    """Serialize ``vector`` as unit-length float32."""
    values = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in values))
    if not values or norm == 0.0 or not math.isfinite(norm):
        raise ValueError("embedding vector must be non-empty, finite and non-zero")
    return array("f", (x / norm for x in values)).tobytes()


def _indexed(content: str, index_text: str) -> str:
    """The text a memory is searched by: its content plus any extra
    index text."""
    return f"{content}\n{index_text}" if index_text else content


def _dt_to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.isoformat()


def _normalize_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _dt_to_utc_iso(dt: datetime | None) -> str | None:
    """Normalize naive or offset-aware datetimes to canonical UTC ISO strings."""
    norm = _normalize_utc(dt)
    return norm.isoformat() if norm is not None else None


def _iso_to_dt(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.fromisoformat(s)


def normalize_alias(text: str) -> str:
    """Lower-case, replace punctuation with spaces, and collapse whitespace."""
    cleaned = re.sub(r"[\W_]+", " ", text.lower())
    return " ".join(cleaned.split())


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_datetime(value: datetime | None, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{field_name} must be a datetime")
    norm = _normalize_utc(value)
    assert norm is not None
    return norm


def _temporal_sql(
    table_alias: str,
    as_of: datetime | None,
    *,
    include_closed: bool = False,
) -> tuple[str, list[Any]]:
    prefix = f"{table_alias}." if table_alias else ""
    if as_of is not None:
        t_iso = _dt_to_utc_iso(as_of)
        if include_closed:
            return f"{prefix}t_valid <= ?", [t_iso]
        return (
            f"{prefix}t_valid <= ? AND ({prefix}t_invalid IS NULL OR {prefix}t_invalid > ?)",
            [t_iso, t_iso],
        )
    if include_closed:
        return "", []
    return f"{prefix}t_invalid IS NULL", []


_UPSERT_ENTITY_SQL = """INSERT INTO entities
   (id, user_id, type, name, summary, page_path, page_commit,
    attrs_json, t_valid, t_invalid)
   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
   ON CONFLICT(user_id, id) DO UPDATE SET
       type = excluded.type,
       name = excluded.name,
       summary = excluded.summary,
       page_path = excluded.page_path,
       page_commit = excluded.page_commit,
       attrs_json = excluded.attrs_json,
       t_valid = excluded.t_valid,
       t_invalid = excluded.t_invalid"""

_UPSERT_EDGE_SQL = """INSERT INTO edges
   (id, user_id, src_id, predicate, dst_id, origin, attrs_json,
    confidence, event_id, page_commit, t_valid, t_invalid, recorded_at)
   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
   ON CONFLICT(user_id, id) DO UPDATE SET
       src_id = excluded.src_id,
       predicate = excluded.predicate,
       dst_id = excluded.dst_id,
       origin = excluded.origin,
       attrs_json = excluded.attrs_json,
       confidence = excluded.confidence,
       event_id = excluded.event_id,
       page_commit = excluded.page_commit,
       t_valid = excluded.t_valid,
       t_invalid = excluded.t_invalid,
       recorded_at = edges.recorded_at"""


def _prepare_entity_write(
    entity: Entity, *, aliases: Sequence[str] | None = None
) -> tuple[tuple[Any, ...], datetime, datetime | None, dict[str, Any], tuple[str, ...]]:
    _require_non_empty(entity.id, "entity.id")
    _require_non_empty(entity.user_id, "entity.user_id")
    _require_non_empty(entity.type, "entity.type")
    _require_non_empty(entity.name, "entity.name")

    t_valid = _require_datetime(entity.t_valid, "entity.t_valid")
    t_invalid = (
        _require_datetime(entity.t_invalid, "entity.t_invalid")
        if entity.t_invalid is not None
        else None
    )
    raw_aliases = entity.aliases if aliases is None else aliases
    norm_aliases = tuple(
        sorted(
            {
                norm
                for candidate in (entity.name, *raw_aliases)
                if (norm := normalize_alias(candidate))
            }
        )
    )
    attrs_copy = dict(entity.attrs)
    row = (
        entity.id,
        entity.user_id,
        entity.type,
        entity.name,
        entity.summary,
        entity.page_path,
        entity.page_commit,
        json.dumps(attrs_copy),
        t_valid.isoformat(),
        t_invalid.isoformat() if t_invalid is not None else None,
    )
    return row, t_valid, t_invalid, attrs_copy, norm_aliases


def _prepare_edge_write(edge: Edge) -> tuple[Any, ...]:
    _require_non_empty(edge.id, "edge.id")
    _require_non_empty(edge.user_id, "edge.user_id")
    _require_non_empty(edge.src_id, "edge.src_id")
    _require_non_empty(edge.predicate, "edge.predicate")
    _require_non_empty(edge.dst_id, "edge.dst_id")
    if edge.origin not in _VALID_EDGE_ORIGINS:
        raise ValueError(
            f"invalid edge origin {edge.origin!r}; expected one of {sorted(_VALID_EDGE_ORIGINS)}"
        )

    t_valid = _require_datetime(edge.t_valid, "edge.t_valid")
    recorded_at = _require_datetime(edge.recorded_at, "edge.recorded_at")
    t_invalid = (
        _require_datetime(edge.t_invalid, "edge.t_invalid")
        if edge.t_invalid is not None
        else None
    )
    return (
        edge.id,
        edge.user_id,
        edge.src_id,
        edge.predicate,
        edge.dst_id,
        edge.origin,
        json.dumps(dict(edge.attrs)),
        float(edge.confidence),
        edge.event_id,
        edge.page_commit,
        t_valid.isoformat(),
        t_invalid.isoformat() if t_invalid is not None else None,
        recorded_at.isoformat(),
    )


class SqliteBackend:
    """SQLite-backed substrate. See module docstring for layout.

    Thread-safe via a single lock around the connection. SQLite's
    serializable isolation handles the concurrent-reader case fine; the
    lock matters for the in-process counters and the multi-statement
    apoptosis transitions.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.RLock()
        # True while add_memories() is writing a batch, so each
        # add_memory() leaves the commit to the end of the batch.
        self._in_batch = False
        self._apply_migrations()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- migration ----------------------------------------------

    def _apply_migrations(self) -> None:
        """Idempotent schema migration. Runs on every connect.

        Steps:
        1. Apply original v1 schema (CREATE TABLE IF NOT EXISTS).
        2. PRAGMA-introspect memories + tombstones and add v1.2 cite
           columns where missing.
        3. Apply v1.2 new-table schema (CREATE TABLE IF NOT EXISTS).

        Idempotent: a v1.2 substrate opening under v1.2 code skips every
        ALTER and skips every CREATE because all columns + tables
        already exist.
        """
        with self._lock:
            cursor = self._conn.cursor()
            cursor.executescript(_SCHEMA)

            # v1.2 cite columns on memories
            existing_mem_cols = self._column_names("memories")
            for col_name, col_sql in _V1_2_CITE_COLUMNS:
                if col_name not in existing_mem_cols:
                    cursor.execute(
                        f"ALTER TABLE memories ADD COLUMN {col_sql}"
                    )

            # v1.2 cite columns on tombstones (mirror, for audit trail)
            existing_tomb_cols = self._column_names("tombstones")
            for col_name, col_sql in _V1_2_CITE_COLUMNS:
                if col_name not in existing_tomb_cols:
                    cursor.execute(
                        f"ALTER TABLE tombstones ADD COLUMN {col_sql}"
                    )

            if "shown_unused_count" not in self._column_names("memories"):
                cursor.execute(
                    "ALTER TABLE memories ADD COLUMN "
                    "shown_unused_count INTEGER NOT NULL DEFAULT 0"
                )
            if "related_support" not in self._column_names("memories"):
                cursor.execute(
                    "ALTER TABLE memories ADD COLUMN related_support REAL NOT NULL DEFAULT 0"
                )
            if "index_text" not in self._column_names("memories"):
                cursor.execute(
                    "ALTER TABLE memories ADD COLUMN index_text TEXT NOT NULL DEFAULT ''"
                )

            cursor.executescript(_SCHEMA_V1_2_NEW_TABLES)
            cursor.executescript(_VECTOR_SCHEMA)
            cursor.executescript(_SCHEMA_GRAPH)
            self._conn.commit()
            self._fts = self._init_fts()
            # user_id -> (memory ids, their vectors), built on first
            # vector search and dropped when that user's vectors change.
            self._vector_cache: dict[str, tuple[list[str], Any, int, int]] = {}

    def _init_fts(self) -> bool:
        """Create the full-text index, indexing any memories written
        before it existed. Returns False when this SQLite has no FTS5."""
        cursor = self._conn.cursor()
        try:
            cursor.executescript(_FTS_SCHEMA)
        except sqlite3.OperationalError:
            return False
        indexed = cursor.execute(
            "SELECT COUNT(*) FROM memories_fts_rows"
        ).fetchone()[0]
        stored = cursor.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        if indexed != stored:
            cursor.execute("DELETE FROM memories_fts")
            cursor.execute("DELETE FROM memories_fts_rows")
            cursor.execute(
                "INSERT INTO memories_fts (rowid, content, user_id) "
                "SELECT rowid, content || char(10) || index_text, user_id "
                "FROM memories"
            )
            cursor.execute(
                "INSERT INTO memories_fts_rows (memory_id, fts_rowid) "
                "SELECT id, rowid FROM memories"
            )
        self._conn.commit()
        return True

    def _column_names(self, table: str) -> set[str]:
        """Return the set of column names for ``table``. Uses
        ``PRAGMA table_info`` which is read-only and safe to call on
        the live connection."""
        cursor = self._conn.cursor()
        rows = cursor.execute(f"PRAGMA table_info({table})").fetchall()
        # PRAGMA table_info rows: (cid, name, type, notnull, dflt_value, pk)
        return {row[1] for row in rows}

    # ---- public Backend protocol ---------------------------------

    def add_memory(
        self,
        *,
        content: str,
        user_id: str,
        metadata: dict | None = None,
        event: Event | None = None,
        t_valid: datetime | None = None,
        confidence: float = 0.5,
        importance: float = 0.5,
        vector: Sequence[float] | None = None,
        index_text: str = "",
    ) -> Memory:
        vector_blob = _unit_vector_bytes(vector) if vector is not None else None
        if t_valid is None:
            t_valid = datetime.now(UTC)
        elif t_valid.tzinfo is None:
            t_valid = t_valid.replace(tzinfo=UTC)

        mem_id = str(uuid.uuid4())
        meta_dict = dict(metadata or {})

        with self._lock:
            if event is not None:
                self._upsert_event(event)
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO memories
                   (id, user_id, content, metadata_json, event_id,
                    t_valid, t_invalid, confidence, importance,
                    health_state, quarantine_entered_at, index_text)
                   VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, 'healthy', NULL, ?)""",
                (
                    mem_id,
                    user_id,
                    content,
                    json.dumps(meta_dict),
                    event.event_id if event else None,
                    _dt_to_iso(t_valid),
                    confidence,
                    importance,
                    index_text,
                ),
            )
            if self._fts:
                cur.execute(
                    "INSERT INTO memories_fts (content, user_id) VALUES (?, ?)",
                    (_indexed(content, index_text), user_id),
                )
                cur.execute(
                    "INSERT INTO memories_fts_rows (memory_id, fts_rowid) "
                    "VALUES (?, ?)",
                    (mem_id, cur.lastrowid),
                )
            if vector_blob is not None:
                self._write_vector(cur, mem_id, user_id, vector_blob)
            if not self._in_batch:
                self._conn.commit()

        return Memory(
            id=mem_id,
            content=content,
            user_id=user_id,
            t_valid=t_valid,
            metadata=meta_dict,
            event=event,
            confidence=confidence,
            importance=importance,
            health_state="healthy",
            index_text=index_text,
        )

    def add_memories(self, records: Sequence[Mapping[str, Any]]) -> list[Memory]:
        """Write several memories in one transaction.

        Each record holds the keyword arguments of :meth:`add_memory`.
        Either every record is stored or, if one fails, none is.
        """
        with self._lock:
            self._in_batch = True
            try:
                stored = [self.add_memory(**record) for record in records]
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                self._vector_cache.clear()
                raise
            finally:
                self._in_batch = False
        return stored

    def search(
        self,
        *,
        query: str,
        user_id: str,
        top_k: int = 10,
        as_of: datetime | None = None,
        query_vector: Sequence[float] | None = None,
        include_quarantined: bool = False,
        include_superseded: bool = False,
        allowed_ids: Collection[str] | None = None,
    ) -> list[SearchResult]:
        """Rank the user's memories against ``query``.

        By default only memories that are healthy and current are
        returned: quarantined memories are hidden, and so are memories
        whose ``t_invalid`` is set (a later fact replaced them). With
        ``as_of``, validity is judged at that moment instead, so a
        replaced fact is found for a time when it still held. The two
        ``include_*`` flags lift those filters.

        When ``allowed_ids`` is given, retrieval restricts candidate scoring
        to that set of memory ids before shortlisting or vector fusion; when
        ``allowed_ids`` is None, the search path is unchanged.
        """
        if top_k <= 0:
            return []
        allowed_set: frozenset[str] | None = None
        if allowed_ids is not None:
            allowed_set = frozenset(allowed_ids)
            if not allowed_set:
                return []
        if as_of is not None and as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=UTC)

        def visible(mem: Memory) -> bool:
            if not include_quarantined and mem.health_state != "healthy":
                return False
            if as_of is None:
                return include_superseded or mem.t_invalid is None
            if mem.t_valid > as_of:
                return False
            return include_superseded or mem.t_invalid is None or mem.t_invalid > as_of

        if query_vector is not None:
            fused = self._search_hybrid(
                query, user_id, top_k, query_vector, visible, allowed_ids=allowed_set
            )
            if fused is not None:
                return fused
        if self._fts:
            return self._search_fts(
                query, user_id, top_k, visible,
                current_only=as_of is None and not include_superseded,
                healthy_only=not include_quarantined,
                allowed_ids=allowed_set,
            )
        q_tokens = _tokens(query)
        if not q_tokens:
            return []
        if allowed_set is not None:
            rows = [
                m
                for m in self.get_batch(sorted(allowed_set))
                if m.user_id == user_id and visible(m)
            ]
        else:
            rows = [m for m in self._scan_for_user(user_id, as_of=None) if visible(m)]
        scored: list[tuple[float, Memory]] = []
        for mem in rows:
            score = self._score(mem, q_tokens)
            if score > 0:
                scored.append((score, mem))
        scored.sort(key=lambda kv: (-kv[0], kv[1].id))
        return [SearchResult(memory=m, score=s) for s, m in scored[:top_k]]

    # ---- vectors and hybrid search -------------------------------

    supports_vectors = True

    def set_vector(self, memory_id: str, vector: Sequence[float]) -> bool:
        """Store or replace the embedding of a live memory. Returns False
        for an unknown or tombstoned id."""
        blob = _unit_vector_bytes(vector)
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT user_id FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return False
            self._write_vector(cur, memory_id, row[0], blob)
            self._conn.commit()
            return True

    def memories_without_vectors(
        self, user_id: str | None = None, *, vector_bytes: int | None = None
    ) -> list[Memory]:
        """Live memories that have no embedding stored, oldest first. With
        ``vector_bytes``, also those whose stored embedding is a different
        size, which is what another embedding model leaves behind."""
        usable = "SELECT memory_id FROM memory_vectors"
        params: list[Any] = []
        if vector_bytes is not None:
            usable += " WHERE length(vector) = ?"
            params.append(vector_bytes)
        sql = f"SELECT * FROM memories WHERE id NOT IN ({usable})"
        if user_id is not None:
            sql += " AND user_id = ?"
            params.append(user_id)
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql + " ORDER BY t_valid", params).fetchall()
            cols = [d[0] for d in cur.description]
            return self._rows_to_memories(
                [dict(zip(cols, r, strict=True)) for r in rows]
            )

    def _write_vector(
        self, cur: sqlite3.Cursor, memory_id: str, user_id: str, blob: bytes
    ) -> None:
        cur.execute(
            "INSERT INTO memory_vectors (memory_id, user_id, vector) VALUES (?, ?, ?) "
            "ON CONFLICT(memory_id) DO UPDATE SET vector = excluded.vector",
            (memory_id, user_id, blob),
        )
        self._vector_cache.pop(user_id, None)

    def _drop_vector(self, cur: sqlite3.Cursor, memory_id: str) -> None:
        row = cur.execute(
            "SELECT user_id FROM memory_vectors WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if row is not None:
            cur.execute("DELETE FROM memory_vectors WHERE memory_id = ?", (memory_id,))
            self._vector_cache.pop(row[0], None)

    def vectors_for(self, user_id: str) -> dict[str, Any]:
        """Stored embedding of each of ``user_id``'s memories, by id.
        Empty when none are stored."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT memory_id, vector FROM memory_vectors WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        if not rows:
            return {}
        # Only vectors of the most common size can be compared.
        size = max({len(r[1]) for r in rows}, key=[len(r[1]) for r in rows].count)
        return {r[0]: array("f", r[1]) for r in rows if len(r[1]) == size}

    def _vector_ranking(
        self,
        user_id: str,
        query_vector: Sequence[float],
        limit: int,
        *,
        allowed_ids: frozenset[str] | None = None,
    ) -> list[str]:
        """Memory ids of ``user_id`` by cosine similarity to the query,
        best first. Empty when the user has no vectors of that size."""
        query = array("f", _unit_vector_bytes(query_vector))
        # Fast sparse pre-filter: when allowed_ids is small and the full user
        # cache is not warm, query only those memory vectors directly.
        if allowed_ids is not None:
            if not allowed_ids:
                return []
            cached = self._vector_cache.get(user_id)
            version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            if (
                cached is not None
                and cached[2] == len(query)
                and cached[3] == version
            ):
                all_ids, all_vectors, _, _ = cached
                indices = [i for i, mid in enumerate(all_ids) if mid in allowed_ids]
                if not indices:
                    return []
                ids = [all_ids[i] for i in indices]
                if isinstance(all_vectors, list):
                    vectors: Any = [all_vectors[i] for i in indices]
                else:
                    vectors = all_vectors[indices]
            else:
                rows: list[tuple[str, bytes]] = []
                for chunk in _chunks(sorted(allowed_ids)):
                    rows.extend(
                        self._conn.execute(
                            "SELECT memory_id, vector FROM memory_vectors "
                            f"WHERE user_id = ? AND memory_id IN ({_placeholders(len(chunk))})",
                            [user_id, *chunk],
                        ).fetchall()
                    )
                rows = [r for r in rows if len(r[1]) == len(query) * query.itemsize]
                if not rows:
                    return []
                ids = [r[0] for r in rows]
                try:
                    import numpy as np
                except ImportError:
                    vectors = [array("f", r[1]) for r in rows]
                else:
                    vectors = np.frombuffer(
                        b"".join(r[1] for r in rows), dtype=np.float32
                    ).reshape(len(rows), len(query))
        else:
            # data_version moves when another connection commits, so vectors
            # written by another process are not missed.
            version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            cached = self._vector_cache.get(user_id)
            if cached is None or cached[2] != len(query) or cached[3] != version:
                rows = self._conn.execute(
                    "SELECT memory_id, vector FROM memory_vectors WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
                # Vectors from a different embedding model cannot be compared.
                rows = [r for r in rows if len(r[1]) == len(query) * query.itemsize]
                ids = [r[0] for r in rows]
                try:
                    import numpy as np
                except ImportError:
                    vectors = [array("f", r[1]) for r in rows]
                else:
                    vectors = np.frombuffer(
                        b"".join(r[1] for r in rows), dtype=np.float32
                    ).reshape(len(rows), len(query))
                cached = (ids, vectors, len(query), version)
                self._vector_cache[user_id] = cached
            ids, vectors, _, _ = cached
        if not ids:
            return []
        if isinstance(vectors, list):
            scores = [sum(a * b for a, b in zip(v, query, strict=True)) for v in vectors]
            order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
        else:
            import numpy as np

            scores = vectors @ np.frombuffer(query.tobytes(), dtype=np.float32)
            if 0 < limit < len(ids):
                # Pick the best ``limit`` first; sorting every score is the
                # slow part on a large store. Ties at the cut are kept.
                cut = np.partition(scores, len(ids) - limit)[len(ids) - limit]
                keep = np.flatnonzero(scores >= cut)
                order = keep[np.argsort(-scores[keep], kind="stable")].tolist()
            else:
                order = np.argsort(-scores, kind="stable").tolist()
        return [ids[i] for i in order[:limit]]

    def _lexical_ranking(
        self,
        query: str,
        user_id: str,
        limit: int,
        *,
        allowed_ids: frozenset[str] | None = None,
    ) -> list[str]:
        """Memory ids by lexical relevance, best first."""
        if self._fts:
            match = _fts_query(query)
            if not match:
                return []
            if allowed_ids is not None:
                scored_rows: list[tuple[float, str]] = []
                for chunk in _chunks(sorted(allowed_ids)):
                    chunk_rows = self._conn.execute(
                        "SELECT bm25(memories_fts) AS rank, r.memory_id "
                        "FROM memories_fts JOIN memories_fts_rows r "
                        "ON r.fts_rowid = memories_fts.rowid "
                        "WHERE memories_fts MATCH ? AND user_id = ? "
                        f"AND r.memory_id IN ({_placeholders(len(chunk))})",
                        [match, user_id, *chunk],
                    ).fetchall()
                    scored_rows.extend((float(r[0]), str(r[1])) for r in chunk_rows)
                scored_rows.sort(key=lambda item: (item[0], item[1]))
                return [mid for _, mid in scored_rows[:limit]]
            rows = self._conn.execute(
                "SELECT r.memory_id FROM memories_fts JOIN memories_fts_rows r "
                "ON r.fts_rowid = memories_fts.rowid "
                "WHERE memories_fts MATCH ? AND user_id = ? "
                "ORDER BY bm25(memories_fts), r.memory_id LIMIT ?",
                (match, user_id, limit),
            ).fetchall()
            return [r[0] for r in rows]
        q_tokens = _tokens(query)
        if not q_tokens:
            return []
        pool = (
            [m for m in self.get_batch(sorted(allowed_ids)) if m.user_id == user_id]
            if allowed_ids is not None
            else self._scan_for_user(user_id, as_of=None)
        )
        scored = [(self._score(m, q_tokens), m.id) for m in pool]
        return [i for s, i in sorted(scored, key=lambda p: (-p[0], p[1])) if s > 0][:limit]

    def _search_hybrid(
        self,
        query: str,
        user_id: str,
        top_k: int,
        query_vector: Sequence[float],
        visible: Callable[[Memory], bool],
        *,
        allowed_ids: frozenset[str] | None = None,
    ) -> list[SearchResult] | None:
        """Fuse the lexical and vector rankings. Returns None when the
        user has no comparable vectors, so the caller searches lexically."""
        depth = max(_FUSION_DEPTH, top_k)
        with self._lock:
            by_vector = self._vector_ranking(
                user_id, query_vector, depth, allowed_ids=allowed_ids
            )
            if not by_vector:
                return None
            by_words = self._lexical_ranking(
                query, user_id, depth, allowed_ids=allowed_ids
            )
            fused = _fuse(by_words, by_vector, _LEXICAL_WEIGHT, _VECTOR_WEIGHT, _RRF_K)
            ordered = sorted(fused, key=lambda i: (-fused[i], i))
            if _HEAD_SIZE > 0 and ordered:
                top = _fuse(by_words, by_vector, 1.0, 1.0, _HEAD_RRF_K)
                head = sorted(top, key=lambda i: (-top[i], i))[:_HEAD_SIZE]
                # Keep scores decreasing down the whole list.
                lift = fused[ordered[0]]
                for memory_id in head:
                    fused[memory_id] = lift + top[memory_id]
                in_head = set(head)
                ordered = head + [i for i in ordered if i not in in_head]
            memories = {m.id: m for m in self.get_batch(ordered)}
        results: list[SearchResult] = []
        for memory_id in ordered:
            memory = memories.get(memory_id)
            if memory is None or not visible(memory):
                continue
            results.append(SearchResult(memory=memory, score=fused[memory_id]))
            if len(results) >= top_k:
                break
        return results

    def _search_fts(
        self,
        query: str,
        user_id: str,
        top_k: int,
        visible: Callable[[Memory], bool],
        *,
        current_only: bool,
        healthy_only: bool,
        allowed_ids: frozenset[str] | None = None,
    ) -> list[SearchResult]:
        """BM25-ranked search over the full-text index.

        ``healthy_only`` and ``current_only`` are applied in SQL so that
        ``LIMIT`` counts only rows that can be returned; ``visible`` is
        the full check and also covers the point-in-time case, for which
        every match is fetched.
        """
        match = _fts_query(query)
        if not match:
            return []
        if allowed_ids is not None:
            with self._lock:
                ranked_rows: list[tuple[float, str]] = []
                for chunk in _chunks(sorted(allowed_ids)):
                    sql = (
                        "SELECT bm25(memories_fts) AS rank, r.memory_id "
                        "FROM memories_fts "
                        "JOIN memories_fts_rows r ON r.fts_rowid = memories_fts.rowid "
                        "JOIN memories m ON m.id = r.memory_id "
                        "WHERE memories_fts MATCH ? AND memories_fts.user_id = ? "
                        f"AND r.memory_id IN ({_placeholders(len(chunk))})"
                    )
                    if healthy_only:
                        sql += " AND m.health_state = 'healthy'"
                    if current_only:
                        sql += " AND m.t_invalid IS NULL"
                    rows = self._conn.execute(sql, [match, user_id, *chunk]).fetchall()
                    ranked_rows.extend((float(r[0]), str(r[1])) for r in rows)
                ranked_rows.sort(key=lambda item: (item[0], item[1]))
                if current_only and healthy_only:
                    ranked_rows = ranked_rows[:top_k]
                memories = {m.id: m for m in self.get_batch([mid for _, mid in ranked_rows])}
            results: list[SearchResult] = []
            for rank, memory_id in ranked_rows:
                memory = memories.get(memory_id)
                if memory is None or not visible(memory):
                    continue
                results.append(SearchResult(memory=memory, score=-rank))
                if len(results) >= top_k:
                    break
            return results

        def run(shortlist: int | None) -> list[Any]:
            # With a shortlist, the best matches are picked inside the
            # index before any memory row is read; without one, every
            # match is joined, which is slow when the query's words are
            # common in a large store.
            inner = (
                "SELECT rowid AS fts_rowid, bm25(memories_fts) AS rank "
                "FROM memories_fts WHERE memories_fts MATCH ? AND user_id = ?"
            )
            params: list[Any] = [match, user_id]
            if shortlist is not None:
                inner += " ORDER BY rank LIMIT ?"
                params.append(shortlist)
            sql = (
                f"SELECT r.memory_id, f.rank FROM ({inner}) f "
                "JOIN memories_fts_rows r ON r.fts_rowid = f.fts_rowid "
                "JOIN memories m ON m.id = r.memory_id WHERE 1"
            )
            if healthy_only:
                sql += " AND m.health_state = 'healthy'"
            if current_only:
                sql += " AND m.t_invalid IS NULL"
            sql += " ORDER BY f.rank, r.memory_id"
            if current_only:
                sql += " LIMIT ?"
                params.append(top_k)
            return self._conn.execute(sql, params).fetchall()

        with self._lock:
            # Point-in-time searches need every match (see docstring).
            shortlist = top_k * 2 + 50 if current_only else None
            ranked = run(shortlist)
            if shortlist is not None and len(ranked) < top_k:
                # Filters removed too many of the shortlist; do it in full.
                ranked = run(None)
            memories = {m.id: m for m in self.get_batch([r[0] for r in ranked])}
        results = []
        for memory_id, rank in ranked:
            memory = memories.get(memory_id)
            if memory is None or not visible(memory):
                continue
            # bm25() is lower-is-better and negative; expose it as a
            # higher-is-better score.
            results.append(SearchResult(memory=memory, score=-rank))
            if len(results) >= top_k:
                break
        return results

    def get(self, memory_id: str) -> Memory | None:
        found = self.get_batch([memory_id])
        return found[0] if found else None

    def get_batch(self, memory_ids: Sequence[str]) -> list[Memory]:
        """Fetch several memories by id without one query per id.

        Returns live (non-tombstoned) memories in the order their ids
        were first requested. Unknown and tombstoned ids are omitted,
        and a repeated id yields one memory.
        """
        ids = list(dict.fromkeys(memory_ids))
        if not ids:
            return []
        with self._lock:
            cur = self._conn.cursor()
            raw: list[dict[str, Any]] = []
            for chunk in _chunks(ids):
                rows = cur.execute(
                    "SELECT * FROM memories WHERE id IN "
                    f"({_placeholders(len(chunk))}) "
                    "AND health_state != 'tombstoned'",
                    chunk,
                ).fetchall()
                cols = [d[0] for d in cur.description]
                raw.extend(dict(zip(cols, r, strict=True)) for r in rows)
            by_id = {m.id: m for m in self._rows_to_memories(raw)}
        return [by_id[i] for i in ids if i in by_id]

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        metadata: dict | None = None,
    ) -> Memory:
        with self._lock:
            existing = self.get(memory_id)
            if existing is None:
                raise KeyError(f"Memory {memory_id!r} not found or tombstoned")
            new_content = content if content is not None else existing.content
            new_meta = (
                metadata if metadata is not None else existing.metadata
            )
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE memories SET content = ?, metadata_json = ? WHERE id = ?",
                (new_content, json.dumps(new_meta), memory_id),
            )
            if self._fts and new_content != existing.content:
                self._reindex(cur, memory_id, new_content, existing.index_text)
            self._conn.commit()
            existing.content = new_content
            existing.metadata = new_meta
            return existing

    def _clamp_mention_watermark(self, cur: sqlite3.Cursor) -> None:
        """Clamp persisted mention-scan rowid watermarks after deleting from memories.

        SQLite reuses the highest rowid when the tail row is deleted from a table
        without AUTOINCREMENT; clamping to COALESCE(MAX(rowid), 0) guarantees the
        next inserted memory is never skipped by incremental link_mentions().
        """
        cur.execute(
            "UPDATE graph_meta "
            "SET value = CAST(MIN(CAST(value AS INTEGER), "
            "    COALESCE((SELECT MAX(rowid) FROM memories), 0)) AS TEXT) "
            "WHERE key = 'mention_scan_rowid'"
        )

    def delete(self, memory_id: str) -> bool:
        # Hard delete — for caller-initiated removal. Apoptosis uses
        # `transition_state(... new_state='tombstoned')` which preserves
        # the audit trail; an explicit delete removes that trail too, so
        # the content and its cite history are gone from every table.
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            deleted_live = cur.rowcount
            deleted = deleted_live
            if deleted_live > 0:
                self._clamp_mention_watermark(cur)
            self._unindex(cur, memory_id)
            self._drop_vector(cur, memory_id)
            cur.execute("DELETE FROM tombstones WHERE id = ?", (memory_id,))
            deleted += cur.rowcount
            cur.execute(
                "DELETE FROM cite_events WHERE memory_id = ?", (memory_id,)
            )
            cur.execute(
                "DELETE FROM mentions WHERE memory_id = ?", (memory_id,)
            )
            self._conn.commit()
            return deleted > 0

    def list_memories(
        self,
        *,
        user_id: str,
        include_tombstoned: bool = False,
        only_healthy: bool = False,
    ) -> list[Memory]:
        with self._lock:
            cur = self._conn.cursor()
            if only_healthy:
                rows = cur.execute(
                    "SELECT * FROM memories WHERE user_id = ? AND health_state = 'healthy' "
                    "ORDER BY t_valid",
                    (user_id,),
                ).fetchall()
            else:
                rows = cur.execute(
                    "SELECT * FROM memories WHERE user_id = ? ORDER BY t_valid",
                    (user_id,),
                ).fetchall()
            cols = [d[0] for d in cur.description]
            live = self._rows_to_memories(
                [dict(zip(cols, r, strict=True)) for r in rows]
            )
            if not include_tombstoned:
                return live
            # Tombstones table has an extra `tombstoned_at` column at the
            # end. SELECT * brings it through; _row_to_memory ignores
            # unknown keys so the shape lines up.
            tomb_rows = cur.execute(
                "SELECT * FROM tombstones WHERE user_id = ? ORDER BY tombstoned_at",
                (user_id,),
            ).fetchall()
            tomb_cols = [d[0] for d in cur.description]
            tombstoned = self._rows_to_memories(
                [dict(zip(tomb_cols, r, strict=True)) for r in tomb_rows]
            )
            return live + tombstoned

    def transition_state(
        self,
        memory_id: str,
        *,
        new_state: str,
        quarantine_entered_at: datetime | None = None,
    ) -> bool:
        if new_state not in {"healthy", "quarantined", "tombstoned"}:
            raise ValueError(f"invalid health_state {new_state!r}")
        with self._lock:
            cur = self._conn.cursor()
            if new_state == "tombstoned":
                # Move row from memories -> tombstones atomically.
                # Read with explicit column list (resilient to future ALTERs).
                existing = cur.execute(
                    "SELECT id, user_id, content, metadata_json, event_id, "
                    "t_valid, t_invalid, confidence, importance, health_state, "
                    "quarantine_entered_at, cite_correct_count, "
                    "cite_incorrect_count, last_cited_at "
                    "FROM memories WHERE id = ?",
                    (memory_id,),
                ).fetchone()
                if existing is None:
                    return False
                now_iso = _dt_to_iso(datetime.now(UTC))
                (mid, user_id, content, metadata_json, event_id,
                 t_valid, t_invalid, confidence, importance, _health_state,
                 quarantine_entered, cite_correct, cite_incorrect,
                 last_cited) = existing
                cur.execute(
                    """INSERT INTO tombstones
                       (id, user_id, content, metadata_json, event_id, t_valid,
                        t_invalid, confidence, importance, health_state,
                        quarantine_entered_at, tombstoned_at,
                        cite_correct_count, cite_incorrect_count, last_cited_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'tombstoned',
                               ?, ?, ?, ?, ?)""",
                    (mid, user_id, content, metadata_json, event_id,
                     t_valid, t_invalid, confidence, importance,
                     quarantine_entered, now_iso,
                     cite_correct, cite_incorrect, last_cited),
                )
                cur.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                self._clamp_mention_watermark(cur)
                self._unindex(cur, memory_id)
                self._drop_vector(cur, memory_id)
                self._conn.commit()
                return True

            cur.execute(
                "UPDATE memories SET health_state = ?, quarantine_entered_at = ? "
                "WHERE id = ?",
                (
                    new_state,
                    _dt_to_iso(quarantine_entered_at),
                    memory_id,
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def invalidate(
        self,
        memory_id: str,
        *,
        t_invalid: datetime,
        superseded_by: str | None = None,
    ) -> bool:
        """Mark a live memory as no longer current from ``t_invalid``.

        The memory stays in the store and in point-in-time search for
        moments before ``t_invalid``; it leaves current search. With
        ``superseded_by``, the id of the memory that replaced it is
        recorded in its metadata as ``_superseded_by``. Returns False for
        an unknown or tombstoned id.
        """
        if t_invalid.tzinfo is None:
            t_invalid = t_invalid.replace(tzinfo=UTC)
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT metadata_json FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return False
            metadata = json.loads(row[0])
            if superseded_by is not None:
                metadata["_superseded_by"] = superseded_by
            cur.execute(
                "UPDATE memories SET t_invalid = ?, metadata_json = ? WHERE id = ?",
                (
                    _dt_to_iso(t_invalid.astimezone(UTC)),
                    json.dumps(metadata),
                    memory_id,
                ),
            )
            self._conn.commit()
            return True

    # ---- v1.2 cite-event surface --------------------------------

    def set_related_support(self, user_id: str, support: Mapping[str, float]) -> None:
        """Store each memory's related support for ``user_id``; memories
        not in ``support`` are set to zero."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE memories SET related_support = 0 "
                "WHERE user_id = ? AND related_support != 0",
                (user_id,),
            )
            cur.executemany(
                "UPDATE memories SET related_support = ? WHERE id = ?",
                [(float(value), memory_id) for memory_id, value in support.items() if value],
            )
            self._conn.commit()

    def record_unused(self, memory_ids: Sequence[str]) -> int:
        """Count one "shown but not used" for each live memory in
        ``memory_ids``; returns how many were updated. Health is not
        affected: only ranking reads this counter."""
        ids = list(dict.fromkeys(memory_ids))
        updated = 0
        with self._lock:
            cur = self._conn.cursor()
            for chunk in _chunks(ids):
                cur.execute(
                    "UPDATE memories SET shown_unused_count = shown_unused_count + 1 "
                    f"WHERE id IN ({','.join('?' * len(chunk))}) "
                    "AND health_state != 'tombstoned'",
                    chunk,
                )
                updated += cur.rowcount
            self._conn.commit()
        return updated

    def record_cite(
        self,
        *,
        memory_id: str,
        answer_correct: bool,
        session_id: str | None,
        query: str | None,
        now: datetime,
    ) -> None:
        """Increment per-memory cite counter + insert cite_events row.

        Atomic per-memory: SQLite serializes ``UPDATE`` per-row.
        No-op when ``memory_id`` is unknown or tombstoned. The event
        row is NOT written on a race-miss (the memory was tombstoned
        between the client-side ``get`` and this call) — keeps audit
        consistent with apoptosis state.
        """
        counter_col = (
            "cite_correct_count" if answer_correct else "cite_incorrect_count"
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                f"UPDATE memories SET {counter_col} = {counter_col} + 1, "
                "last_cited_at = ? "
                "WHERE id = ? AND health_state != 'tombstoned'",
                (_dt_to_iso(now), memory_id),
            )
            if cur.rowcount == 0:
                # Memory tombstoned / unknown — skip the event row too.
                return
            cur.execute(
                "INSERT INTO cite_events "
                "(memory_id, answer_correct, session_id, "
                " query_hash_or_text, cited_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    memory_id,
                    1 if answer_correct else 0,
                    session_id,
                    query,
                    _dt_to_iso(now),
                ),
            )
            self._conn.commit()

    def record_abstain(
        self,
        *,
        query: str | None,
        session_id: str | None,
        now: datetime,
    ) -> None:
        """Record a zero-result retrieval event. FR-A6."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO abstain_events "
                "(query_hash_or_text, session_id, recorded_at) "
                "VALUES (?, ?, ?)",
                (query, session_id, _dt_to_iso(now)),
            )
            self._conn.commit()

    # ---- adapter-support helpers --------------------------------

    def _clear_all(self) -> None:
        """Wipe all memories, tombstones, events, cite_events,
        abstain_events. Used by the Mem0 adapter's ``reset()`` — not
        part of the public Backend Protocol.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM memories")
            if self._fts:
                cur.execute("DELETE FROM memories_fts")
                cur.execute("DELETE FROM memories_fts_rows")
            cur.execute("DELETE FROM memory_vectors")
            self._vector_cache.clear()
            cur.execute("DELETE FROM tombstones")
            cur.execute("DELETE FROM events")
            cur.execute("DELETE FROM cite_events")
            cur.execute("DELETE FROM abstain_events")
            cur.execute("DELETE FROM entities")
            cur.execute("DELETE FROM entity_aliases")
            cur.execute("DELETE FROM edges")
            cur.execute("DELETE FROM mentions")
            cur.execute("DELETE FROM flags")
            cur.execute("DELETE FROM graph_meta")
            self._conn.commit()

    def clear(self) -> None:
        """Wipe all stored rows across memories and graph tables."""
        self._clear_all()

    # ---- internals ----------------------------------------------

    def set_index_text(self, memory_id: str, index_text: str) -> bool:
        """Replace the extra text a live memory is findable by. Returns
        False for an unknown or tombstoned id."""
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT content FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return False
            cur.execute(
                "UPDATE memories SET index_text = ? WHERE id = ?",
                (index_text, memory_id),
            )
            if self._fts:
                self._reindex(cur, memory_id, row[0], index_text)
            self._conn.commit()
            return True

    def _reindex(
        self, cur: sqlite3.Cursor, memory_id: str, content: str, index_text: str
    ) -> None:
        cur.execute(
            "UPDATE memories_fts SET content = ? WHERE rowid = "
            "(SELECT fts_rowid FROM memories_fts_rows WHERE memory_id = ?)",
            (_indexed(content, index_text), memory_id),
        )

    def _unindex(self, cur: sqlite3.Cursor, memory_id: str) -> None:
        """Drop a memory from the full-text index (it left ``memories``)."""
        if self._fts:
            cur.execute(
                "DELETE FROM memories_fts WHERE rowid = "
                "(SELECT fts_rowid FROM memories_fts_rows WHERE memory_id = ?)",
                (memory_id,),
            )
            cur.execute(
                "DELETE FROM memories_fts_rows WHERE memory_id = ?", (memory_id,)
            )

    def _upsert_event(self, event: Event) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO events
               (event_id, type, anchor_datetime, location,
                participant_ids, evidence_turn_ids)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(event_id) DO UPDATE SET
                   type=excluded.type,
                   anchor_datetime=excluded.anchor_datetime,
                   location=excluded.location,
                   participant_ids=excluded.participant_ids,
                   evidence_turn_ids=excluded.evidence_turn_ids""",
            (
                event.event_id,
                event.type,
                _dt_to_iso(event.anchor_datetime),
                event.location,
                json.dumps(list(event.participant_ids)),
                json.dumps(list(event.evidence_turn_ids)),
            ),
        )

    def _scan_for_user(
        self, user_id: str, *, as_of: datetime | None
    ) -> list[Memory]:
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT * FROM memories WHERE user_id = ? AND health_state != 'tombstoned'",
                (user_id,),
            ).fetchall()
            cols = [d[0] for d in cur.description]
            out: list[Memory] = []
            t_cmp = (
                as_of.replace(tzinfo=UTC) if as_of and as_of.tzinfo is None else as_of
            )
            for mem in self._rows_to_memories(
                [dict(zip(cols, r, strict=True)) for r in rows]
            ):
                if t_cmp is not None:
                    if mem.t_valid > t_cmp:
                        continue
                    if mem.t_invalid is not None and mem.t_invalid <= t_cmp:
                        continue
                out.append(mem)
            return out

    def _score(self, mem: Memory, q_tokens: set[str]) -> float:
        c_tokens = _tokens(_indexed(mem.content, mem.index_text))
        overlap = len(c_tokens & q_tokens)
        if overlap == 0:
            return 0.0
        # Lightweight lexical score: overlap weighted by content density.
        # Mirrors the cortex T2Store's lexical-graph channel before BM25
        # fusion was added — good enough for the SDK's default backend.
        return overlap + 0.5 * (overlap / max(1, len(c_tokens)))

    def _load_events(self, event_ids: Iterable[str]) -> dict[str, Event]:
        """Load events by id, keyed by event_id. Unknown ids are absent."""
        ids = list(dict.fromkeys(event_ids))
        events: dict[str, Event] = {}
        cur = self._conn.cursor()
        for chunk in _chunks(ids):
            ev_rows = cur.execute(
                "SELECT * FROM events WHERE event_id IN "
                f"({_placeholders(len(chunk))})",
                chunk,
            ).fetchall()
            ev_cols = [d[0] for d in cur.description]
            for ev_row in ev_rows:
                ev = dict(zip(ev_cols, ev_row, strict=True))
                events[ev["event_id"]] = Event(
                    event_id=ev["event_id"],
                    type=ev.get("type", "") or "",
                    anchor_datetime=_iso_to_dt(ev.get("anchor_datetime")),
                    location=ev.get("location", "") or "",
                    participant_ids=tuple(
                        json.loads(ev.get("participant_ids") or "[]")
                    ),
                    evidence_turn_ids=tuple(
                        json.loads(ev.get("evidence_turn_ids") or "[]")
                    ),
                )
        return events

    def _rows_to_memories(self, rows: list[dict[str, Any]]) -> list[Memory]:
        """Convert rows to memories, loading all their events up front
        instead of issuing one event query per row."""
        events = self._load_events(
            r["event_id"] for r in rows if r.get("event_id")
        )
        return [self._row_to_memory(r, events) for r in rows]

    def _row_to_memory(
        self, row: dict[str, Any], events: dict[str, Event] | None = None
    ) -> Memory:
        ev_id = row.get("event_id")
        if not ev_id:
            event = None
        elif events is not None:
            event = events.get(ev_id)
        else:
            event = self._load_events([ev_id]).get(ev_id)
        return Memory(
            id=row["id"],
            content=row["content"],
            user_id=row["user_id"],
            t_valid=_iso_to_dt(row["t_valid"]),  # type: ignore[arg-type]
            t_invalid=_iso_to_dt(row.get("t_invalid")),
            metadata=json.loads(row["metadata_json"]),
            event=event,
            confidence=float(row.get("confidence", 0.5)),
            importance=float(row.get("importance", 0.5)),
            health_state=row.get("health_state", "healthy"),
            quarantine_entered_at=_iso_to_dt(
                row.get("quarantine_entered_at")
            ),
            # v1.2 cite fields — defaults preserve v1 behavior when
            # reading a substrate without these columns. row.get() with
            # default keeps the read tolerant.
            cite_correct_count=int(row.get("cite_correct_count") or 0),
            cite_incorrect_count=int(row.get("cite_incorrect_count") or 0),
            last_cited_at=_iso_to_dt(row.get("last_cited_at")),
            shown_unused_count=int(row.get("shown_unused_count") or 0),
            related_support=float(row.get("related_support") or 0.0),
            index_text=row.get("index_text") or "",
        )


    # ---- knowledge-graph storage (GraphBackend) ------------------

    def upsert_entity(
        self, entity: Entity, *, aliases: Sequence[str] | None = None
    ) -> Entity:
        row, t_valid, t_invalid, attrs_copy, norm_aliases = _prepare_entity_write(
            entity, aliases=aliases
        )

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(_UPSERT_ENTITY_SQL, row)
            cur.execute(
                "DELETE FROM entity_aliases WHERE user_id = ? AND entity_id = ?",
                (entity.user_id, entity.id),
            )
            if norm_aliases:
                cur.executemany(
                    "INSERT INTO entity_aliases (user_id, alias_norm, entity_id) "
                    "VALUES (?, ?, ?)",
                    [(entity.user_id, alias_norm, entity.id) for alias_norm in norm_aliases],
                )
            self._conn.commit()

        return Entity(
            id=entity.id,
            user_id=entity.user_id,
            type=entity.type,
            name=entity.name,
            t_valid=t_valid,
            summary=entity.summary,
            page_path=entity.page_path,
            page_commit=entity.page_commit,
            attrs=attrs_copy,
            aliases=norm_aliases,
            t_invalid=t_invalid,
        )

    def get_entity(
        self,
        entity_id: str,
        *,
        user_id: str,
        as_of: datetime | None = None,
        include_closed: bool = False,
    ) -> Entity | None:
        t_clause, t_params = _temporal_sql("", as_of, include_closed=include_closed)
        sql = "SELECT * FROM entities WHERE user_id = ? AND id = ?"
        params: list[Any] = [user_id, entity_id]
        if t_clause:
            sql += f" AND {t_clause}"
            params.extend(t_params)
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(sql, params).fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
            return self._rows_to_entities(
                cur, user_id, [dict(zip(cols, row, strict=True))]
            )[0]

    def find_entities(
        self, query: str, *, user_id: str, as_of: datetime | None = None
    ) -> list[Entity]:
        raw_q = query.strip()
        norm_q = normalize_alias(query)
        if not raw_q and not norm_q:
            return []

        match_clauses = ["e.id = ?"]
        params: list[Any] = [user_id, raw_q]
        if norm_q:
            match_clauses.append(
                "EXISTS (SELECT 1 FROM entity_aliases a "
                "WHERE a.user_id = e.user_id AND a.entity_id = e.id AND a.alias_norm = ?)"
            )
            params.append(norm_q)

        sql = (
            f"SELECT e.* FROM entities e "
            f"WHERE e.user_id = ? AND ({' OR '.join(match_clauses)})"
        )
        t_clause, t_params = _temporal_sql("e", as_of, include_closed=False)
        if t_clause:
            sql += f" AND {t_clause}"
            params.extend(t_params)
        sql += " ORDER BY CASE WHEN e.id = ? THEN 0 ELSE 1 END, e.name ASC, e.id ASC"
        params.append(raw_q)

        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql, params).fetchall()
            cols = [d[0] for d in cur.description]
            return self._rows_to_entities(
                cur, user_id, [dict(zip(cols, r, strict=True)) for r in rows]
            )

    def list_entities(
        self,
        *,
        user_id: str,
        entity_type: str | None = None,
        as_of: datetime | None = None,
        include_closed: bool = False,
    ) -> list[Entity]:
        sql = "SELECT * FROM entities WHERE user_id = ?"
        params: list[Any] = [user_id]
        if entity_type is not None:
            sql += " AND type = ?"
            params.append(entity_type)
        t_clause, t_params = _temporal_sql("", as_of, include_closed=include_closed)
        if t_clause:
            sql += f" AND {t_clause}"
            params.extend(t_params)
        sql += " ORDER BY name ASC, id ASC"

        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql, params).fetchall()
            cols = [d[0] for d in cur.description]
            return self._rows_to_entities(
                cur, user_id, [dict(zip(cols, r, strict=True)) for r in rows]
            )

    def close_entity(
        self, entity_id: str, *, user_id: str, t_invalid: datetime
    ) -> bool:
        t_iso = _require_datetime(t_invalid, "t_invalid").isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE entities SET t_invalid = ? "
                "WHERE user_id = ? AND id = ? AND t_invalid IS NULL",
                (t_iso, user_id, entity_id),
            )
            if cur.rowcount == 0:
                self._conn.rollback()
                return False
            cur.execute(
                "UPDATE edges SET t_invalid = ? "
                "WHERE user_id = ? AND (src_id = ? OR dst_id = ?) AND t_invalid IS NULL",
                (t_iso, user_id, entity_id, entity_id),
            )
            self._conn.commit()
            return True

    def alias_map(
        self, *, user_id: str, as_of: datetime | None = None
    ) -> dict[str, list[str]]:
        t_clause, t_params = _temporal_sql("e", as_of, include_closed=False)
        sql = (
            "SELECT a.alias_norm, a.entity_id "
            "FROM entity_aliases a "
            "JOIN entities e ON e.user_id = a.user_id AND e.id = a.entity_id "
            "WHERE a.user_id = ?"
        )
        params: list[Any] = [user_id]
        if t_clause:
            sql += f" AND {t_clause}"
            params.extend(t_params)
        sql += " ORDER BY a.alias_norm ASC, a.entity_id ASC"

        result: dict[str, list[str]] = defaultdict(list)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        for alias_norm, entity_id in rows:
            result[alias_norm].append(entity_id)
        return dict(result)

    def upsert_edge(self, edge: Edge) -> Edge:
        row_params = _prepare_edge_write(edge)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(_UPSERT_EDGE_SQL, row_params)
            self._conn.commit()
            row = cur.execute(
                "SELECT * FROM edges WHERE user_id = ? AND id = ?",
                (edge.user_id, edge.id),
            ).fetchone()
            cols = [d[0] for d in cur.description]
            return self._row_to_edge(dict(zip(cols, row, strict=True)))

    def get_edge(self, edge_id: str, *, user_id: str) -> Edge | None:
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT * FROM edges WHERE user_id = ? AND id = ?",
                (user_id, edge_id),
            ).fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
            return self._row_to_edge(dict(zip(cols, row, strict=True)))

    def close_edge(
        self, edge_id: str, *, user_id: str, t_invalid: datetime
    ) -> bool:
        t_iso = _require_datetime(t_invalid, "t_invalid").isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE edges SET t_invalid = ? "
                "WHERE user_id = ? AND id = ? AND t_invalid IS NULL",
                (t_iso, user_id, edge_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_events(self, event_ids: Sequence[str]) -> dict[str, Event]:
        """Load stored Event records by id. Unknown ids are omitted."""
        if not event_ids:
            return {}
        with self._lock:
            return self._load_events(event_ids)

    def prune_entity_edges(
        self,
        src_id: str,
        keep_edge_ids: Sequence[str],
        *,
        user_id: str,
    ) -> int:
        """Delete edges for ``(user_id, src_id)`` not in ``keep_edge_ids``.

        Used by page sync so reverting a page commit removes edges that are no
        longer declared on the page while surviving edges keep ``recorded_at``.
        """
        keep = set(keep_edge_ids)
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT id FROM edges WHERE user_id = ? AND src_id = ?",
                (user_id, src_id),
            ).fetchall()
            to_delete = [r[0] for r in rows if r[0] not in keep]
            if not to_delete:
                return 0
            deleted = 0
            for chunk in _chunks(to_delete):
                cur.execute(
                    "DELETE FROM edges WHERE user_id = ? AND src_id = ? "
                    f"AND id IN ({_placeholders(len(chunk))})",
                    [user_id, src_id, *chunk],
                )
                deleted += cur.rowcount
            self._conn.commit()
            return deleted

    def sync_graph_batch(
        self,
        entities: Sequence[Entity],
        edges_by_src: Mapping[str, Sequence[Edge]],
        *,
        user_id: str,
    ) -> tuple[int, int, int]:
        """Atomically upsert all synced entities, aliases, and edges in one transaction."""
        _require_non_empty(user_id, "user_id")
        if not entities:
            return 0, 0, 0

        entity_rows: list[tuple[Any, ...]] = []
        alias_delete_keys: list[tuple[str, str]] = []
        alias_insert_rows: list[tuple[str, str, str]] = []
        edge_rows: list[tuple[Any, ...]] = []
        keep_ids_by_src: dict[str, set[str]] = {}

        for entity in entities:
            row, _, _, _, norm_aliases = _prepare_entity_write(
                entity, aliases=entity.aliases
            )
            entity_rows.append(row)
            alias_delete_keys.append((entity.user_id, entity.id))
            for alias_norm in norm_aliases:
                alias_insert_rows.append((entity.user_id, alias_norm, entity.id))

            edges = edges_by_src.get(entity.id, ())
            keep_set: set[str] = set()
            for edge in edges:
                edge_rows.append(_prepare_edge_write(edge))
                keep_set.add(edge.id)
            keep_ids_by_src[entity.id] = keep_set

        with self._lock:
            cur = self._conn.cursor()
            try:
                existing_rows = cur.execute(
                    "SELECT src_id, id FROM edges WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
                to_delete_edges: list[tuple[str, str, str]] = [
                    (user_id, src_id, edge_id)
                    for src_id, edge_id in existing_rows
                    if src_id in keep_ids_by_src and edge_id not in keep_ids_by_src[src_id]
                ]

                cur.executemany(_UPSERT_ENTITY_SQL, entity_rows)
                cur.executemany(
                    "DELETE FROM entity_aliases WHERE user_id = ? AND entity_id = ?",
                    alias_delete_keys,
                )
                if alias_insert_rows:
                    cur.executemany(
                        "INSERT INTO entity_aliases (user_id, alias_norm, entity_id) "
                        "VALUES (?, ?, ?)",
                        alias_insert_rows,
                    )
                if edge_rows:
                    cur.executemany(_UPSERT_EDGE_SQL, edge_rows)
                edges_pruned = 0
                if to_delete_edges:
                    cur.executemany(
                        "DELETE FROM edges WHERE user_id = ? AND src_id = ? AND id = ?",
                        to_delete_edges,
                    )
                    edges_pruned = len(to_delete_edges)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

        return len(entity_rows), len(edge_rows), edges_pruned

    def list_edges(
        self,
        *,
        user_id: str,
        entity_id: str | None = None,
        predicate: str | None = None,
        direction: str = "both",
        as_of: datetime | None = None,
        include_closed: bool = False,
    ) -> list[Edge]:
        if direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"invalid direction {direction!r}; expected one of {sorted(_VALID_DIRECTIONS)}"
            )
        sql = "SELECT * FROM edges WHERE user_id = ?"
        params: list[Any] = [user_id]
        if entity_id is not None:
            if direction == "out":
                sql += " AND src_id = ?"
                params.append(entity_id)
            elif direction == "in":
                sql += " AND dst_id = ?"
                params.append(entity_id)
            else:
                sql += " AND (src_id = ? OR dst_id = ?)"
                params.extend([entity_id, entity_id])
        if predicate is not None:
            sql += " AND predicate = ?"
            params.append(predicate)
        t_clause, t_params = _temporal_sql("", as_of, include_closed=include_closed)
        if t_clause:
            sql += f" AND {t_clause}"
            params.extend(t_params)
        sql += " ORDER BY t_valid DESC, id ASC"

        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql, params).fetchall()
            cols = [d[0] for d in cur.description]
            return [
                self._row_to_edge(dict(zip(cols, r, strict=True)))
                for r in rows
            ]

    def neighbors(
        self,
        entity_id: str,
        *,
        user_id: str,
        predicate: str | None = None,
        direction: str = "both",
        depth: int = 1,
        as_of: datetime | None = None,
        limit: int = 100,
    ) -> list[tuple[int, Edge]]:
        if direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"invalid direction {direction!r}; expected one of {sorted(_VALID_DIRECTIONS)}"
            )
        if isinstance(depth, bool) or depth not in (1, 2):
            raise ValueError(f"invalid depth {depth!r}; expected 1 or 2")
        if limit <= 0:
            return []

        if direction == "out":
            dir_cond = "e.src_id = w.node"
            next_node = "e.dst_id"
        elif direction == "in":
            dir_cond = "e.dst_id = w.node"
            next_node = "e.src_id"
        else:
            dir_cond = "(e.src_id = w.node OR e.dst_id = w.node)"
            next_node = "CASE WHEN e.src_id = w.node THEN e.dst_id ELSE e.src_id END"

        t_clause, t_params = _temporal_sql("e", as_of, include_closed=False)
        extra_preds: list[str] = []
        extra_params: list[Any] = []
        if predicate is not None:
            extra_preds.append("e.predicate = ?")
            extra_params.append(predicate)
        if t_clause:
            extra_preds.append(t_clause)
            extra_params.extend(t_params)
        extra_sql = "".join(f" AND {cond}" for cond in extra_preds)

        sql = f"""
            WITH RECURSIVE walk(node, depth, path, edge_id) AS (
                SELECT ?, 0, char(31) || ? || char(31), NULL
                UNION ALL
                SELECT
                    {next_node},
                    w.depth + 1,
                    w.path || ({next_node}) || char(31),
                    e.id
                FROM walk w
                CROSS JOIN edges e
                  ON e.user_id = ?
                 AND {dir_cond}
                WHERE w.depth < ?
                  {extra_sql}
                  AND instr(w.path, char(31) || ({next_node}) || char(31)) = 0
            ),
            dedup AS (
                SELECT edge_id, MIN(depth) AS min_depth
                FROM walk
                WHERE edge_id IS NOT NULL
                GROUP BY edge_id
            )
            SELECT d.min_depth AS _hop_depth, e.*
            FROM dedup d
            JOIN edges e ON e.user_id = ? AND e.id = d.edge_id
            ORDER BY d.min_depth ASC, e.t_valid DESC, e.id ASC
            LIMIT ?
        """
        params: list[Any] = [
            entity_id,
            entity_id,
            user_id,
            depth,
            *extra_params,
            user_id,
            limit,
        ]
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql, params).fetchall()
            cols = [d[0] for d in cur.description]
            out: list[tuple[int, Edge]] = []
            for r in rows:
                row_dict = dict(zip(cols, r, strict=True))
                hop = int(row_dict.pop("_hop_depth"))
                out.append((hop, self._row_to_edge(row_dict)))
            return out

    def add_mentions(self, mentions: Sequence[Mention]) -> int:
        if not mentions:
            return 0
        validated: list[tuple[str, str, str, str]] = []
        for m in mentions:
            _require_non_empty(m.memory_id, "mention.memory_id")
            _require_non_empty(m.entity_id, "mention.entity_id")
            _require_non_empty(m.user_id, "mention.user_id")
            if m.method not in _VALID_MENTION_METHODS:
                raise ValueError(
                    f"invalid mention method {m.method!r}; expected one of {sorted(_VALID_MENTION_METHODS)}"
                )
            validated.append((m.memory_id, m.entity_id, m.user_id, m.method))

        inserted = 0
        with self._lock:
            cur = self._conn.cursor()
            for item in validated:
                cur.execute(
                    "INSERT OR IGNORE INTO mentions "
                    "(memory_id, entity_id, user_id, method) VALUES (?, ?, ?, ?)",
                    item,
                )
                inserted += cur.rowcount
            self._conn.commit()
        return inserted

    def mentions_for_entity(
        self, entity_id: str, *, user_id: str, live_only: bool = True
    ) -> list[str]:
        with self._lock:
            if live_only:
                rows = self._conn.execute(
                    "SELECT mn.memory_id "
                    "FROM mentions mn "
                    "JOIN memories m ON m.id = mn.memory_id "
                    "AND m.user_id = mn.user_id "
                    "AND m.health_state != 'tombstoned' "
                    "WHERE mn.user_id = ? AND mn.entity_id = ? "
                    "ORDER BY m.t_valid ASC, mn.memory_id ASC",
                    (user_id, entity_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT memory_id FROM mentions "
                    "WHERE user_id = ? AND entity_id = ? "
                    "ORDER BY memory_id ASC",
                    (user_id, entity_id),
                ).fetchall()
        return [r[0] for r in rows]

    def mentions_for_memory(
        self, memory_id: str, *, user_id: str
    ) -> list[Mention]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT memory_id, entity_id, user_id, method "
                "FROM mentions WHERE memory_id = ? AND user_id = ? "
                "ORDER BY entity_id ASC",
                (memory_id, user_id),
            ).fetchall()
        return [
            Mention(memory_id=r[0], entity_id=r[1], user_id=r[2], method=r[3])
            for r in rows
        ]

    def memories_without_mentions(self, *, user_id: str) -> list[Memory]:
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT * FROM memories m "
                "WHERE m.user_id = ? AND m.health_state != 'tombstoned' "
                "AND NOT EXISTS ("
                "    SELECT 1 FROM mentions mn "
                "    WHERE mn.memory_id = m.id AND mn.user_id = m.user_id"
                ") "
                "ORDER BY m.t_valid ASC, m.id ASC",
                (user_id,),
            ).fetchall()
            cols = [d[0] for d in cur.description]
            return self._rows_to_memories(
                [dict(zip(cols, r, strict=True)) for r in rows]
            )

    def get_graph_meta(self, user_id: str, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM graph_meta WHERE user_id = ? AND key = ?",
                (user_id, key),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def set_graph_meta(self, user_id: str, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO graph_meta (user_id, key, value) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value",
                (user_id, key, value),
            )
            self._conn.commit()

    def memories_for_mention_scan(
        self,
        user_id: str,
        *,
        after_rowid: int | None = None,
        since: datetime | None = None,
    ) -> list[tuple[int, Memory]]:
        """Return ``(rowid, Memory)`` pairs for live memories eligible for mention linking."""
        sql = (
            "SELECT m.rowid AS _scan_rowid, m.* FROM memories m "
            "WHERE m.user_id = ? AND m.health_state != 'tombstoned'"
        )
        params: list[Any] = [user_id]
        if after_rowid is not None:
            sql += " AND m.rowid > ?"
            params.append(int(after_rowid))
        if since is not None:
            since_iso = _require_datetime(since, "since").isoformat()
            sql += " AND m.t_valid >= ?"
            params.append(since_iso)
        sql += " ORDER BY m.rowid ASC"
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql, params).fetchall()
            cols = [d[0] for d in cur.description]
            row_dicts = [dict(zip(cols, r, strict=True)) for r in rows]
            rowids = [int(d.pop("_scan_rowid")) for d in row_dicts]
            memories = self._rows_to_memories(row_dicts)
        return list(zip(rowids, memories, strict=True))

    def add_flag(
        self,
        *,
        user_id: str,
        target_kind: str,
        note: str,
        target_id: str | None = None,
        source: str | None = None,
        created_at: datetime | None = None,
    ) -> Flag:
        _require_non_empty(user_id, "user_id")
        if target_kind not in _VALID_FLAG_KINDS:
            raise ValueError(
                f"invalid target_kind {target_kind!r}; expected one of {sorted(_VALID_FLAG_KINDS)}"
            )
        ts = _normalize_utc(created_at) if created_at is not None else datetime.now(UTC)
        assert ts is not None

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO flags "
                "(user_id, target_kind, target_id, note, source, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, target_kind, target_id, note, source, ts.isoformat()),
            )
            flag_id = int(cur.lastrowid)
            self._conn.commit()
        return Flag(
            id=flag_id,
            user_id=user_id,
            target_kind=target_kind,
            note=note,
            created_at=ts,
            target_id=target_id,
            source=source,
            resolved_at=None,
            resolution=None,
        )

    def list_flags(
        self, *, user_id: str, include_resolved: bool = False
    ) -> list[Flag]:
        sql = "SELECT * FROM flags WHERE user_id = ?"
        if not include_resolved:
            sql += " AND resolved_at IS NULL"
        sql += " ORDER BY created_at ASC, id ASC"
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(sql, (user_id,)).fetchall()
            cols = [d[0] for d in cur.description]
            return [
                self._row_to_flag(dict(zip(cols, r, strict=True)))
                for r in rows
            ]

    def resolve_flag(
        self,
        flag_id: int,
        *,
        user_id: str,
        resolution: str,
        resolved_at: datetime | None = None,
    ) -> bool:
        ts = _normalize_utc(resolved_at) if resolved_at is not None else datetime.now(UTC)
        assert ts is not None
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE flags SET resolved_at = ?, resolution = ? "
                "WHERE id = ? AND user_id = ? AND resolved_at IS NULL",
                (ts.isoformat(), resolution, flag_id, user_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def graph_stats(self, *, user_id: str) -> GraphStats:
        with self._lock:
            cur = self._conn.cursor()
            entities = cur.execute(
                "SELECT COUNT(*) FROM entities WHERE user_id = ? AND t_invalid IS NULL",
                (user_id,),
            ).fetchone()[0]
            edges = cur.execute(
                "SELECT COUNT(*) FROM edges WHERE user_id = ? AND t_invalid IS NULL",
                (user_id,),
            ).fetchone()[0]
            mentions = cur.execute(
                "SELECT COUNT(*) FROM mentions mn "
                "JOIN memories m ON m.id = mn.memory_id AND m.user_id = mn.user_id "
                "WHERE mn.user_id = ? AND m.health_state != 'tombstoned'",
                (user_id,),
            ).fetchone()[0]
            open_flags = cur.execute(
                "SELECT COUNT(*) FROM flags WHERE user_id = ? AND resolved_at IS NULL",
                (user_id,),
            ).fetchone()[0]
        return GraphStats(
            entities=int(entities),
            edges=int(edges),
            mentions=int(mentions),
            open_flags=int(open_flags),
        )

    # ---- graph row hydrators -------------------------------------

    def _load_aliases_by_entity(
        self, cur: sqlite3.Cursor, user_id: str, entity_ids: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        ids = list(dict.fromkeys(entity_ids))
        grouped: dict[str, list[str]] = defaultdict(list)
        for chunk in _chunks(ids):
            rows = cur.execute(
                "SELECT entity_id, alias_norm FROM entity_aliases "
                f"WHERE user_id = ? AND entity_id IN ({_placeholders(len(chunk))}) "
                "ORDER BY alias_norm ASC",
                [user_id, *chunk],
            ).fetchall()
            for eid, alias_norm in rows:
                grouped[eid].append(alias_norm)
        return {eid: tuple(sorted(aliases)) for eid, aliases in grouped.items()}

    def _rows_to_entities(
        self, cur: sqlite3.Cursor, user_id: str, rows: list[dict[str, Any]]
    ) -> list[Entity]:
        if not rows:
            return []
        aliases_map = self._load_aliases_by_entity(
            cur, user_id, [r["id"] for r in rows]
        )
        return [
            Entity(
                id=r["id"],
                user_id=r["user_id"],
                type=r["type"],
                name=r["name"],
                t_valid=_iso_to_dt(r["t_valid"]),  # type: ignore[arg-type]
                summary=r.get("summary") or "",
                page_path=r.get("page_path") or "",
                page_commit=r.get("page_commit"),
                attrs=json.loads(r.get("attrs_json") or "{}"),
                aliases=aliases_map.get(r["id"], ()),
                t_invalid=_iso_to_dt(r.get("t_invalid")),
            )
            for r in rows
        ]

    def _row_to_edge(self, row: dict[str, Any]) -> Edge:
        return Edge(
            id=row["id"],
            user_id=row["user_id"],
            src_id=row["src_id"],
            predicate=row["predicate"],
            dst_id=row["dst_id"],
            origin=row["origin"],
            t_valid=_iso_to_dt(row["t_valid"]),  # type: ignore[arg-type]
            recorded_at=_iso_to_dt(row["recorded_at"]),  # type: ignore[arg-type]
            attrs=json.loads(row.get("attrs_json") or "{}"),
            confidence=float(row.get("confidence", 0.5)),
            event_id=row.get("event_id"),
            page_commit=row.get("page_commit"),
            t_invalid=_iso_to_dt(row.get("t_invalid")),
        )

    def _row_to_flag(self, row: dict[str, Any]) -> Flag:
        return Flag(
            id=int(row["id"]),
            user_id=row["user_id"],
            target_kind=row["target_kind"],
            note=row["note"],
            created_at=_iso_to_dt(row["created_at"]),  # type: ignore[arg-type]
            target_id=row.get("target_id"),
            source=row.get("source"),
            resolved_at=_iso_to_dt(row.get("resolved_at")),
            resolution=row.get("resolution"),
        )
