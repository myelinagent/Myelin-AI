"""Zero-LLM alias-based mention linking between memories and graph entities."""
from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from myelin.backend import GraphBackend
from myelin.types import Mention, MentionLinkReport

_MENTION_WATERMARK_KEY = "mention_scan_rowid"
_MIN_ALIAS_CHARS = 3
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Pure function/stop words that must never be linked as single-token aliases.
_ALIAS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "this", "that", "these", "those",
        "are", "was", "were", "been", "being", "have", "has", "had", "does",
        "did", "not", "but", "can", "could", "should", "would", "all", "any",
        "one", "two", "out", "now", "new", "old", "our", "your", "you", "she",
        "her", "his", "him", "its", "they", "them", "their", "who", "whom",
        "what", "when", "where", "why", "how", "use", "used", "using", "get",
        "got", "set", "run", "add", "see", "saw", "say", "said", "make", "made",
        "take", "took", "just", "only", "also", "very", "more", "most", "some",
        "such", "than", "then", "into", "onto", "over", "under", "about",
        "after", "before", "between", "through", "during", "without", "within",
    }
)

# Single-token common English words (verbs, months, nouns) that frequently
# double as person/project aliases. Require an uppercase initial in the source
# text (e.g. "Mark", "Bill", "May") so ordinary lowercase prose ("we may mark
# the bill") never produces false-positive mentions. Multi-token aliases (e.g.
# "mark smith", "bill jones") always match regardless of case.
_CASE_GUARDED_SINGLE_TOKENS = frozenset(
    {
        "mark", "bill", "may", "will", "grant", "chase", "grace", "hope",
        "april", "june", "august", "frank", "robin", "miles", "page", "lane",
        "reed", "ward", "dean", "wade", "clay", "cole", "drew", "glen", "jack",
        "ray", "rob", "pat", "bob", "art", "dot", "max", "ben", "dan", "don",
        "ken", "lee", "sam", "sue", "tim", "tom", "val", "vic", "core", "goal",
        "plan", "team", "work", "lead", "data", "code", "sync", "link", "flag",
        "note", "file", "task", "beta", "alpha", "delta", "prime", "atlas",
        "spark", "pulse", "prism", "scope", "scale", "focus", "bridge", "pivot",
        "shift", "stage", "track", "vault", "pilot", "draft", "audit", "brief",
        "check", "match", "merge", "patch", "prune", "query", "score", "serve",
        "share", "split", "stack", "store", "table", "token", "trace", "trust",
        "watch",
    }
)


def _tokenize_with_case(text: str) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Tokenize ``text`` identically to ``normalize_alias`` while preserving case flags."""
    lowers: list[str] = []
    capitals: list[bool] = []
    for match in _WORD_RE.finditer(text):
        tok = match.group(0)
        lowers.append(tok.lower())
        capitals.append(tok[0].isupper())
    return tuple(lowers), tuple(capitals)


def _eligible_unique_aliases(
    alias_map: dict[str, list[str]],
    *,
    entity_filter: set[str] | None = None,
) -> dict[tuple[str, ...], tuple[str, bool]]:
    """Return ``{alias_tokens: (entity_id, require_capitalized)}`` for unambiguous aliases.

    Applies precision guards:
    - Unique match only (``len(entity_ids) == 1``).
    - Minimum normalized length ``>= 3`` characters.
    - Rejects single-token stopwords.
    - Marks single-token common words as requiring capitalized text match.
    """
    eligible: dict[tuple[str, ...], tuple[str, bool]] = {}
    for alias_norm, entity_ids in alias_map.items():
        if len(entity_ids) != 1:
            continue
        entity_id = entity_ids[0]
        if entity_filter is not None and entity_id not in entity_filter:
            continue
        cleaned = alias_norm.strip()
        if len(cleaned) < _MIN_ALIAS_CHARS:
            continue
        tokens = tuple(cleaned.split())
        if not tokens:
            continue
        if len(tokens) == 1:
            word = tokens[0]
            if word in _ALIAS_STOPWORDS:
                continue
            require_cap = word in _CASE_GUARDED_SINGLE_TOKENS
        else:
            require_cap = False
        eligible[tokens] = (entity_id, require_cap)
    return eligible


def _find_mentioned_entities(
    text: str,
    by_length: dict[int, dict[tuple[str, ...], tuple[str, bool]]],
    lengths: tuple[int, ...],
) -> set[str]:
    """Find all uniquely matched entity IDs appearing on token boundaries in ``text``."""
    lowers, capitals = _tokenize_with_case(text)
    n = len(lowers)
    if n == 0:
        return set()

    matched: set[str] = set()
    for gram_len in lengths:
        if gram_len > n:
            continue
        table = by_length[gram_len]
        for idx in range(n - gram_len + 1):
            gram = lowers[idx : idx + gram_len]
            hit = table.get(gram)
            if hit is None:
                continue
            entity_id, require_cap = hit
            if require_cap and not capitals[idx]:
                continue
            matched.add(entity_id)
    return matched


def link_mentions(
    backend: GraphBackend,
    *,
    user_id: str,
    since: datetime | None = None,
    entity_ids: Sequence[str] | None = None,
    rescan: bool = False,
) -> MentionLinkReport:
    """Link live memories to uniquely-matched entities via ``entity_aliases``.

    Scan modes:
    - Default (``rescan=False, since=None, entity_ids=None``): incrementally
      scans live memories inserted after the persisted per-user rowid watermark
      and advances the watermark so non-mentioning memories are not re-scanned
      repeatedly.
    - ``entity_ids=[...]``: targeted rescan of all live memories against only
      the specified entities (e.g., after ``sync_pages`` introduces new pages).
    - ``since=...``: scans live memories with ``t_valid >= since``.
    - ``rescan=True``: full rescan of all live memories, updating the watermark.
    """
    alias_map = backend.alias_map(user_id=user_id)
    entity_filter = set(entity_ids) if entity_ids is not None else None
    eligible = _eligible_unique_aliases(alias_map, entity_filter=entity_filter)
    entities_considered = len({eid for eid, _ in eligible.values()})

    get_meta = getattr(backend, "get_graph_meta", None)
    set_meta = getattr(backend, "set_graph_meta", None)
    scan_fn = getattr(backend, "memories_for_mention_scan", None)

    prev_watermark: int | None = None
    if callable(get_meta):
        raw_wm = get_meta(user_id, _MENTION_WATERMARK_KEY)
        if raw_wm is not None:
            try:
                prev_watermark = int(raw_wm)
            except ValueError:
                prev_watermark = None

    targeted = entity_filter is not None or since is not None
    after_rowid = None if (rescan or targeted) else prev_watermark

    if callable(scan_fn):
        rows: list[tuple[int | None, Any]] = [
            (rowid, mem)
            for rowid, mem in scan_fn(user_id, after_rowid=after_rowid, since=since)
        ]
    else:
        # Fallback for custom GraphBackend implementations without rowid cursor.
        mems = (
            backend.list_memories(user_id=user_id)  # type: ignore[attr-defined]
            if (rescan or targeted)
            else backend.memories_without_mentions(user_id=user_id)
        )
        mems = [m for m in mems if m.health_state != "tombstoned"]
        if since is not None:
            mems = [m for m in mems if m.t_valid >= since]
        rows = [(None, mem) for mem in mems]

    if not rows:
        return MentionLinkReport(
            memories_scanned=0,
            mentions_added=0,
            entities_considered=entities_considered,
            watermark_rowid=prev_watermark,
        )

    by_length: dict[int, dict[tuple[str, ...], tuple[str, bool]]] = {}
    for tokens, target in eligible.items():
        by_length.setdefault(len(tokens), {})[tokens] = target
    lengths = tuple(sorted(by_length))

    to_insert: list[Mention] = []
    max_rowid = prev_watermark
    for rowid, mem in rows:
        if rowid is not None and (max_rowid is None or rowid > max_rowid):
            max_rowid = rowid
        if not lengths:
            continue
        matched_ids = _find_mentioned_entities(mem.content, by_length, lengths)
        if mem.index_text:
            matched_ids |= _find_mentioned_entities(mem.index_text, by_length, lengths)
        for entity_id in sorted(matched_ids):
            to_insert.append(
                Mention(
                    memory_id=mem.id,
                    entity_id=entity_id,
                    user_id=user_id,
                    method="alias",
                )
            )

    added = backend.add_mentions(to_insert) if to_insert else 0

    if not targeted and max_rowid is not None and callable(set_meta):
        set_meta(user_id, _MENTION_WATERMARK_KEY, str(max_rowid))

    return MentionLinkReport(
        memories_scanned=len(rows),
        mentions_added=added,
        entities_considered=entities_considered,
        watermark_rowid=max_rowid if not targeted else prev_watermark,
    )
