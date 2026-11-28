"""Knowledge-graph page sync, ontology loading, and OKF parsing."""
from __future__ import annotations

from myelin.graph.mentions import link_mentions
from myelin.graph.ontology import EntityTypeSpec, Ontology, PredicateSpec, load_ontology
from myelin.graph.pages import (
    ParsedLink,
    ParsedPage,
    deterministic_edge_id,
    extract_summary,
    parse_page,
    parse_utc_timestamp,
)
from myelin.graph.sync import SyncError, sync_pages

__all__ = [
    "EntityTypeSpec",
    "Ontology",
    "ParsedLink",
    "ParsedPage",
    "PredicateSpec",
    "SyncError",
    "deterministic_edge_id",
    "extract_summary",
    "link_mentions",
    "load_ontology",
    "parse_page",
    "parse_utc_timestamp",
    "sync_pages",
]
