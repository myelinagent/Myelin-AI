"""Deterministic OKF page sync into the Myelin-AI knowledge-graph tables."""
from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from myelin.backend import GraphBackend
from myelin.graph.ontology import Ontology, _import_yaml, load_ontology
from myelin.graph.pages import (
    ParsedLink,
    ParsedPage,
    deterministic_edge_id,
    parse_page,
    parse_utc_timestamp,
)
from myelin.types import Edge, Entity, Event, SyncReport, SyncWarning

_SKIP_FILENAMES = frozenset({"readme.md", "changelog.md", "license.md", "lessons.md"})
_VALID_ORIGINS = frozenset({"stated", "observed", "inferred"})


class SyncError(ValueError):
    """Raised when ``sync_pages`` encounters a fatal error or strict-mode violation."""


@dataclass
class _ResolvedLink:
    link: ParsedLink
    t_valid: datetime
    t_invalid: datetime | None
    event_id: str | None
    recorded_at: datetime


def _strip_episode_prefix(ref: str) -> str:
    if ref.startswith("episode/"):
        return ref[len("episode/") :]
    return ref


def _run_git(repo_path: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_repo_root(repo_path: Path) -> Path | None:
    """Return the Git toplevel if ``repo_path`` is itself a Git repository root."""
    out = _run_git(repo_path, ["rev-parse", "--show-toplevel"])
    if not out:
        return None
    toplevel = Path(out.strip()).resolve()
    if toplevel != repo_path.resolve():
        return None
    return toplevel


def _git_head_info(repo_path: Path) -> tuple[str | None, datetime | None]:
    if _git_repo_root(repo_path) is None:
        return None, None
    out = _run_git(repo_path, ["log", "-1", "--format=%H%n%cI"])
    if not out:
        return None, None
    parts = out.strip().splitlines()
    if len(parts) < 2:
        return None, None
    commit = parts[0].strip() or None
    try:
        ts = parse_utc_timestamp(parts[1].strip())
    except ValueError:
        ts = None
    return commit, ts


def _git_file_commit_timestamps(repo_path: Path) -> dict[str, datetime]:
    """Return earliest Git commit timestamp (UTC) per repo-relative POSIX path.

    Using the introducing commit timestamp ensures incremental sync across
    multiple commits and drop-and-rebuild at ``HEAD`` produce identical
    ``recorded_at`` values.
    """
    out = _run_git(
        repo_path,
        [
            "-c",
            "core.quotepath=false",
            "log",
            "--format=__COMMIT__%cI",
            "--name-only",
            "--diff-filter=AMCR",
        ],
    )
    if not out:
        return {}
    timestamps: dict[str, datetime] = {}
    current_ts: datetime | None = None
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("__COMMIT__"):
            ts_str = line[len("__COMMIT__") :].strip()
            try:
                current_ts = parse_utc_timestamp(ts_str)
            except ValueError:
                current_ts = None
        elif current_ts is not None:
            timestamps[line] = current_ts
    return timestamps


def _iter_markdown_files(repo_path: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo_path.rglob("*.md")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_path).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.name.lower() in _SKIP_FILENAMES:
            continue
        files.append(path)
    return files


def _load_events_map(backend: Any, event_ids: set[str]) -> dict[str, Event]:
    if not event_ids:
        return {}
    getter = getattr(backend, "get_events", None)
    if callable(getter):
        return dict(getter(sorted(event_ids)))
    loader = getattr(backend, "_load_events", None)
    if callable(loader):
        return dict(loader(sorted(event_ids)))
    return {}


def sync_pages(
    backend: GraphBackend,
    repo_path: str | Path,
    *,
    user_id: str,
    ontology_path: str | Path | None = None,
    strict: bool = False,
    now: datetime | None = None,
) -> SyncReport:
    """Sync OKF Markdown entity pages in ``repo_path`` into ``backend``.

    Semantics:
    - Deterministic edge IDs derived from ``(src_id, predicate, dst_id, t_valid)``.
    - Canonical UTC ISO-8601 timestamps for all date/datetime values.
    - ``since`` fallback chain: ``link.since`` -> ``events.anchor_datetime`` ->
      page ``t_valid``/``since`` -> Git commit timestamp -> sync time (warning).
    - ``recorded_at`` anchored to the page's Git commit timestamp and preserved
      across idempotent re-syncs.
    - Chronological ``one``-predicate supersession without overwriting an
      earlier explicit ``until``.
    - Retired pages (``x-status: retired``) close the entity and any open links.
    - Unexpected missing pages emit a warning (or error in ``strict=True``)
      rather than silently deleting or closing history.
    """
    _import_yaml()
    root = Path(repo_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"pages repository directory not found: {root}")

    sync_now = parse_utc_timestamp(now) if now is not None else datetime.now(UTC)
    report = SyncReport()

    def _warn(
        code: str,
        message: str,
        *,
        path: str | None = None,
        entity_id: str | None = None,
    ) -> None:
        report.warnings.append(
            SyncWarning(code=code, message=message, path=path, entity_id=entity_id)
        )

    # 1. Load ontology.yaml
    ontology: Ontology | None = None
    if ontology_path is not None:
        ontology = load_ontology(ontology_path)
    else:
        default_ont = root / "ontology.yaml"
        if default_ont.is_file():
            ontology = load_ontology(default_ont)
        else:
            _warn(
                "missing_ontology",
                f"No ontology.yaml found at {default_ont}; syncing without ontology validation.",
            )

    # 2. Gather Git metadata (commit SHA + per-file commit timestamps)
    head_commit, head_ts = _git_head_info(root)
    report.commit = head_commit
    file_commit_ts = _git_file_commit_timestamps(root) if head_commit else {}

    # 3. Parse all OKF Markdown pages and enforce unique x-id
    pages: list[ParsedPage] = []
    seen_ids: dict[str, str] = {}

    for md_path in _iter_markdown_files(root):
        rel = md_path.relative_to(root).as_posix()
        report.pages_scanned += 1
        try:
            page = parse_page(md_path, root=root)
        except ValueError as exc:
            if strict:
                raise SyncError(f"{rel}: {exc}") from exc
            _warn("invalid_page", f"{rel}: {exc}", path=rel)
            continue
        if page is None:
            continue
        if page.entity_id in seen_ids:
            raise SyncError(
                f"duplicate x-id {page.entity_id!r} in {rel} (already defined in {seen_ids[page.entity_id]})"
            )
        seen_ids[page.entity_id] = rel
        pages.append(page)

    # 4. Detect unexpected missing pages (previously synced entities no longer in repo)
    existing_entities = backend.list_entities(user_id=user_id, include_closed=True)
    for existing in existing_entities:
        if existing.page_path and existing.id not in seen_ids:
            _warn(
                "missing_page",
                f"Previously synced entity {existing.id!r} ({existing.page_path}) is missing from {root}; "
                "retire pages via 'x-status: retired' and 'until' instead of deleting files.",
                path=existing.page_path,
                entity_id=existing.id,
            )

    # 5. Preload all referenced events (link.source and episode targets)
    candidate_event_ids: set[str] = set()
    for page in pages:
        for link in page.links:
            if link.source:
                candidate_event_ids.add(link.source)
                candidate_event_ids.add(_strip_episode_prefix(link.source))
            candidate_event_ids.add(link.to)
            candidate_event_ids.add(_strip_episode_prefix(link.to))
    events_map = _load_events_map(backend, candidate_event_ids)

    # Known entity type map for ontology validation (parsed pages + existing DB)
    known_entity_types: dict[str, str] = {e.id: e.type for e in existing_entities}
    for page in pages:
        known_entity_types[page.entity_id] = page.entity_type

    # 6. Build and validate entities + edges per page
    def _parse_page_ts(raw_val: Any, *, label: str, page_obj: ParsedPage) -> datetime | None:
        if raw_val is None:
            return None
        try:
            return parse_utc_timestamp(raw_val, end_of_day=False)
        except ValueError as exc:
            _warn(
                "invalid_timestamp",
                f"{page_obj.rel_path}: invalid {label} {raw_val!r}: {exc}",
                path=page_obj.rel_path,
                entity_id=page_obj.entity_id,
            )
            return None

    pending_records: list[
        tuple[ParsedPage, datetime | None, datetime | None, datetime | None, datetime | None]
    ] = []
    pending_edges_by_src: dict[str, list[Edge]] = {}

    for page in pages:
        if ontology is not None and ontology.entity_types:
            if page.entity_type not in ontology.entity_types:
                _warn(
                    "unknown_entity_type",
                    f"{page.rel_path}: unknown entity type {page.entity_type!r}",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )

        page_git_ts = file_commit_ts.get(page.rel_path) or head_ts
        page_recorded_at = page_git_ts or sync_now

        page_explicit_t_valid = _parse_page_ts(
            page.t_valid_raw, label="page timestamp", page_obj=page
        )
        page_generated_ts = _parse_page_ts(
            page.generated_raw, label="page generated timestamp", page_obj=page
        )
        page_explicit_until = _parse_page_ts(
            page.until_raw, label="page until timestamp", page_obj=page
        )

        is_retired = page.status == "retired"
        entity_t_invalid: datetime | None = None
        if is_retired:
            entity_t_invalid = page_explicit_until or page_git_ts or sync_now
            if page_explicit_until is None and page_git_ts is None:
                _warn(
                    "missing_until_fallback",
                    f"{page.rel_path}: retired entity {page.entity_id!r} has no 'until' or Git timestamp; using sync time.",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )
        elif page_explicit_until is not None:
            entity_t_invalid = page_explicit_until

        # Resolve links and validate against ontology / targets
        resolved_links: list[_ResolvedLink] = []
        for link in page.links:
            pred_spec = ontology.predicates.get(link.rel) if ontology is not None else None
            if ontology is not None and ontology.predicates and pred_spec is None:
                _warn(
                    "unknown_predicate",
                    f"{page.rel_path}: unknown predicate {link.rel!r} on {page.entity_id!r}",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )

            origin = link.origin
            allowed_origins = ontology.origins if ontology is not None else _VALID_ORIGINS
            if origin not in allowed_origins or origin not in _VALID_ORIGINS:
                _warn(
                    "unknown_origin",
                    f"{page.rel_path}: invalid origin {origin!r} on link {link.rel!r} -> {link.to!r}",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )
                origin = "stated"

            # Check event reference for link.source
            ev_obj: Event | None = None
            resolved_event_id: str | None = link.source
            if link.source:
                stripped = _strip_episode_prefix(link.source)
                ev_obj = events_map.get(link.source) or events_map.get(stripped)
                if ev_obj is not None:
                    resolved_event_id = ev_obj.event_id

            # Validate link.to target (entity page or events.event_id)
            target_entity_type = known_entity_types.get(link.to)
            target_is_event = False
            if target_entity_type is None:
                to_stripped = _strip_episode_prefix(link.to)
                target_ev = events_map.get(link.to) or events_map.get(to_stripped)
                allows_episode = (
                    ontology.allows_episode_target(link.rel)
                    if ontology is not None
                    else link.rel in {"decided_in", "evidenced_by"}
                )
                if target_ev is not None and allows_episode:
                    target_is_event = True
                    target_entity_type = "episode"
                    if resolved_event_id is None:
                        resolved_event_id = target_ev.event_id
                else:
                    _warn(
                        "dangling_target",
                        f"{page.rel_path}: link {link.rel!r} from {page.entity_id!r} points to unknown target {link.to!r}",
                        path=page.rel_path,
                        entity_id=page.entity_id,
                    )

            if pred_spec is not None:
                if pred_spec.from_types and page.entity_type not in pred_spec.from_types:
                    _warn(
                        "ontology_type_mismatch",
                        f"{page.rel_path}: predicate {link.rel!r} does not allow source type {page.entity_type!r}",
                        path=page.rel_path,
                        entity_id=page.entity_id,
                    )
                if (
                    pred_spec.to_types
                    and target_entity_type is not None
                    and target_entity_type not in pred_spec.to_types
                ):
                    _warn(
                        "ontology_type_mismatch",
                        f"{page.rel_path}: predicate {link.rel!r} does not allow target type {target_entity_type!r} ({link.to!r})",
                        path=page.rel_path,
                        entity_id=page.entity_id,
                    )

            # since fallback chain:
            # 1. link.since
            # 2. events.anchor_datetime (for link.source or target episode event)
            # 3. page front-matter t_valid / since / x-decided-at / generated
            # 4. Git commit timestamp of the page
            # 5. sync_now (with warning)
            link_t_valid: datetime | None = None
            if link.since_raw is not None:
                try:
                    link_t_valid = parse_utc_timestamp(link.since_raw, end_of_day=False)
                except ValueError as exc:
                    _warn(
                        "invalid_timestamp",
                        f"{page.rel_path}: invalid since {link.since_raw!r} on {link.rel!r} -> {link.to!r}: {exc}",
                        path=page.rel_path,
                        entity_id=page.entity_id,
                    )
            if link_t_valid is None and ev_obj is not None and ev_obj.anchor_datetime is not None:
                link_t_valid = parse_utc_timestamp(ev_obj.anchor_datetime)
            if link_t_valid is None and target_is_event:
                to_ev = events_map.get(link.to) or events_map.get(_strip_episode_prefix(link.to))
                if to_ev is not None and to_ev.anchor_datetime is not None:
                    link_t_valid = parse_utc_timestamp(to_ev.anchor_datetime)
            if link_t_valid is None and page_explicit_t_valid is not None:
                link_t_valid = page_explicit_t_valid
            if link_t_valid is None and page_generated_ts is not None:
                link_t_valid = page_generated_ts
            if link_t_valid is None and page_git_ts is not None:
                link_t_valid = page_git_ts
            if link_t_valid is None:
                link_t_valid = sync_now
                _warn(
                    "missing_since_fallback",
                    f"{page.rel_path}: link {link.rel!r} -> {link.to!r} has no since, event anchor, page date, or Git timestamp; using sync time.",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )

            link_t_invalid: datetime | None = None
            if link.until_raw is not None:
                try:
                    link_t_invalid = parse_utc_timestamp(link.until_raw, end_of_day=False)
                except ValueError as exc:
                    _warn(
                        "invalid_timestamp",
                        f"{page.rel_path}: invalid until {link.until_raw!r} on {link.rel!r} -> {link.to!r}: {exc}",
                        path=page.rel_path,
                        entity_id=page.entity_id,
                    )
            if link_t_invalid is not None and link_t_invalid < link_t_valid:
                _warn(
                    "invalid_time_range",
                    f"{page.rel_path}: link {link.rel!r} -> {link.to!r} has until "
                    f"({link_t_invalid.isoformat()}) earlier than since ({link_t_valid.isoformat()}).",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )

            resolved_links.append(
                _ResolvedLink(
                    link=ParsedLink(
                        rel=link.rel,
                        to=link.to,
                        since_raw=link.since_raw,
                        until_raw=link.until_raw,
                        origin=origin,
                        source=link.source,
                        confidence=link.confidence,
                        attrs=link.attrs,
                    ),
                    t_valid=link_t_valid,
                    t_invalid=link_t_invalid,
                    event_id=resolved_event_id,
                    recorded_at=page_recorded_at,
                )
            )

        # Chronological one-predicate supersession per (src_id, predicate)
        by_pred: dict[str, list[_ResolvedLink]] = defaultdict(list)
        for rl in resolved_links:
            by_pred[rl.link.rel].append(rl)

        final_edges_by_id: dict[str, Edge] = {}
        for pred, group in by_pred.items():
            is_one = ontology.is_one_cardinality(pred) if ontology is not None else False
            if is_one and len(group) > 1:
                group.sort(key=lambda item: (item.t_valid, item.link.to))
                for idx in range(len(group) - 1):
                    prev_rl = group[idx]
                    next_rl = group[idx + 1]
                    if prev_rl.t_valid == next_rl.t_valid:
                        _warn(
                            "duplicate_one_predicate_t_valid",
                            f"{page.rel_path}: cardinality-one predicate {pred!r} on {page.entity_id!r} "
                            f"has multiple links starting at {prev_rl.t_valid.isoformat()}",
                            path=page.rel_path,
                            entity_id=page.entity_id,
                        )
                    if prev_rl.t_invalid is None:
                        prev_rl.t_invalid = next_rl.t_valid
                        report.edges_closed += 1
                    elif prev_rl.t_invalid > next_rl.t_valid:
                        _warn(
                            "overlapping_one_predicate",
                            f"{page.rel_path}: cardinality-one predicate {pred!r} on {page.entity_id!r} "
                            f"has explicit until {prev_rl.t_invalid.isoformat()} after next link since "
                            f"{next_rl.t_valid.isoformat()}; clamping to next link since.",
                            path=page.rel_path,
                            entity_id=page.entity_id,
                        )
                        prev_rl.t_invalid = next_rl.t_valid
                        report.edges_closed += 1
                    # If prev_rl.t_invalid <= next_rl.t_valid: preserve earlier explicit until!

            for rl in group:
                # Close any remaining open links on a retired page AFTER supersession
                # so historically superseded one-predicate links keep their supersession
                # boundary and do not emit spurious overlap warnings.
                t_invalid = rl.t_invalid
                if t_invalid is None and is_retired and entity_t_invalid is not None:
                    t_invalid = entity_t_invalid
                edge_id = deterministic_edge_id(
                    page.entity_id, rl.link.rel, rl.link.to, rl.t_valid
                )
                final_edges_by_id[edge_id] = Edge(
                    id=edge_id,
                    user_id=user_id,
                    src_id=page.entity_id,
                    predicate=rl.link.rel,
                    dst_id=rl.link.to,
                    origin=rl.link.origin,
                    t_valid=rl.t_valid,
                    recorded_at=rl.recorded_at,
                    attrs=dict(rl.link.attrs),
                    confidence=rl.link.confidence,
                    event_id=rl.event_id,
                    page_commit=head_commit,
                    t_invalid=t_invalid,
                )
        final_edges = list(final_edges_by_id.values())

        pending_records.append(
            (page, page_explicit_t_valid, page_generated_ts, page_git_ts, entity_t_invalid)
        )
        pending_edges_by_src[page.entity_id] = final_edges

    # Resolve entity t_valid across both outgoing and incoming edges so backfilled
    # pages with a later `generated` date remain queryable at historical `as_of` dates.
    earliest_incident: dict[str, datetime] = {}
    for edge_list in pending_edges_by_src.values():
        for edge in edge_list:
            for endpoint in (edge.src_id, edge.dst_id):
                prev = earliest_incident.get(endpoint)
                if prev is None or edge.t_valid < prev:
                    earliest_incident[endpoint] = edge.t_valid

    pending_entities: list[Entity] = []
    for (
        page,
        page_explicit_t_valid,
        page_generated_ts,
        page_git_ts,
        entity_t_invalid,
    ) in pending_records:
        if page_explicit_t_valid is not None:
            entity_t_valid = page_explicit_t_valid
        else:
            candidates = [
                ts
                for ts in (earliest_incident.get(page.entity_id), page_generated_ts)
                if ts is not None
            ]
            if candidates:
                entity_t_valid = min(candidates)
            elif page_git_ts is not None:
                entity_t_valid = page_git_ts
            else:
                entity_t_valid = sync_now
                _warn(
                    "missing_entity_t_valid_fallback",
                    f"{page.rel_path}: entity {page.entity_id!r} has no page date, links, or Git timestamp; using sync time.",
                    path=page.rel_path,
                    entity_id=page.entity_id,
                )

        pending_entities.append(
            Entity(
                id=page.entity_id,
                user_id=user_id,
                type=page.entity_type,
                name=page.title,
                t_valid=entity_t_valid,
                summary=page.summary,
                page_path=page.rel_path,
                page_commit=head_commit,
                attrs=dict(page.attrs),
                aliases=page.aliases,
                t_invalid=entity_t_invalid,
            )
        )

    if strict and report.warnings:
        summary_lines = "; ".join(f"[{w.code}] {w.message}" for w in report.warnings)
        raise SyncError(f"strict sync_pages failed with {len(report.warnings)} warning(s): {summary_lines}")

    # 7. Write entities and edges to backend
    batch_fn = getattr(backend, "sync_graph_batch", None)
    if callable(batch_fn):
        entities_synced, edges_synced, edges_pruned = batch_fn(
            pending_entities, pending_edges_by_src, user_id=user_id
        )
        report.entities_synced = int(entities_synced)
        report.entities_retired = sum(
            1 for entity in pending_entities if entity.t_invalid is not None
        )
        report.edges_synced = int(edges_synced)
        report.edges_pruned = int(edges_pruned)
    else:
        prune_fn = getattr(backend, "prune_entity_edges", None)
        for entity in pending_entities:
            backend.upsert_entity(entity, aliases=entity.aliases)
            report.entities_synced += 1
            if entity.t_invalid is not None:
                report.entities_retired += 1

            edges = pending_edges_by_src.get(entity.id, [])
            keep_ids: list[str] = []
            for edge in edges:
                backend.upsert_edge(edge)
                keep_ids.append(edge.id)
                report.edges_synced += 1
            if callable(prune_fn):
                report.edges_pruned += int(
                    prune_fn(entity.id, keep_ids, user_id=user_id)
                )

    return report
