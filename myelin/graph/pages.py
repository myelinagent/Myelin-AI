"""OKF Markdown front-matter parser and canonical timestamp helpers."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from myelin.graph.ontology import _safe_load_yaml

_BARE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_SUMMARY_HEADING_RE = re.compile(r"^#{2,6}\s+summary\s*$", re.IGNORECASE)
_ANY_HEADING_RE = re.compile(r"^#{1,6}\s+")

_STANDARD_PAGE_KEYS = frozenset(
    {"type", "title", "x-id", "x-aliases", "x-links"}
)
_STANDARD_LINK_KEYS = frozenset(
    {"rel", "to", "since", "until", "origin", "source", "confidence", "attrs"}
)


def parse_utc_timestamp(
    value: Any,
    *,
    end_of_day: bool = False,
) -> datetime:
    """Normalize a date, datetime, or ISO-8601 string to canonical UTC.

    Bare dates (``date`` instances or ``YYYY-MM-DD`` strings) normalize to:
    - ``00:00:00+00:00`` when ``end_of_day=False`` (``since`` / ``until``)
    - ``23:59:59+00:00`` when ``end_of_day=True`` (``as_of``)
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    if isinstance(value, date):
        if end_of_day:
            return datetime(value.year, value.month, value.day, 23, 59, 59, tzinfo=UTC)
        return datetime(value.year, value.month, value.day, 0, 0, 0, tzinfo=UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timestamp string is empty")
        if _BARE_DATE_RE.fullmatch(text):
            d = date.fromisoformat(text)
            if end_of_day:
                return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=UTC)
            return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=UTC)
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    raise ValueError(f"unsupported timestamp value {value!r} ({type(value).__name__})")


def deterministic_edge_id(
    src_id: str,
    predicate: str,
    dst_id: str,
    t_valid: datetime,
) -> str:
    """Return a stable, deterministic edge ID for ``(src_id, predicate, dst_id, t_valid)``."""
    t_utc = parse_utc_timestamp(t_valid)
    payload = f"{src_id}\x1f{predicate}\x1f{dst_id}\x1f{t_utc.isoformat()}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"edge_{digest}"


def _json_safe(value: Any) -> Any:
    """Recursively convert YAML-native values (such as date/datetime) to JSON-safe types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, datetime):
        return parse_utc_timestamp(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def split_front_matter(text: str) -> tuple[str | None, str]:
    """Split YAML front matter delimited by ``---`` from the Markdown body.

    Returns ``(front_matter_text, body)`` or ``(None, text)`` if the file does
    not start with a YAML front-matter block.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            fm = "\n".join(lines[1:idx])
            body = "\n".join(lines[idx + 1 :])
            return fm, body
    return None, text


def extract_summary(body: str) -> str:
    """Extract a short summary from a page's Markdown body.

    Prefers the first paragraph under a ``## Summary`` heading; falls back to
    the first non-heading paragraph in the body.
    """
    lines = body.splitlines()

    def _first_paragraph(start: int, *, stop_at_heading: bool) -> str:
        buf: list[str] = []
        for raw in lines[start:]:
            stripped = raw.strip()
            if not stripped:
                if buf:
                    break
                continue
            if _ANY_HEADING_RE.match(stripped):
                if buf or stop_at_heading:
                    break
                continue
            buf.append(stripped)
        return " ".join(buf)

    for idx, raw in enumerate(lines):
        if _SUMMARY_HEADING_RE.match(raw.strip()):
            return _first_paragraph(idx + 1, stop_at_heading=True)
    return _first_paragraph(0, stop_at_heading=False)


def _extract_h1(body: str) -> str | None:
    for raw in body.splitlines():
        m = _H1_RE.match(raw.strip())
        if m:
            return m.group(1).strip()
    return None


@dataclass(frozen=True)
class ParsedLink:
    """One ``x-links`` entry parsed from an OKF Markdown page."""

    rel: str
    to: str
    since_raw: Any = None
    until_raw: Any = None
    origin: str = "stated"
    source: str | None = None
    confidence: float = 0.5
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedPage:
    """Parsed OKF Markdown entity page ready for graph sync."""

    entity_id: str
    entity_type: str
    title: str
    rel_path: str
    summary: str = ""
    aliases: tuple[str, ...] = ()
    status: str = "active"
    t_valid_raw: Any = None
    generated_raw: Any = None
    until_raw: Any = None
    attrs: dict[str, Any] = field(default_factory=dict)
    links: tuple[ParsedLink, ...] = ()


def parse_page(path: Path, *, root: Path) -> ParsedPage | None:
    """Parse one OKF Markdown page under ``root``.

    Returns ``None`` if the file has no YAML front-matter block.
    Raises ``ValueError`` if front matter is present but malformed or missing
    required OKF identity fields (``type``, ``x-id``).
    """
    text = path.read_text(encoding="utf-8")
    fm_text, body = split_front_matter(text)
    if fm_text is None:
        return None

    try:
        data = _safe_load_yaml(fm_text)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid YAML front matter: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("YAML front matter must be a mapping")

    entity_type = str(data.get("type") or "").strip()
    entity_id = str(data.get("x-id") or "").strip()
    if not entity_type:
        raise ValueError("front matter is missing required 'type'")
    if not entity_id:
        raise ValueError("front matter is missing required 'x-id'")

    title = str(data.get("title") or "").strip() or (_extract_h1(body) or entity_id)

    raw_aliases = data.get("x-aliases") or []
    if isinstance(raw_aliases, str):
        aliases = (raw_aliases.strip(),) if raw_aliases.strip() else ()
    elif isinstance(raw_aliases, list):
        aliases = tuple(
            str(a).strip() for a in raw_aliases if a is not None and str(a).strip()
        )
    else:
        raise ValueError("'x-aliases' must be a list of strings")

    status = str(data.get("x-status") or "active").strip().lower() or "active"

    t_valid_raw = None
    for key in ("t_valid", "since", "x-since", "x-decided-at", "x-start"):
        if data.get(key) is not None:
            t_valid_raw = data[key]
            break
    generated_raw = data.get("generated")

    until_raw = None
    until_keys = (
        ("until", "x-until", "t_invalid", "x-retired-at", "x-end")
        if status == "retired"
        else ("until", "x-until", "t_invalid", "x-retired-at")
    )
    for key in until_keys:
        if data.get(key) is not None:
            until_raw = data[key]
            break

    raw_links = data.get("x-links") or []
    if not isinstance(raw_links, list):
        raise ValueError("'x-links' must be a list")

    parsed_links: list[ParsedLink] = []
    for idx, entry in enumerate(raw_links):
        if not isinstance(entry, dict):
            raise ValueError(f"x-links[{idx}] must be a mapping")
        rel = str(entry.get("rel") or "").strip()
        to = str(entry.get("to") or "").strip()
        if not rel or not to:
            raise ValueError(f"x-links[{idx}] must have non-empty 'rel' and 'to'")
        origin = str(entry.get("origin") or "stated").strip() or "stated"
        raw_source = entry.get("source")
        source = str(raw_source).strip() if raw_source is not None and str(raw_source).strip() else None
        raw_conf = entry.get("confidence")
        if raw_conf is None:
            confidence = 0.5
        else:
            try:
                confidence = float(raw_conf)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"x-links[{idx}].confidence must be a number") from exc

        extra_attrs: dict[str, Any] = {}
        raw_attrs = entry.get("attrs")
        if raw_attrs is not None:
            if not isinstance(raw_attrs, dict):
                raise ValueError(f"x-links[{idx}].attrs must be a mapping")
            extra_attrs.update(_json_safe(raw_attrs))
        for k, v in entry.items():
            if k not in _STANDARD_LINK_KEYS and v is not None:
                extra_attrs[str(k)] = _json_safe(v)

        parsed_links.append(
            ParsedLink(
                rel=rel,
                to=to,
                since_raw=entry.get("since"),
                until_raw=entry.get("until"),
                origin=origin,
                source=source,
                confidence=confidence,
                attrs=extra_attrs,
            )
        )

    attrs = {
        str(k): _json_safe(v)
        for k, v in data.items()
        if k not in _STANDARD_PAGE_KEYS and v is not None
    }

    rel_path = path.relative_to(root).as_posix()
    return ParsedPage(
        entity_id=entity_id,
        entity_type=entity_type,
        title=title,
        rel_path=rel_path,
        summary=extract_summary(body),
        aliases=aliases,
        status=status,
        t_valid_raw=t_valid_raw,
        generated_raw=generated_raw,
        until_raw=until_raw,
        attrs=attrs,
        links=tuple(parsed_links),
    )
