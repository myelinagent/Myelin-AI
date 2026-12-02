"""Ontology loader for knowledge-graph page sync.

PyYAML is imported lazily so core ``myelin-ai`` stays dependency-free.
Install the optional extra with ``pip install "myelin-ai[graph]"``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_VALID_CARDINALITIES = frozenset({"one", "many"})
_DEFAULT_ORIGINS = frozenset({"stated", "observed", "inferred"})


def _import_yaml() -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "Page sync requires PyYAML. Install it with: pip install 'myelin-ai[graph]'"
        ) from exc
    return yaml


def _safe_load_yaml(text: str) -> Any:
    """Parse YAML using C-accelerated ``CSafeLoader`` when available."""
    yaml = _import_yaml()
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(text, Loader=loader)


@dataclass(frozen=True)
class EntityTypeSpec:
    """Definition of one entity type in ``ontology.yaml``."""

    name: str
    storage: str = "page"
    required_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class PredicateSpec:
    """Definition of one directed predicate in ``ontology.yaml``."""

    name: str
    cardinality: str = "many"
    from_types: tuple[str, ...] = ()
    to_types: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class Ontology:
    """Parsed representation of ``ontology.yaml``."""

    version: str = "0.0.0"
    entity_types: dict[str, EntityTypeSpec] = field(default_factory=dict)
    predicates: dict[str, PredicateSpec] = field(default_factory=dict)
    origins: frozenset[str] = _DEFAULT_ORIGINS

    def is_one_cardinality(self, predicate: str) -> bool:
        spec = self.predicates.get(predicate)
        return spec is not None and spec.cardinality == "one"

    def allows_episode_target(self, predicate: str) -> bool:
        spec = self.predicates.get(predicate)
        if spec is None:
            return False
        for target_type in spec.to_types:
            et = self.entity_types.get(target_type)
            if target_type == "episode" or (et is not None and et.storage == "event"):
                return True
        return False


def _str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{field_name} must be a list of strings, got {type(raw).__name__}")
    return tuple(str(item).strip() for item in raw if item is not None and str(item).strip())


def load_ontology(path: str | Path) -> Ontology:
    """Load and validate an ``ontology.yaml`` file."""
    ont_path = Path(path)
    if not ont_path.is_file():
        raise FileNotFoundError(f"ontology file not found: {ont_path}")

    raw = _safe_load_yaml(ont_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"ontology file must contain a YAML mapping: {ont_path}")

    version = str(raw.get("version") or "0.0.0")

    entity_types: dict[str, EntityTypeSpec] = {}
    raw_types = raw.get("entity_types") or {}
    if isinstance(raw_types, list):
        for item in raw_types:
            name = str(item).strip()
            if name:
                entity_types[name] = EntityTypeSpec(name=name)
    elif isinstance(raw_types, dict):
        for name, spec in raw_types.items():
            key = str(name).strip()
            if not key:
                continue
            if spec is None:
                entity_types[key] = EntityTypeSpec(name=key)
            elif isinstance(spec, dict):
                storage = str(spec.get("storage") or "page").strip()
                req = _str_tuple(spec.get("required_fields"), f"entity_types.{key}.required_fields")
                opt = _str_tuple(spec.get("optional_fields"), f"entity_types.{key}.optional_fields")
                desc = str(spec.get("description") or "")
                entity_types[key] = EntityTypeSpec(
                    name=key,
                    storage=storage,
                    required_fields=req,
                    optional_fields=opt,
                    description=desc,
                )
            else:
                raise ValueError(
                    f"entity_types.{key} must be a mapping or null, got {type(spec).__name__}"
                )
    else:
        raise ValueError("ontology 'entity_types' must be a mapping or list")

    predicates: dict[str, PredicateSpec] = {}
    raw_preds = raw.get("predicates") or {}
    if not isinstance(raw_preds, dict):
        raise ValueError("ontology 'predicates' must be a mapping")
    for name, spec in raw_preds.items():
        key = str(name).strip()
        if not key:
            continue
        if isinstance(spec, str):
            cardinality = spec.strip()
            from_types: tuple[str, ...] = ()
            to_types: tuple[str, ...] = ()
            desc = ""
        elif isinstance(spec, dict):
            raw_card = spec.get("cardinality", "many")
            cardinality = "" if raw_card is None else str(raw_card).strip()
            from_types = _str_tuple(spec.get("from_types"), f"predicates.{key}.from_types")
            to_types = _str_tuple(spec.get("to_types"), f"predicates.{key}.to_types")
            desc = str(spec.get("description") or "")
        else:
            raise ValueError(
                f"predicates.{key} must be a mapping or cardinality string, got {type(spec).__name__}"
            )
        if cardinality not in _VALID_CARDINALITIES:
            raise ValueError(
                f"predicate {key!r} has invalid cardinality {cardinality!r}; "
                f"expected one of {sorted(_VALID_CARDINALITIES)}"
            )
        predicates[key] = PredicateSpec(
            name=key,
            cardinality=cardinality,
            from_types=from_types,
            to_types=to_types,
            description=desc,
        )

    raw_origins = raw.get("origins")
    if raw_origins is None:
        origins = _DEFAULT_ORIGINS
    elif isinstance(raw_origins, dict):
        origins = frozenset(str(k).strip() for k in raw_origins if str(k).strip())
    elif isinstance(raw_origins, list):
        origins = frozenset(str(k).strip() for k in raw_origins if str(k).strip())
    else:
        raise ValueError("ontology 'origins' must be a mapping or list")

    return Ontology(
        version=version,
        entity_types=entity_types,
        predicates=predicates,
        origins=origins or _DEFAULT_ORIGINS,
    )
