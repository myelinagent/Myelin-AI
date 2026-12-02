"""Write throughput and recall/graph latency as a store grows. No model, no data.

    python -m bench.scale --sizes 5000 50000 200000
    python -m bench.scale --sizes 5000 50000 --embedder minishlab/potion-retrieval-32M
    python -m bench.scale --graph --graph-entities 1000 --graph-memories 25000

Memories are synthetic sentences drawn from a skewed vocabulary, so a
query matches a few rare words and many common ones, as real text does.
All memories belong to one user, which is the worst case: search never
gets to skip another user's rows.
"""

from __future__ import annotations

import argparse
import os
import random
import tempfile
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from myelin import MemoryClient
from myelin.types import Edge, Entity

BATCH = 5000
_ENTITY_TYPES = ("person", "organization", "project", "tool")
_PREDICATES = ("works_with", "member_of", "owns", "uses")


def vocabulary(size: int = 20000) -> list[str]:
    rng = random.Random(7)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(rng.choice(letters) for _ in range(rng.randint(3, 9))) for _ in range(size)]


def sentence(rng: random.Random, words: list[str], length: int) -> str:
    # Rank-skewed draw: low ranks (common words) come up far more often.
    return " ".join(words[int(len(words) * rng.random() ** 3)] for _ in range(length))


def _pct_stats(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    p50 = 1000.0 * ordered[len(ordered) // 2]
    p95 = 1000.0 * ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return p50, p95


def measure(size: int, embedder: Any = None, queries: int = 50) -> dict[str, float]:
    rng = random.Random(size)
    words = vocabulary()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "scale.db")
        client = MemoryClient(db_path=path, user_id="scale", embedder=embedder)
        try:
            started = time.monotonic()
            for start in range(0, size, BATCH):
                count = min(BATCH, size - start)
                client.add_many([sentence(rng, words, rng.randint(8, 40)) for _ in range(count)])
            add_seconds = time.monotonic() - started
            latencies = []
            for _ in range(queries):
                query = sentence(rng, words, 9)
                started = time.monotonic()
                client.recall(query, token_budget=6000)
                latencies.append(time.monotonic() - started)
        finally:
            client.close()
        p50, p95 = _pct_stats(latencies)
        return {
            "memories": size,
            "adds_per_second": size / add_seconds,
            "recall_p50_ms": p50,
            "recall_p95_ms": p95,
            "db_mb": os.path.getsize(path) / 1e6,
        }


def measure_graph(
    *,
    entities: int = 1000,
    edges_per_entity: float = 2.5,
    memories: int = 25000,
    embedder: Any = None,
    queries: int = 100,
) -> dict[str, Any]:
    """Benchmark entity, 1-/2-hop neighbors, recall(about=...), and plain recall."""
    if entities < 4:
        raise ValueError("entities must be >= 4")
    rng = random.Random(entities * 31 + memories)
    words = vocabulary()
    t_base = datetime(2026, 1, 1, tzinfo=UTC)

    entity_objs: list[Entity] = []
    edges_by_src: dict[str, list[Edge]] = {}
    target_edges = max(entities, int(round(entities * edges_per_entity)))
    total_edges = 0

    for i in range(entities):
        etype = _ENTITY_TYPES[i % len(_ENTITY_TYPES)]
        eid = f"{etype}/synth-{i:05d}"
        name = f"SynthNode{i:05d}"
        alias = f"AliasNode{i:05d}"
        entity_objs.append(
            Entity(
                id=eid,
                user_id="scale",
                type=etype,
                name=name,
                t_valid=t_base,
                summary=f"Synthetic benchmark entity {name}.",
                aliases=(alias,),
            )
        )
        edges_by_src[eid] = []

    edge_idx = 0
    while total_edges < target_edges:
        src_i = edge_idx % entities
        step = (1 + (edge_idx // entities) * 6) % max(2, entities - 1)
        dst_i = (src_i + step) % entities
        if dst_i == src_i:
            dst_i = (src_i + 1) % entities
        src_id = entity_objs[src_i].id
        dst_id = entity_objs[dst_i].id
        pred = _PREDICATES[edge_idx % len(_PREDICATES)]
        t_valid = t_base + timedelta(days=edge_idx % 90)
        # Close ~10% of edges later to mirror real temporal pruning/filtering.
        t_invalid = t_valid + timedelta(days=30) if (edge_idx % 10 == 9) else None
        edges_by_src[src_id].append(
            Edge(
                id=f"edge_synth_{edge_idx:07d}",
                user_id="scale",
                src_id=src_id,
                predicate=pred,
                dst_id=dst_id,
                origin="observed",
                t_valid=t_valid,
                recorded_at=t_base,
                t_invalid=t_invalid,
            )
        )
        edge_idx += 1
        total_edges += 1

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "scale_graph.db")
        client = MemoryClient(db_path=path, user_id="scale", embedder=embedder)
        try:
            t0 = time.monotonic()
            batch_fn = getattr(client._backend, "sync_graph_batch", None)
            if callable(batch_fn):
                batch_fn(entity_objs, edges_by_src, user_id="scale")
            else:
                for ent in entity_objs:
                    client._backend.upsert_entity(ent, aliases=ent.aliases)
                    for edge in edges_by_src[ent.id]:
                        client._backend.upsert_edge(edge)
            sync_ms = (time.monotonic() - t0) * 1000.0

            for start in range(0, memories, BATCH):
                count = min(BATCH, memories - start)
                batch_items: list[str] = []
                for k in range(count):
                    idx_ent = (start + k) % entities
                    mention = entity_objs[idx_ent].name if (k % 2 == 0) else entity_objs[idx_ent].aliases[0]
                    batch_items.append(f"{mention} {sentence(rng, words, rng.randint(8, 32))}")
                client.add_many(batch_items)

            t1 = time.monotonic()
            mention_rep = client.link_mentions()
            link_mentions_ms = (time.monotonic() - t1) * 1000.0

            ent_lat: list[float] = []
            nb1_lat: list[float] = []
            nb2_lat: list[float] = []
            about_lat: list[float] = []
            plain_lat: list[float] = []

            for _ in range(queries):
                target = entity_objs[rng.randrange(entities)]
                qtext = f"{target.name} {sentence(rng, words, 8)}"

                ts = time.monotonic()
                client.entity(target.id)
                ent_lat.append(time.monotonic() - ts)

                ts = time.monotonic()
                client.neighbors(target.id, depth=1)
                nb1_lat.append(time.monotonic() - ts)

                ts = time.monotonic()
                client.neighbors(target.id, depth=2)
                nb2_lat.append(time.monotonic() - ts)

                ts = time.monotonic()
                client.recall(qtext, about=target.id, token_budget=6000)
                about_lat.append(time.monotonic() - ts)

                ts = time.monotonic()
                client.recall(qtext, token_budget=6000)
                plain_lat.append(time.monotonic() - ts)
        finally:
            client.close()

        stats = {
            "entity": _pct_stats(ent_lat),
            "neighbors_d1": _pct_stats(nb1_lat),
            "neighbors_d2": _pct_stats(nb2_lat),
            "recall_about": _pct_stats(about_lat),
            "recall_plain": _pct_stats(plain_lat),
        }
        return {
            "entities": entities,
            "edges": total_edges,
            "memories": memories,
            "mentions_linked": int(getattr(mention_rep, "mentions_added", 0)),
            "graph_sync_ms": round(sync_ms, 2),
            "link_mentions_ms": round(link_mentions_ms, 2),
            "db_mb": round(os.path.getsize(path) / 1e6, 2),
            "operations": {
                op: {"p50_ms": round(p50, 2), "p95_ms": round(p95, 2)}
                for op, (p50, p95) in stats.items()
            },
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.scale", description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[5000, 50000])
    parser.add_argument("--embedder", default="", help="static model id; omit for lexical only")
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--graph", action="store_true", help="Benchmark graph entity/neighbors/about queries")
    parser.add_argument("--graph-entities", type=int, default=1000)
    parser.add_argument("--graph-edges-per-entity", type=float, default=2.5)
    parser.add_argument("--graph-memories", type=int, default=25000)
    parser.add_argument("--graph-queries", type=int, default=100)
    args = parser.parse_args(argv)
    embedder = None
    if args.embedder:
        from myelin.embedders import StaticEmbedder

        embedder = StaticEmbedder(args.embedder)

    if args.graph:
        row = measure_graph(
            entities=args.graph_entities,
            edges_per_entity=args.graph_edges_per_entity,
            memories=args.graph_memories,
            embedder=embedder,
            queries=args.graph_queries,
        )
        print(
            f"Graph fixture: {row['entities']:,} entities, {row['edges']:,} edges, "
            f"{row['memories']:,} memories, {row['mentions_linked']:,} mentions linked "
            f"(sync={row['graph_sync_ms']:.1f} ms, link_mentions={row['link_mentions_ms']:.1f} ms, "
            f"db={row['db_mb']:.1f} MB)"
        )
        print("| Operation | p50 (ms) | p95 (ms) |")
        print("|---|---:|---:|")
        for op, vals in row["operations"].items():
            print(f"| `{op}` | {vals['p50_ms']:.2f} | {vals['p95_ms']:.2f} |")
        return 0

    print("| Memories | Adds per second | Recall p50 (ms) | Recall p95 (ms) | Database (MB) |")
    print("|---:|---:|---:|---:|---:|")
    for size in args.sizes:
        row = measure(size, embedder, args.queries)
        print(
            f"| {size:,} | {row['adds_per_second']:,.0f} | {row['recall_p50_ms']:.0f} "
            f"| {row['recall_p95_ms']:.0f} | {row['db_mb']:.0f} |",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
