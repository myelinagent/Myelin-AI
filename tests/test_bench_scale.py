"""Tests for bench/scale.py graph latency mode."""

from __future__ import annotations

from bench.scale import main, measure_graph


def test_measure_graph_synthetic_smoke(capsys) -> None:
    row = measure_graph(
        entities=20,
        edges_per_entity=2.5,
        memories=100,
        queries=5,
    )
    assert row["entities"] == 20
    assert row["edges"] == 50
    assert row["memories"] == 100
    assert row["mentions_linked"] > 0
    ops = row["operations"]
    assert set(ops.keys()) == {
        "entity",
        "neighbors_d1",
        "neighbors_d2",
        "recall_about",
        "recall_plain",
    }
    for vals in ops.values():
        assert vals["p50_ms"] >= 0.0
        assert vals["p95_ms"] >= vals["p50_ms"]

    rc = main(
        [
            "--graph",
            "--graph-entities",
            "12",
            "--graph-memories",
            "40",
            "--graph-queries",
            "4",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "`neighbors_d2`" in out
    assert "`recall_about`" in out
