from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import GraphData


@dataclass
class RingConfig:
    n_rings: int = 100
    size_min: int = 5
    size_max: int = 10
    density: float = 0.8
    feature_shift: float = 1.0
    feature_noise: float = 0.5
    camouflage_edges: int = 3
    time_steps: list | None = None

    def validate(self) -> None:
        if self.n_rings < 1:
            raise ValueError("n_rings must be at least 1")
        if not 2 <= self.size_min <= self.size_max:
            raise ValueError("need 2 <= size_min <= size_max")
        if not 0 <= self.density <= 1:
            raise ValueError("density must be in [0, 1]")
        if not 0 <= self.feature_shift <= 1:
            raise ValueError("feature_shift must be in [0, 1]")
        if self.feature_noise < 0 or self.camouflage_edges < 0:
            raise ValueError("feature_noise and camouflage_edges must be >= 0")

    def to_json(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path) -> "RingConfig":
        return cls(**json.loads(Path(path).read_text()))


def inject_rings(g: GraphData, cfg: RingConfig, seed: int, profile_idx: np.ndarray):
    """Plant synthetic fraud rings. Returns (new graph, {ring_id: node indices}).

    Ring features are built from real training nodes only (profile_idx), so no
    validation or test information leaks into the generator.
    """
    cfg.validate()
    if g.ring_id is not None:
        raise ValueError("graph already contains rings")
    rng = np.random.default_rng(seed)

    profile_idx = np.asarray(profile_idx)
    fraud_pool = profile_idx[g.y[profile_idx] == 1]
    legit_pool = profile_idx[g.y[profile_idx] == 0]
    if len(fraud_pool) == 0 or len(legit_pool) == 0:
        raise ValueError("profile_idx needs both fraud and legitimate labelled nodes")

    sizes = rng.integers(cfg.size_min, cfg.size_max + 1, size=cfg.n_rings)
    n_old, n_new = g.num_nodes, int(sizes.sum())
    offsets = n_old + np.concatenate([[0], np.cumsum(sizes)[:-1]])

    scale = g.x[profile_idx].std(axis=0)
    fraud_rows = rng.choice(fraud_pool, n_new)
    legit_rows = rng.choice(legit_pool, n_new)
    s = cfg.feature_shift
    noise = cfg.feature_noise * scale * rng.standard_normal((n_new, g.x.shape[1]))
    x_new = (s * g.x[fraud_rows] + (1 - s) * g.x[legit_rows] + noise).astype(np.float32)

    legit_all = np.flatnonzero(g.y == 0)
    ring_steps = None
    legit_by_step = {}
    if g.time_step is not None:
        steps = np.array(sorted(cfg.time_steps)) if cfg.time_steps else np.unique(g.time_step)
        order = rng.permutation(steps)
        ring_steps = np.array([order[r % len(order)] for r in range(cfg.n_rings)])
        for step in np.unique(ring_steps):
            candidates = legit_all[g.time_step[legit_all] == step]
            legit_by_step[int(step)] = candidates if len(candidates) else legit_all

    rings, edge_blocks = {}, []
    for r in range(cfg.n_rings):
        size = int(sizes[r])
        nodes = offsets[r] + np.arange(size)
        rings[r] = nodes

        adj = np.zeros((size, size), dtype=bool)
        order = rng.permutation(size)
        # a random path keeps every ring connected even when density is low
        adj[order[:-1], order[1:]] = True
        adj |= np.triu(rng.random((size, size)) < cfg.density, 1)
        adj |= adj.T
        i, j = np.nonzero(np.triu(adj, 1))
        internal = np.stack([nodes[i], nodes[j]])
        edge_blocks.append(np.concatenate([internal, internal[::-1]], axis=1))

        candidates = legit_by_step[int(ring_steps[r])] if ring_steps is not None else legit_all
        k = min(cfg.camouflage_edges, len(candidates))
        if k > 0:
            src = np.repeat(nodes, k)
            dst = np.concatenate([rng.choice(candidates, k, replace=False) for _ in nodes])
            camo = np.stack([src, dst])
            edge_blocks.append(np.concatenate([camo, camo[::-1]], axis=1))

    ring_id = np.concatenate(
        [np.full(n_old, -1, dtype=np.int32), np.repeat(np.arange(cfg.n_rings), sizes).astype(np.int32)]
    )
    time_step = None
    if g.time_step is not None:
        time_step = np.concatenate([g.time_step, np.repeat(ring_steps, sizes).astype(g.time_step.dtype)])

    g_new = g.copy_with(
        name=f"{g.name}+rings",
        x=np.vstack([g.x, x_new]),
        y=np.concatenate([g.y, np.ones(n_new, dtype=g.y.dtype)]),
        edge_index=np.concatenate([g.edge_index, *edge_blocks], axis=1).astype(np.int64),
        time_step=time_step,
        ring_id=ring_id,
    )
    return g_new, rings


def ring_report(g: GraphData, rings: dict) -> pd.DataFrame:
    """Per-ring check: size, step, internal density, camouflage edges."""
    if g.ring_id is None:
        raise ValueError("graph has no rings")
    src, dst = g.edge_index
    src_ring = g.ring_id[src]
    from_ring = src_ring >= 0
    internal = g.ring_id[dst] == src_ring
    n = len(rings)
    internal_edges = np.bincount(src_ring[from_ring & internal], minlength=n)
    camouflage = np.bincount(src_ring[from_ring & ~internal], minlength=n)

    rows = []
    for r, nodes in rings.items():
        size = len(nodes)
        rows.append(
            {
                "ring": r,
                "size": size,
                "time_step": int(g.time_step[nodes[0]]) if g.time_step is not None else None,
                "internal_density": internal_edges[r] / (size * (size - 1)),
                "camouflage_edges": int(camouflage[r]),
            }
        )
    return pd.DataFrame(rows)


def select_rings(rings: dict, node_idx: np.ndarray, min_fraction: float = 1.0) -> dict:
    """Rings with at least `min_fraction` of their members inside node_idx."""
    node_idx = np.asarray(node_idx)
    return {
        r: nodes
        for r, nodes in rings.items()
        if np.isin(nodes, node_idx).mean() >= min_fraction
    }


def save_rings(path, rings: dict, cfg: RingConfig, seed: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "config": asdict(cfg),
        "rings": {str(r): nodes.tolist() for r, nodes in rings.items()},
    }
    Path(path).write_text(json.dumps(payload))


def load_rings(path):
    payload = json.loads(Path(path).read_text())
    rings = {int(r): np.array(nodes, dtype=np.int64) for r, nodes in payload["rings"].items()}
    return rings, RingConfig(**payload["config"]), payload["seed"]
