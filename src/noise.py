from __future__ import annotations

import numpy as np

from .data import GraphData

KINDS = ("none", "remove", "add", "shuffle")


def _random_partner(g: GraphData, src: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random node for each src, from the same time step when the graph has steps."""
    if g.time_step is None:
        return rng.integers(0, g.num_nodes, len(src))
    order = np.argsort(g.time_step, kind="stable")
    sorted_steps = g.time_step[order]
    first = np.searchsorted(sorted_steps, g.time_step[src], side="left")
    last = np.searchsorted(sorted_steps, g.time_step[src], side="right")
    pick = first + (rng.random(len(src)) * (last - first)).astype(np.int64)
    return order[pick]


def remove_edges(g: GraphData, frac: float, rng: np.random.Generator) -> GraphData:
    m = g.num_edges
    drop = rng.choice(m, int(round(frac * m)), replace=False)
    keep = np.ones(m, dtype=bool)
    keep[drop] = False
    return g.copy_with(edge_index=g.edge_index[:, keep])


def add_edges(g: GraphData, frac: float, rng: np.random.Generator) -> GraphData:
    n_add = int(round(frac * g.num_edges))
    src = rng.integers(0, g.num_nodes, n_add)
    dst = _random_partner(g, src, rng)
    ok = src != dst
    extra = np.stack([src[ok], dst[ok]]).astype(np.int64)
    return g.copy_with(edge_index=np.concatenate([g.edge_index, extra], axis=1))


def shuffle_edges(g: GraphData, frac: float, rng: np.random.Generator) -> GraphData:
    """Rewire the targets of a fraction of edges among edges of the same time step.

    Each node keeps its out-degree and the pool of targets is reused, so only who
    is connected to whom changes.
    """
    m = g.num_edges
    src, dst = g.edge_index
    chosen = rng.choice(m, int(round(frac * m)), replace=False)
    group = g.time_step[src[chosen]] if g.time_step is not None else np.zeros(len(chosen), dtype=int)

    new_dst = dst.copy()
    for step in np.unique(group):
        members = chosen[group == step]
        new_dst[members] = dst[rng.permutation(members)]

    edge_index = np.stack([src, new_dst])
    return g.copy_with(edge_index=edge_index[:, edge_index[0] != edge_index[1]])


def corrupt_edges(g: GraphData, kind: str, frac: float, seed: int) -> GraphData:
    """Return a copy of g with noisy edges. frac is a share of the original edge count."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if not 0 <= frac <= 1:
        raise ValueError("frac must be in [0, 1]")
    if kind == "none" or frac == 0:
        return g
    rng = np.random.default_rng(seed)
    return {"remove": remove_edges, "add": add_edges, "shuffle": shuffle_edges}[kind](g, frac, rng)


def noise_tag(kind: str, frac: float) -> str:
    return "none" if kind == "none" or frac == 0 else f"{kind}{int(round(frac * 100))}"


def parse_noise_tag(tag: str):
    """'remove10' -> ('remove', 0.10). 'none' -> ('none', 0.0)."""
    if tag == "none":
        return "none", 0.0
    for kind in ("remove", "add", "shuffle"):
        if tag.startswith(kind):
            return kind, int(tag[len(kind):]) / 100
    raise ValueError(f"unknown noise tag: {tag}")
