"""Planted fraud-ring injection (numpy only, no torch).

Rings are SYNTHETIC: a controlled proxy for coordinated fraud, labelled fraud by
construction, so explanations can be scored against known members.
Ring parameters are explicit (RingConfig) and are varied in the ablation (Risk 3).
"""
from dataclasses import dataclass, asdict
import json
import numpy as np


@dataclass
class RingConfig:
    n_rings: int = 50
    size_min: int = 5
    size_max: int = 10
    p_in: float = 0.8          # density of links inside a ring
    feat_noise: float = 0.5    # 0 = identical to fraud mean, larger = harder
    n_camouflage: int = 3      # links from each ring node to legitimate nodes


@dataclass
class RingGraph:
    x: np.ndarray
    y: np.ndarray
    edge_index: np.ndarray     # shape (2, E), both directions
    rings: list                # list of lists of NEW node ids
    ring_id: np.ndarray        # -1 for original nodes, ring index for ring nodes
    n_orig: int
    config: dict


def inject_rings(x, edge_index, y, cfg: RingConfig = RingConfig(), seed: int = 0) -> RingGraph:
    x = np.asarray(x, dtype=np.float32)
    edge_index = np.asarray(edge_index)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    fraud = x[y == 1]
    if len(fraud) == 0:
        raise ValueError("No labelled fraud nodes to build fraud-like profiles from.")
    mu, sd = fraud.mean(0), fraud.std(0)
    legit = np.where(y == 0)[0]
    if len(legit) == 0:
        raise ValueError("No labelled legitimate nodes for camouflage links.")

    new_x, new_edges, rings = [], [], []
    nxt = n
    for _ in range(cfg.n_rings):
        k = int(rng.integers(cfg.size_min, cfg.size_max + 1))
        ids = list(range(nxt, nxt + k))
        nxt += k
        new_x.append((mu + cfg.feat_noise * sd * rng.standard_normal((k, x.shape[1]))).astype(np.float32))
        pairs = {(ids[i], ids[i + 1]) for i in range(k - 1)}          # chain keeps ring connected
        for a in range(k):
            for b in range(a + 1, k):
                if rng.random() < cfg.p_in:
                    pairs.add((ids[a], ids[b]))
        for a, b in pairs:
            new_edges += [(a, b), (b, a)]
        if cfg.n_camouflage > 0:
            for a in ids:
                for t in rng.choice(legit, size=cfg.n_camouflage, replace=False):
                    new_edges += [(a, int(t)), (int(t), a)]
        rings.append(ids)

    x_new = np.concatenate([x] + new_x, axis=0)
    y_new = np.concatenate([y, np.ones(nxt - n, dtype=y.dtype)])
    ei_new = np.concatenate([edge_index, np.array(new_edges, dtype=edge_index.dtype).T], axis=1)
    ring_id = np.full(nxt, -1, dtype=int)
    for r, ids in enumerate(rings):
        ring_id[ids] = r
    return RingGraph(x_new, y_new, ei_new, rings, ring_id, n, asdict(cfg))


def save_rings(rg: RingGraph, path):
    with open(path, "w") as f:
        json.dump(dict(config=rg.config, n_orig=rg.n_orig, rings=rg.rings), f)
