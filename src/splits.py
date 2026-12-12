from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import GraphData

TEMPORAL_RANGES = {"train": (1, 34), "val": (35, 41), "test": (42, 49)}


def temporal_split(g: GraphData, ranges: dict | None = None) -> dict:
    """Labelled nodes grouped by time-step range. Fixed rule, no randomness."""
    if g.time_step is None:
        raise ValueError("temporal_split needs a graph with time steps")
    ranges = ranges or TEMPORAL_RANGES
    labelled = g.labelled_mask
    return {
        name: np.flatnonzero(labelled & (g.time_step >= lo) & (g.time_step <= hi))
        for name, (lo, hi) in ranges.items()
    }


def random_split(
    g: GraphData,
    seed: int,
    like: dict | None = None,
    fractions: tuple = (0.6, 0.2, 0.2),
) -> dict:
    """Stratified random split of labelled nodes.

    With `like` (for example the temporal split) it uses the same node pool and the
    same train/val/test sizes, so random vs temporal differ only in how nodes are chosen.
    """
    if like is not None:
        pool = np.concatenate([like["train"], like["val"], like["test"]])
        n_train, n_val = len(like["train"]), len(like["val"])
    else:
        pool = np.flatnonzero(g.labelled_mask)
        if len(pool) == 0:
            raise ValueError("graph has no labelled nodes; check the labels and first_labelled in load_amazon")
        n_train = int(round(fractions[0] * len(pool)))
        n_val = int(round(fractions[1] * len(pool)))

    labels = g.y[pool]
    train, rest, _, labels_rest = train_test_split(
        pool, labels, train_size=n_train, stratify=labels, random_state=seed
    )
    val, test = train_test_split(rest, train_size=n_val, stratify=labels_rest, random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def check_split(g: GraphData, split: dict) -> None:
    """Raise if the parts overlap or contain unlabelled nodes."""
    parts = [np.asarray(split[k]) for k in ("train", "val", "test")]
    for i in range(3):
        if not g.labelled_mask[parts[i]].all():
            raise ValueError("split contains unlabelled nodes")
        for j in range(i + 1, 3):
            if np.intersect1d(parts[i], parts[j]).size:
                raise ValueError("split parts overlap")


def split_summary(g: GraphData, split: dict) -> pd.DataFrame:
    rows = []
    for name in ("train", "val", "test"):
        idx = split[name]
        row = {
            "split": name,
            "nodes": len(idx),
            "fraud": int((g.y[idx] == 1).sum()),
            "fraud_rate": float((g.y[idx] == 1).mean()) if len(idx) else float("nan"),
        }
        if g.time_step is not None and len(idx):
            row["first_step"] = int(g.time_step[idx].min())
            row["last_step"] = int(g.time_step[idx].max())
        rows.append(row)
    return pd.DataFrame(rows)


def save_split(split: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.int64) for k, v in split.items()})


def load_split(path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def edges_among(g: GraphData, nodes: np.ndarray) -> np.ndarray:
    """Edges whose two endpoints are both in `nodes` (node numbering unchanged)."""
    member = np.zeros(g.num_nodes, dtype=bool)
    member[nodes] = True
    keep = member[g.edge_index[0]] & member[g.edge_index[1]]
    return g.edge_index[:, keep]


def inductive_edge_sets(g: GraphData, split: dict) -> dict:
    """Inductive setting: train sees only train nodes, val adds val nodes, test sees all.

    Transductive setting simply uses g.edge_index everywhere.
    """
    train_nodes = np.asarray(split["train"])
    val_nodes = np.concatenate([train_nodes, split["val"]])
    return {
        "train": edges_among(g, train_nodes),
        "val": edges_among(g, val_nodes),
        "test": g.edge_index,
    }


def edges_up_to_step(g: GraphData, step: int) -> np.ndarray:
    """Edges whose endpoints both exist at or before `step` (no future information)."""
    if g.time_step is None:
        raise ValueError("graph has no time steps")
    ok = (g.time_step[g.edge_index[0]] <= step) & (g.time_step[g.edge_index[1]] <= step)
    return g.edge_index[:, ok]
