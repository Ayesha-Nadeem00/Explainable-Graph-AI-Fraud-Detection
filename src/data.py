from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CS451_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = Path(os.environ.get("CS451_RESULTS_DIR", ROOT / "results"))

ELLIPTIC_FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}
N_LOCAL = 93
N_AGG = 72
# CARE-GNN's Amazon.mat stores the first 3,305 users without a usable label
AMAZON_FIRST_LABELLED = 3305


@dataclass
class GraphData:
    """One graph in plain numpy. y: 1 fraud, 0 legitimate, -1 unlabelled."""

    name: str
    x: np.ndarray
    y: np.ndarray
    edge_index: np.ndarray
    feature_names: list
    time_step: np.ndarray | None = None
    ring_id: np.ndarray | None = None

    @property
    def num_nodes(self) -> int:
        return self.x.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    @property
    def labelled_mask(self) -> np.ndarray:
        return self.y >= 0

    def copy_with(self, **changes) -> "GraphData":
        return replace(self, **changes)

    def to_pyg(self):
        import torch
        from torch_geometric.data import Data

        data = Data(
            x=torch.from_numpy(self.x),
            y=torch.from_numpy(self.y.astype(np.int64)),
            edge_index=torch.from_numpy(self.edge_index),
        )
        if self.time_step is not None:
            data.time_step = torch.from_numpy(self.time_step.astype(np.int64))
        return data


def save_graph(g: GraphData, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "x": g.x,
        "y": g.y,
        "edge_index": g.edge_index,
        "feature_names": np.array(g.feature_names),
        "name": np.array(g.name),
    }
    if g.time_step is not None:
        arrays["time_step"] = g.time_step
    if g.ring_id is not None:
        arrays["ring_id"] = g.ring_id
    np.savez_compressed(path, **arrays)


def load_graph(path) -> GraphData:
    with np.load(path, allow_pickle=False) as f:
        return GraphData(
            name=str(f["name"]),
            x=f["x"],
            y=f["y"],
            edge_index=f["edge_index"],
            feature_names=[str(n) for n in f["feature_names"]],
            time_step=f["time_step"] if "time_step" in f.files else None,
            ring_id=f["ring_id"] if "ring_id" in f.files else None,
        )


def load_elliptic(use_cache: bool = True) -> GraphData:
    """Elliptic Bitcoin graph. Time step is kept out of x on purpose."""
    cache = PROCESSED_DIR / "elliptic.npz"
    if use_cache and cache.exists():
        return load_graph(cache)

    folder = RAW_DIR / "elliptic"
    paths = {key: folder / name for key, name in ELLIPTIC_FILES.items()}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {folder}. Run: python -m src.download_data elliptic"
        )

    n_feat = N_LOCAL + N_AGG
    dtypes = {0: np.int64, 1: np.int32, **{i: np.float32 for i in range(2, 2 + n_feat)}}
    feats = pd.read_csv(paths["features"], header=None, dtype=dtypes)
    if feats.shape[1] != 2 + n_feat:
        raise ValueError(f"Expected {2 + n_feat} columns, found {feats.shape[1]}")

    tx_ids = feats[0].to_numpy()
    time_step = feats[1].to_numpy().astype(np.int32)
    x = feats.iloc[:, 2:].to_numpy(dtype=np.float32)

    classes = pd.read_csv(paths["classes"])
    # raw coding: "1" = illicit, "2" = licit, "unknown"
    coded = (
        classes.set_index("txId")["class"]
        .astype(str)
        .str.strip()
        .map({"unknown": -1, "1": 1, "2": 0})
    )
    y = coded.reindex(tx_ids).to_numpy()
    if pd.isna(y).any():
        raise ValueError("Some transactions have no class or an unexpected class value")
    y = y.astype(np.int8)

    index_of = pd.Series(np.arange(len(tx_ids), dtype=np.int64), index=tx_ids)
    edges = pd.read_csv(paths["edges"])
    src = index_of.reindex(edges.iloc[:, 0].to_numpy()).to_numpy()
    dst = index_of.reindex(edges.iloc[:, 1].to_numpy()).to_numpy()
    keep = ~(pd.isna(src) | pd.isna(dst))
    edge_index = np.vstack([src[keep], dst[keep]]).astype(np.int64)

    names = [f"local_{i}" for i in range(1, N_LOCAL + 1)] + [
        f"agg_{i}" for i in range(1, N_AGG + 1)
    ]
    g = GraphData("elliptic", x, y, edge_index, names, time_step=time_step)
    if use_cache:
        save_graph(g, cache)
    return g


def load_amazon(first_labelled: int = AMAZON_FIRST_LABELLED, use_cache: bool = True) -> GraphData:
    """Amazon fraud graph from Amazon.mat (keys: features, label, homo)."""
    cache = PROCESSED_DIR / "amazon.npz"
    if use_cache and cache.exists():
        return load_graph(cache)

    path = RAW_DIR / "amazon" / "Amazon.mat"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python -m src.download_data amazon")

    mat = loadmat(path)
    x = mat["features"]
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float32)

    y = np.asarray(mat["label"]).ravel().astype(np.int8)
    y[:first_labelled] = -1

    coo = sparse.csr_matrix(mat["homo"]).tocoo()
    keep = coo.row != coo.col
    edge_index = np.vstack([coo.row[keep], coo.col[keep]]).astype(np.int64)

    names = [f"f{i}" for i in range(1, x.shape[1] + 1)]
    g = GraphData("amazon", x, y, edge_index, names)
    if use_cache:
        save_graph(g, cache)
    return g
