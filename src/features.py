from __future__ import annotations

import numpy as np
from scipy import sparse

from .data import GraphData


def base_columns(g: GraphData, base: str) -> list:
    """Column indices of the node's own features. 'local' needs Elliptic's local_ names."""
    if base == "all":
        return list(range(g.x.shape[1]))
    if base == "local":
        cols = [i for i, name in enumerate(g.feature_names) if name.startswith("local_")]
        return cols or list(range(g.x.shape[1]))
    raise ValueError("base must be 'local' or 'all'")


def aggregate_neighbours(x, edge_index, time_step=None, direction: str = "both"):
    """Mean of neighbour features and neighbour count for every node.

    With time_step, a node only uses neighbours from its own step or earlier.
    """
    n = x.shape[0]
    src, dst = edge_index
    if direction == "both":
        node, nbr = np.concatenate([src, dst]), np.concatenate([dst, src])
    elif direction == "in":
        node, nbr = dst, src
    elif direction == "out":
        node, nbr = src, dst
    else:
        raise ValueError("direction must be 'both', 'in' or 'out'")

    keep = node != nbr
    if time_step is not None:
        keep &= time_step[nbr] <= time_step[node]
    node, nbr = node[keep], nbr[keep]

    # an undirected pair appears twice when both directions exist
    _, first = np.unique(node.astype(np.int64) * n + nbr, return_index=True)
    node, nbr = node[first], nbr[first]

    adjacency = sparse.csr_matrix((np.ones(len(node), dtype=np.float32), (node, nbr)), shape=(n, n))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    mean = (adjacency @ x) / np.maximum(degree, 1)[:, None]
    return mean.astype(np.float32), degree.astype(np.float32)


def build_feature_matrix(g: GraphData, base: str = "local", aggregate: bool = False, direction: str = "both"):
    """Node features, optionally with neighbour means and log(1 + degree). Returns (X, names)."""
    cols = base_columns(g, base)
    own = g.x[:, cols]
    names = [g.feature_names[i] for i in cols]
    if not aggregate:
        return own, names

    mean, degree = aggregate_neighbours(own, g.edge_index, g.time_step, direction)
    X = np.hstack([own, mean, np.log1p(degree)[:, None]]).astype(np.float32)
    return X, names + [f"nbr_mean_{name}" for name in names] + ["log_degree"]


def feature_tag(base: str, aggregate: bool) -> str:
    return f"{base}agg" if aggregate else base


def parse_feature_tag(tag: str):
    """'localagg' -> ('local', True)."""
    aggregate = tag.endswith("agg")
    return tag[:-3] if aggregate else tag, aggregate
