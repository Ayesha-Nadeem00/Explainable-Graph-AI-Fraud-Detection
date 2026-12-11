from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .data import GraphData


def class_summary(g: GraphData) -> dict:
    n = g.num_nodes
    fraud = int((g.y == 1).sum())
    legit = int((g.y == 0).sum())
    unlabelled = int((g.y == -1).sum())
    labelled = fraud + legit
    return {
        "nodes": n,
        "fraud": fraud,
        "legit": legit,
        "unlabelled": unlabelled,
        "fraud_rate_of_all": fraud / n,
        "fraud_rate_of_labelled": fraud / labelled if labelled else float("nan"),
        "unlabelled_share": unlabelled / n,
    }


def per_step_table(g: GraphData) -> pd.DataFrame:
    if g.time_step is None:
        raise ValueError("graph has no time steps")
    df = pd.DataFrame({"step": g.time_step, "y": g.y})
    table = df.groupby("step").agg(
        nodes=("y", "size"),
        fraud=("y", lambda s: int((s == 1).sum())),
        legit=("y", lambda s: int((s == 0).sum())),
    )
    table["unlabelled"] = table["nodes"] - table["fraud"] - table["legit"]
    labelled = (table["fraud"] + table["legit"]).replace(0, np.nan)
    table["fraud_rate_of_labelled"] = table["fraud"] / labelled
    return table.reset_index()


def degrees(g: GraphData) -> dict:
    out_deg = np.bincount(g.edge_index[0], minlength=g.num_nodes)
    in_deg = np.bincount(g.edge_index[1], minlength=g.num_nodes)
    return {"out": out_deg, "in": in_deg, "total": out_deg + in_deg}


def graph_stats(g: GraphData) -> dict:
    n, m = g.num_nodes, g.num_edges
    src, dst = g.edge_index
    keys = src * n + dst
    unique_keys = np.unique(keys)
    reverse_present = float(np.isin(dst * n + src, unique_keys).mean()) if m else float("nan")

    deg = degrees(g)["total"]
    adj = sparse.coo_matrix((np.ones(m), (src, dst)), shape=(n, n))
    n_comp, comp_labels = connected_components(adj, directed=False)
    largest = int(np.bincount(comp_labels).max())

    both_labelled = (g.y[src] >= 0) & (g.y[dst] >= 0)
    same_label = g.y[src] == g.y[dst]
    fraud_edge = (g.y[src] == 1) & (g.y[dst] == 1)
    fraud_nodes = int((g.y == 1).sum())
    fraud_with_fraud_neighbour = len(np.unique(np.concatenate([src[fraud_edge], dst[fraud_edge]])))

    stats = {
        "nodes": n,
        "edges": m,
        "self_loops": int((src == dst).sum()),
        "duplicate_edges": int(m - len(unique_keys)),
        "share_edges_with_reverse": reverse_present,
        "degree_mean": float(deg.mean()),
        "degree_median": float(np.median(deg)),
        "degree_p99": float(np.percentile(deg, 99)),
        "degree_max": int(deg.max()),
        "isolated_nodes": int((deg == 0).sum()),
        "components": int(n_comp),
        "largest_component": largest,
        "labelled_labelled_edges": int(both_labelled.sum()),
        "edge_label_homophily": float(same_label[both_labelled].mean())
        if both_labelled.any()
        else float("nan"),
        "fraud_nodes_with_fraud_neighbour": (
            fraud_with_fraud_neighbour / fraud_nodes if fraud_nodes else float("nan")
        ),
    }
    if g.time_step is not None:
        stats["edges_crossing_time_steps"] = int((g.time_step[src] != g.time_step[dst]).sum())
    return stats


def degree_by_class(g: GraphData) -> pd.DataFrame:
    total = degrees(g)["total"]
    rows = []
    for label, name in [(1, "fraud"), (0, "legit"), (-1, "unlabelled")]:
        d = total[g.y == label]
        if len(d):
            rows.append(
                {
                    "class": name,
                    "nodes": len(d),
                    "mean_degree": d.mean(),
                    "median_degree": np.median(d),
                    "max_degree": d.max(),
                }
            )
    return pd.DataFrame(rows)


def feature_summary(g: GraphData) -> dict:
    x = g.x
    return {
        "features": x.shape[1],
        "missing_values": int(np.isnan(x).sum()),
        "constant_features": int((x.std(axis=0) == 0).sum()),
    }


def plot_class_balance(g: GraphData):
    s = class_summary(g)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar(["fraud", "legit", "unlabelled"], [s["fraud"], s["legit"], s["unlabelled"]])
    ax.set_yscale("log")
    ax.set_ylabel("Number of nodes (log scale)")
    ax.set_title(f"{g.name}: class balance")
    fig.tight_layout()
    return fig


def plot_fraud_per_step(table: pd.DataFrame, mark_steps=(43,)):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(table["step"], table["fraud"], color="tab:red", label="fraud")
    ax.bar(table["step"], table["legit"], bottom=table["fraud"], color="tab:blue", alpha=0.5, label="legit")
    for step in mark_steps:
        ax.axvline(step, color="black", linestyle="--", linewidth=1)
        ax.text(step, ax.get_ylim()[1] * 0.95, f" step {step}", va="top", fontsize=8)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Labelled nodes")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_degree_hist(g: GraphData):
    total = degrees(g)["total"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bins = np.unique(np.logspace(0, np.log10(max(total.max(), 2)), 40).astype(int))
    for label, name in [(0, "legit"), (1, "fraud")]:
        d = total[g.y == label]
        if len(d):
            ax.hist(d[d > 0], bins=bins, alpha=0.6, density=True, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("Node degree (log scale)")
    ax.set_ylabel("Share of nodes")
    ax.legend()
    fig.tight_layout()
    return fig
