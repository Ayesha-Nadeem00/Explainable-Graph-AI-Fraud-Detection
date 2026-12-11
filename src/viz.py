from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .data import GraphData
from .splits import edges_among


def with_neighbours(g: GraphData, nodes) -> np.ndarray:
    """The given nodes plus every node linked to them."""
    nodes = np.asarray(nodes)
    src, dst = g.edge_index
    touching = np.isin(src, nodes) | np.isin(dst, nodes)
    return np.unique(np.concatenate([nodes, src[touching], dst[touching]]))


def draw_subgraph(g: GraphData, nodes, highlight=None, title: str | None = None, ax=None):
    """Draw the subgraph on `nodes`. Nodes in `highlight` are red, the rest blue."""
    nodes = np.asarray(nodes)
    highlight = set(np.asarray(highlight if highlight is not None else []).tolist())
    sub = edges_among(g, nodes)

    graph = nx.Graph()
    graph.add_nodes_from(nodes.tolist())
    graph.add_edges_from(zip(sub[0].tolist(), sub[1].tolist()))
    pos = nx.spring_layout(graph, seed=0)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure
    colours = ["tab:red" if n in highlight else "tab:blue" for n in graph.nodes]
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.4, width=0.8)
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=colours, node_size=60)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return fig
