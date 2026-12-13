"""Evidence-subgraph drawing with plotly (used by the app). Needs only networkx + plotly."""
import networkx as nx
import plotly.graph_objects as go


def subgraph_figure(ex: dict) -> go.Figure:
    """ex: one entry of *_examples.json (target, ring, topk, importance, nodes, edges)."""
    G = nx.Graph(); G.add_nodes_from(ex["nodes"]); G.add_edges_from(ex["edges"])
    pos = nx.spring_layout(G, seed=1)
    ring, topk, target = set(ex["ring"]), set(ex["topk"]), ex["target"]
    ex_, ey_ = [], []
    for u, v in G.edges:
        ex_ += [pos[u][0], pos[v][0], None]; ey_ += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex_, y=ey_, mode="lines", line=dict(width=1, color="#aaa"), hoverinfo="none", showlegend=False))
    groups = {"explained node": [target],
              "true ring member": [n for n in G if n in ring and n != target],
              "other": [n for n in G if n not in ring]}
    colors = {"explained node": "gold", "true ring member": "crimson", "other": "lightgrey"}
    for name, nodes in groups.items():
        if not nodes: continue
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text", name=name,
            text=[str(n) for n in nodes], textposition="top center",
            marker=dict(size=[14 + 40 * ex["importance"].get(str(n), 0) for n in nodes], color=colors[name],
                        line=dict(width=[3 if n in topk else 0 for n in nodes], color="black")),
            hovertext=[f"node {n}<br>importance {ex['importance'].get(str(n), 0):.2f}<br>explainer top-k: {n in topk}" for n in nodes],
            hoverinfo="text"))
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10), xaxis_visible=False, yaxis_visible=False,
                      title="Evidence subgraph (black outline = explainer's top-k, size = importance)")
    return fig
