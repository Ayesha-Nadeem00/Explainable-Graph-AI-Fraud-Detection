"""GNN explanations with PyTorch Geometric (GNNExplainer) + faithfulness metrics.

MODEL CONTRACT (agreed with Zainab):  model(x, edge_index) -> raw LOGIT of the fraud class,
shape [N] or [N, 1]. (Apply sigmoid yourself to get a probability.)
"""
import numpy as np
import torch
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph, subgraph


class _Wrap(torch.nn.Module):
    """Makes any model output shape [N,1] so the PyG explainer is happy."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x, edge_index):
        return self.m(x, edge_index).reshape(x.size(0), -1)[:, :1]


@torch.no_grad()
def prob_of(model, x, edge_index, node):
    model.eval()
    return float(torch.sigmoid(_Wrap(model)(x, edge_index)[node, 0]))


def neighbourhood(node, edge_index, n, hops=2, max_nodes=400, seed=0):
    """Computation subgraph of `node`. If too big, fall back to 1 hop, then random neighbour sampling."""
    for h in (hops, 1):
        subset, ei, mapping, _ = k_hop_subgraph(node, h, edge_index, relabel_nodes=True, num_nodes=n)
        if subset.numel() <= max_nodes:
            return subset, ei, int(mapping[0])
    g = torch.Generator().manual_seed(seed)
    others = subset[subset != node]
    keep = others[torch.randperm(others.numel(), generator=g)[:max_nodes - 1]]
    subset = torch.cat([torch.tensor([node]), keep])
    ei, _ = subgraph(subset, edge_index, relabel_nodes=True, num_nodes=n)   # relabelled by position
    return subset, ei, 0


def explain_node(model, x, edge_index, node, hops=2, epochs=100, max_nodes=400, seed=0):
    """Returns dict: sub_nodes (original ids), importance (per sub node), edge_index (local), target (local idx)."""
    subset, ei, t = neighbourhood(node, edge_index, x.size(0), hops, max_nodes, seed)
    xs = x[subset]
    torch.manual_seed(seed)
    explainer = Explainer(
        model=_Wrap(model), algorithm=GNNExplainer(epochs=epochs), explanation_type="model",
        node_mask_type="object", edge_mask_type="object",
        model_config=dict(mode="binary_classification", task_level="node", return_type="raw"))
    exp = explainer(xs, ei, index=t)
    return dict(sub_nodes=subset.numpy(), importance=exp.node_mask.detach().view(-1).numpy(),
                edge_index=ei, x=xs, target=t)


def _keep_edges(ei, keep_mask):
    return ei[:, keep_mask[ei[0]] & keep_mask[ei[1]]]


def fidelity_sparsity(model, e, ranked_local, k):
    """fidelity+  = p_full - p(top-k nodes removed)   (higher = explanation was necessary)
       fidelity-  = p_full - p(only top-k + target kept) (lower = explanation was sufficient)
       sparsity   = 1 - k / (#candidate nodes)"""
    xs, ei, t = e["x"], e["edge_index"], e["target"]
    n = xs.size(0)
    p_full = prob_of(model, xs, ei, t)
    top = torch.as_tensor(np.asarray(ranked_local[:k]), dtype=torch.long)
    remove = torch.zeros(n, dtype=torch.bool); remove[top] = True
    only = torch.zeros(n, dtype=torch.bool); only[top] = True; only[t] = True
    p_removed = prob_of(model, xs, _keep_edges(ei, ~remove), t)
    p_only = prob_of(model, xs, _keep_edges(ei, only), t)
    return dict(score=p_full, fid_plus=p_full - p_removed, fid_minus=p_full - p_only,
                sparsity=1 - k / max(n - 1, 1))


def ranked_original_ids(e):
    """Candidate nodes (target excluded) ranked by importance, as ORIGINAL ids + local indices."""
    order = np.argsort(-e["importance"], kind="stable")
    order = order[order != e["target"]]
    return e["sub_nodes"][order], order
