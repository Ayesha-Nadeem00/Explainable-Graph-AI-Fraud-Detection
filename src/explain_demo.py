"""A5/A6 dev pipeline: no need to wait for Zainab's checkpoints.
Trains a small 2-layer GCN itself on a ring-injected graph, explains ring nodes with GNNExplainer,
compares with random / highest-degree baselines, and scores recall@k, precision@k, fidelity, sparsity, Jaccard.

  python src/explain_demo.py --synthetic                         # runs anywhere
  python src/explain_demo.py --npz data/amazon.npz               # npz with x, y, edge_index (shape 2xE)
IMPORTANT: confirm the PyG explain API in the docs of YOUR installed version
(https://pytorch-geometric.readthedocs.io/en/latest/modules/explain.html) - this file was not run with PyG here.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import degree
from rings_demo import RingConfig, inject_rings
from seeds import SEEDS, set_seed
import explain as ex
import explain_scoring as sc

ROOT = Path(__file__).resolve().parents[1]


class SmallGCN(torch.nn.Module):
    def __init__(self, d, h=32):
        super().__init__(); self.c1, self.c2 = GCNConv(d, h), GCNConv(h, 1)

    def forward(self, x, edge_index):
        return self.c2(F.relu(self.c1(x, edge_index)), edge_index).view(-1)      # raw fraud logit


def synthetic_graph(n=2000, d=16, seed=0):
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.1).astype(int)
    x = r.normal(size=(n, d)).astype(np.float32); x[y == 1] += 0.7
    ei = r.integers(0, n, (2, 6 * n)); ei = np.concatenate([ei, ei[::-1]], axis=1)
    return x, y, ei


def train(model, x, y, ei, mask, epochs=150, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    yt = torch.tensor(y, dtype=torch.float32)
    pw = torch.tensor((yt[mask] == 0).sum() / max((yt[mask] == 1).sum(), 1))
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x, ei)[mask], yt[mask], pos_weight=pw)
        loss.backward(); opt.step()
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--npz")
    ap.add_argument("--n_nodes", type=int, default=30); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--feat_noise", type=float, default=1.0)
    a = ap.parse_args()
    if a.npz:
        z = np.load(a.npz); x, y, ei = z["x"], z["y"], z["edge_index"]
    else:
        x, y, ei = synthetic_graph()
    rg = inject_rings(x, ei, y, RingConfig(n_rings=20, feat_noise=a.feat_noise), seed=0)
    X = torch.tensor(rg.x); EI = torch.tensor(rg.edge_index, dtype=torch.long)
    deg = degree(EI[0], num_nodes=X.size(0)).numpy()
    ring_nodes = np.where(rg.ring_id >= 0)[0]
    rng = np.random.default_rng(0)
    sample = rng.choice(ring_nodes, size=min(a.n_nodes, len(ring_nodes)), replace=False)

    # 1) METRIC SANITY CHECK first: perfect explainer must give 1.0, random low
    r0 = rg.rings[0]; print("sanity:", sc.sanity_check(r0[1:], list(range(len(deg))), deg, k=len(r0) - 1))

    recs, topk = [], {int(n): [] for n in sample}
    for seed in SEEDS:
        set_seed(seed)
        labelled = np.where(rg.y >= 0)[0]
        mask = torch.zeros(X.size(0), dtype=torch.bool); mask[np.random.default_rng(seed).choice(labelled, int(0.6 * len(labelled)), replace=False)] = True
        model = train(SmallGCN(X.size(1)), X, rg.y, EI, mask)
        brng = np.random.default_rng(100 + seed)
        for node in sample:
            node = int(node); ring = rg.rings[rg.ring_id[node]]; truth = [m for m in ring if m != node]; k = len(truth)
            e = ex.explain_node(model, X, EI, node, epochs=a.epochs, seed=seed)
            ranked, order = ex.ranked_original_ids(e)
            f = ex.fidelity_sparsity(model, e, order, k)
            recs.append(dict(seed=seed, node_id=node, k=k, recall=sc.recall_at_k(ranked, truth, k), precision=sc.precision_at_k(ranked, truth, k),
                             recall_random=sc.recall_at_k(sc.random_baseline(ranked, k, brng), truth, k),
                             recall_degree=sc.recall_at_k(sc.degree_baseline(ranked, deg, k), truth, k),
                             precision_random=0.0, precision_degree=0.0, **f))
            topk[node].append([int(i) for i in ranked[:k]])
    stab = {n: sc.mean_pairwise_jaccard(v) for n, v in topk.items()}
    summ = sc.summarize(recs, stab)
    print(pd.Series(summ).round(3).to_string())
    pd.DataFrame([summ]).to_csv(ROOT / "results/tables/explain_demo.csv", index=False)


if __name__ == "__main__":
    main()
