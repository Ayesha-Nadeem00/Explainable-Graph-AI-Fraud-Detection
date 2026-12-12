"""Explain planted-ring nodes and score the explanations (O5, H3).

Needs from Zainab:
  src/data.py        load_dataset(name) -> dict(x=np.float32[N,F] (already scaled with train-only scaler),
                                               y=np[N] (-1 = unlabelled), edge_index=np[2,E])
  src/models/gnn.py  build_model(name, in_dim) -> torch.nn.Module  (see explain.py for the output contract)
  results/models/{dataset}_{model}_seed{s}.pt   state_dicts for seeds 0,1,2

Examples:
  python src/run_explanations.py --dataset amazon --model gcn
  python src/run_explanations.py --dataset amazon --model gcn --ablation
Rings and the explained nodes are FIXED (ring_seed) so that stability across MODEL seeds is meaningful.
k = (ring size - 1): the explained node is excluded from the ranking because it is trivially in its own ring.
"""
import argparse, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import degree
from rings_demo import RingConfig, inject_rings
from seeds import SEEDS, set_seed
import explain as ex
import explain_scoring as sc

ROOT = Path(__file__).resolve().parents[1]


def conditions(ablation: bool):
    conds = [("base", RingConfig(), 0.0)]
    if ablation:                                   # one factor at a time
        for p in (0.4, 0.6): conds.append((f"p_in={p}", RingConfig(p_in=p), 0.0))
        for c in (0, 10):    conds.append((f"camouflage={c}", RingConfig(n_camouflage=c), 0.0))
        for f in (0.25, 1.0): conds.append((f"feat_noise={f}", RingConfig(feat_noise=f), 0.0))
        for s in ((3, 5), (10, 15)): conds.append((f"size={s[0]}-{s[1]}", RingConfig(size_min=s[0], size_max=s[1]), 0.0))
        for d in (0.05, 0.10, 0.20): conds.append((f"edge_noise={d}", RingConfig(), d))
    return conds


def drop_edges(ei, frac, rng):
    if frac <= 0: return ei
    return ei[:, rng.random(ei.shape[1]) >= frac]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--n_nodes", type=int, default=200)        # proposal: max 200 nodes per setting
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--ring_seed", type=int, default=0); ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()

    from data import load_dataset
    from models.gnn import build_model
    d = load_dataset(a.dataset)
    out_dir = ROOT / "results/explanations"; out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows, all_records, examples = [], [], []

    for cond, cfg, edge_noise in conditions(a.ablation):
        rg = inject_rings(d["x"], d["edge_index"], d["y"], cfg, seed=a.ring_seed)
        rng = np.random.default_rng(a.ring_seed)
        ei_np = drop_edges(rg.edge_index, edge_noise, rng)
        x = torch.tensor(rg.x); ei = torch.tensor(ei_np, dtype=torch.long)
        deg = degree(ei[0], num_nodes=x.size(0)).numpy()
        ring_nodes = np.where(rg.ring_id >= 0)[0]
        sample = rng.choice(ring_nodes, size=min(a.n_nodes, len(ring_nodes)), replace=False)
        records, topk_by_node = [], {int(n): [] for n in sample}

        for seed in SEEDS:
            set_seed(seed)
            model = build_model(a.model, x.size(1))
            model.load_state_dict(torch.load(ROOT / f"results/models/{a.dataset}_{a.model}_seed{seed}.pt", map_location="cpu"))
            model.eval()
            brng = np.random.default_rng(1000 + seed)
            for node in sample:
                node = int(node); ring = rg.rings[rg.ring_id[node]]
                truth = [m for m in ring if m != node]; k = len(truth)
                e = ex.explain_node(model, x, ei, node, hops=a.hops, epochs=a.epochs, seed=seed)
                ranked, local_order = ex.ranked_original_ids(e)
                cands = ranked                                           # same candidate pool for all methods
                rnd = sc.random_baseline(cands, k, brng)
                dgr = sc.degree_baseline(cands, deg, k)
                f = ex.fidelity_sparsity(model, e, local_order, k)
                records.append(dict(condition=cond, seed=seed, node_id=node, ring_id=int(rg.ring_id[node]),
                                    ring_size=len(ring), k=k,
                                    recall=sc.recall_at_k(ranked, truth, k), precision=sc.precision_at_k(ranked, truth, k),
                                    recall_random=sc.recall_at_k(rnd, truth, k), precision_random=sc.precision_at_k(rnd, truth, k),
                                    recall_degree=sc.recall_at_k(dgr, truth, k), precision_degree=sc.precision_at_k(dgr, truth, k),
                                    ring_in_subgraph=len(set(truth) & set(map(int, e["sub_nodes"]))) / k, **f))
                topk_by_node[node].append([int(i) for i in ranked[:k]])
                if cond == "base" and seed == SEEDS[0] and len(examples) < 20:     # small file for the app
                    imp = dict(zip(map(int, e["sub_nodes"]), map(float, e["importance"])))
                    show = set([node] + [int(i) for i in ranked[:k]] + [m for m in truth if m in imp])
                    li = {int(n): i for i, n in enumerate(e["sub_nodes"])}
                    sub_ei = e["edge_index"].numpy(); nodes_arr = e["sub_nodes"]
                    edges = [[int(nodes_arr[u]), int(nodes_arr[v])] for u, v in sub_ei.T
                             if int(nodes_arr[u]) in show and int(nodes_arr[v]) in show and u < v]
                    examples.append(dict(dataset=a.dataset, model=a.model, target=node, ring=[int(m) for m in ring],
                                         score=f["score"], k=k, topk=[int(i) for i in ranked[:k]],
                                         importance={str(i): imp[i] for i in show if i in imp},
                                         nodes=sorted(show), edges=edges, recall=records[-1]["recall"]))
        stability = {n: sc.mean_pairwise_jaccard(v) for n, v in topk_by_node.items()}
        for r in records: r["jaccard"] = stability[r["node_id"]]
        all_records += records
        row = sc.summarize(records, stability)
        summary_rows.append(dict(dataset=a.dataset, model=a.model, condition=cond, **row, **{f"ring_{k_}": v for k_, v in cfg.__dict__.items()}, edge_noise=edge_noise))
        print(cond, {k_: round(v, 3) for k_, v in row.items() if isinstance(v, float)})

    pd.DataFrame(all_records).to_csv(out_dir / f"{a.dataset}_{a.model}_records.csv", index=False)
    json.dump(examples, open(out_dir / f"{a.dataset}_{a.model}_examples.json", "w"))
    tab = ROOT / "results/tables/explanations.csv"
    new = pd.DataFrame(summary_rows)
    if tab.exists():
        old = pd.read_csv(tab); old = old[~((old.dataset == a.dataset) & (old.model == a.model))]
        new = pd.concat([old, new])
    new.to_csv(tab, index=False)


if __name__ == "__main__":
    main()
