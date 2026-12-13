"""Explain planted-ring nodes with Zainab's trained GNN checkpoints and score the explanations (O5, H3).

Run from the repo root (needs torch + torch_geometric, e.g. on Colab):
  python -m src.run_explanations --dataset elliptic --arch gcn --features local
  python -m src.run_explanations --dataset amazon   --arch sage --features all --ablation

It uses Zainab's own code: prepare_inputs (ring graph + leak-free split), select_rings (rings fully inside the
TEST part), build_feature_matrix, corrupt_edges, and the checkpoints written by
  python -m src.gnn <dataset> --archs gcn sage --rings --features <tag> --seeds 0 1 2
(checkpoint = models/<dataset>rings_<split>_<arch>_<features>_none_<imbalance>_seed<k>.pt)

Definitions used (write them in the report):
  * k = ring size - 1 : the explained node is excluded from the ranking (it is trivially in its own ring).
  * Rings are re-generated for every seed (Zainab's prepare/with_rings), so 'stability' is measured
      (a) across 3 EXPLAINER random seeds on the same model and node, and
      (b) under graph noise: top-k with noisy edges vs top-k on the clean graph (same node).
    Seed spread of recall (recall_seed_std) is measured across the 3 trained models.
  * Ring-parameter ablation reuses the checkpoint trained on the DEFAULT rings (a test-time stress test).
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                          # so that `src.xxx` imports work
sys.path.append(str(Path(__file__).resolve().parent))  # so that explain / explain_scoring / seeds work

import explain as ex                                    # noqa: E402
import explain_scoring as sc                            # noqa: E402
from seeds import set_seed                              # noqa: E402
from src.baselines import run_name                      # noqa: E402
from src.features import build_feature_matrix, parse_feature_tag  # noqa: E402
from src.gnn import load_checkpoint, undirected         # noqa: E402
from src.noise import corrupt_edges, parse_noise_tag    # noqa: E402
from src.rings import RingConfig, inject_rings, select_rings  # noqa: E402
from src.runio import MODELS_DIR, load_dataset, load_split_for, prepare_inputs  # noqa: E402
from src.splits import inductive_edge_sets, temporal_split  # noqa: E402

DEFAULT_SPLIT = {"elliptic": "temporal", "amazon": "random"}


def conditions(dataset, ablation):
    """(name, ring-config overrides, edge-noise tag). The first one is the base condition."""
    conds = [("base", {}, None)]
    if ablation:
        for v in (0.4, 0.6): conds.append((f"density={v}", {"density": v}, None))
        for v in (0, 10): conds.append((f"camouflage={v}", {"camouflage_edges": v}, None))
        for v in (0.5, 0.75): conds.append((f"feature_shift={v}", {"feature_shift": v}, None))
        for v in (1.0, 2.0): conds.append((f"feature_noise={v}", {"feature_noise": v}, None))
        for lo, hi in ((3, 5), (10, 15)): conds.append((f"size={lo}-{hi}", {"size_min": lo, "size_max": hi}, None))
        for t in ("remove10", "remove20", "add10", "add20"): conds.append((f"edge_{t}", {}, t))
    return conds


def ring_graph(dataset, split_name, seed, overrides):
    """Ring graph + split + {ring_id: nodes}. Base condition = exactly what Zainab trained on."""
    if not overrides:
        g, split, _ = prepare_inputs(dataset, split_name, seed, rings=True)
    else:                                              # same logic as runio.with_rings, with a modified config
        cfg = replace(RingConfig.from_json(ROOT / "configs" / f"rings_{dataset}.json"), **overrides)
        g0 = load_dataset(dataset)
        base = load_split_for(dataset, split_name, seed)
        g, rings = inject_rings(g0, cfg, seed=seed, profile_idx=base["train"])
        if dataset == "elliptic":
            split = temporal_split(g)
        else:
            rng = np.random.default_rng(seed + 12345)
            sizes = np.array([len(base["train"]), len(base["val"]), len(base["test"])], dtype=float)
            parts = {"train": [base["train"]], "val": [base["val"]], "test": [base["test"]]}
            for ring_nodes in rings.values():
                parts[rng.choice(["train", "val", "test"], p=sizes / sizes.sum())].append(np.asarray(ring_nodes))
            split = {k: np.concatenate(v).astype(np.int64) for k, v in parts.items()}
    rings = {int(r): np.flatnonzero(g.ring_id == r) for r in np.unique(g.ring_id[g.ring_id >= 0])}
    return g, split, rings


def to_tensors(g, split, ckpt, setting, ftag, noise_tag, seed):
    """Features (scaled with the CHECKPOINT's train-only scaler) and edges, exactly as in src/gnn.py."""
    if noise_tag:
        kind, frac = parse_noise_tag(noise_tag)
        g = corrupt_edges(g, kind, frac, seed)
    base, agg = parse_feature_tag(ftag)
    X, _ = build_feature_matrix(g, base=base, aggregate=agg)
    x = torch.from_numpy(((X - ckpt["scaler_mean"]) / ckpt["scaler_scale"]).astype("float32"))
    if setting == "inductive":
        ei = undirected(inductive_edge_sets(g, split)["test"])
    else:
        ei = undirected(g.edge_index)
    return x, ei


def summarize_subset(records, stab, jac_clean):
    if not records:
        return None
    df = pd.DataFrame(records)
    keys = [(r["seed"], r["node_id"]) for r in records]
    out = sc.summarize(records, {k: stab[k] for k in keys})
    out["coverage_ring_in_subgraph"] = float(df["ring_in_subgraph"].mean())
    out["sub_vs_full_score_gap"] = float(df["sub_gap"].mean())
    jc = [jac_clean[k] for k in keys if k in jac_clean]
    out["jaccard_vs_clean_graph"] = float(np.mean(jc)) if jc else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["elliptic", "amazon"])
    ap.add_argument("--arch", required=True, choices=["gcn", "sage"])
    ap.add_argument("--features", default="local", help="feature tag of the checkpoint (local / all)")
    ap.add_argument("--setting", default="transductive", choices=["transductive", "inductive"])
    ap.add_argument("--imbalance", default="class_weight")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-nodes", type=int, default=100, help="ring nodes explained per setting (proposal: at most 200)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--max-sub-nodes", type=int, default=2000)
    ap.add_argument("--stab-seeds", type=int, default=3, help="explainer seeds for the stability measure")
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()

    split_name = DEFAULT_SPLIT[a.dataset]
    model_tag = a.arch + ("ind" if a.setting == "inductive" else "")
    out_dir = ROOT / "results/explanations"; out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    all_records, summaries, examples = [], [], []
    base_topk = {}                                           # (seed, node) -> top-k on the clean base graph

    for cond, overrides, noise_tag in conditions(a.dataset, a.ablation):
        recs, stab, jac_clean = [], {}, {}
        for seed in a.seeds:
            name = run_name(f"{a.dataset}rings", split_name, model_tag, a.features, "none", a.imbalance, seed)
            ckpt_path = MODELS_DIR / f"{name}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"{ckpt_path} not found. Train it first:\n  python -m src.gnn {a.dataset} "
                                        f"--archs {a.arch} --rings --features {a.features} --seeds {seed}")
            model, ckpt = load_checkpoint(ckpt_path)
            set_seed(seed)
            g, split, rings = ring_graph(a.dataset, split_name, seed, overrides)
            x, ei = to_tensors(g, split, ckpt, a.setting, a.features, noise_tag, seed)
            with torch.no_grad():
                probs = torch.sigmoid(model(x, ei)).numpy()           # score of EVERY node on the full graph
            thr = float(ckpt["threshold"])
            deg = np.bincount(ei[0].numpy(), minlength=x.shape[0])

            test_rings = select_rings(rings, split["test"], min_fraction=1.0)
            pool = np.concatenate(list(test_rings.values())) if test_rings else np.array([], dtype=int)
            if len(pool) == 0:
                print(f"[{cond}] seed {seed}: no ring lies fully inside the test part, skipped"); continue
            rng = np.random.default_rng(1000 + seed)
            sample = rng.choice(pool, size=min(a.n_nodes, len(pool)), replace=False)
            brng = np.random.default_rng(2000 + seed)

            for node in map(int, sample):
                ring = rings[int(g.ring_id[node])]
                truth = [int(m) for m in ring if m != node]; k = len(truth)
                tops = []
                for j in range(a.stab_seeds):                          # explainer re-run with different seeds
                    e = ex.explain_node(model, x, ei, node, hops=a.hops, epochs=a.epochs,
                                        max_nodes=a.max_sub_nodes, seed=seed + 100 * j)
                    ranked, order = ex.ranked_original_ids(e)
                    tops.append([int(i) for i in ranked[:k]])
                    if j == 0:
                        ranked0, order0, e0 = ranked, order, e
                f = ex.fidelity_sparsity(model, e0, order0, k)
                rnd = sc.random_baseline(ranked0, k, brng); dgr = sc.degree_baseline(ranked0, deg, k)
                key = (seed, node)
                stab[key] = sc.mean_pairwise_jaccard(tops)
                if cond == "base":
                    base_topk[key] = tops[0]
                elif key in base_topk and noise_tag:
                    jac_clean[key] = sc.jaccard(tops[0], base_topk[key])
                recs.append(dict(
                    condition=cond, seed=seed, node_id=node, ring_id=int(g.ring_id[node]), ring_size=len(ring), k=k,
                    recall=sc.recall_at_k(ranked0, truth, k), precision=sc.precision_at_k(ranked0, truth, k),
                    recall_random=sc.recall_at_k(rnd, truth, k), precision_random=sc.precision_at_k(rnd, truth, k),
                    recall_degree=sc.recall_at_k(dgr, truth, k), precision_degree=sc.precision_at_k(dgr, truth, k),
                    ring_in_subgraph=len(set(truth) & set(map(int, e0["sub_nodes"]))) / k,
                    score=float(probs[node]), sub_gap=abs(float(probs[node]) - f["score"]),
                    flagged=bool(probs[node] >= thr), fid_plus=f["fid_plus"], fid_minus=f["fid_minus"],
                    sparsity=f["sparsity"], jaccard=stab[key]))
                if cond == "base" and seed == a.seeds[0] and len(examples) < 20:     # small file for the app
                    imp = dict(zip(map(int, e0["sub_nodes"]), map(float, e0["importance"])))
                    show = set([node] + tops[0] + [m for m in truth if m in imp])
                    nodes_arr, sub_ei = e0["sub_nodes"], e0["edge_index"].numpy()
                    edges = [[int(nodes_arr[u]), int(nodes_arr[v])] for u, v in sub_ei.T
                             if int(nodes_arr[u]) in show and int(nodes_arr[v]) in show and u < v]
                    examples.append(dict(dataset=a.dataset, model=model_tag, target=node, ring=[int(m) for m in ring],
                                         score=float(probs[node]), k=k, topk=tops[0],
                                         importance={str(i): imp[i] for i in show if i in imp},
                                         nodes=sorted(show), edges=edges, recall=recs[-1]["recall"]))
            print(f"[{cond}] seed {seed}: explained {len(sample)} ring nodes")

        all_records += recs
        for label, subset in (("all", recs), ("flagged", [r for r in recs if r["flagged"]])):
            s = summarize_subset(subset, stab, jac_clean)
            if s:
                summaries.append(dict(dataset=a.dataset, model=model_tag, features=a.features, condition=cond,
                                      nodes=label, edge_noise=noise_tag or "none", **s))
                print(f"  {cond:18s} {label:8s} recall {s['recall']:.3f} | random {s['recall_random']:.3f} | "
                      f"degree {s['recall_degree']:.3f} | jaccard {s['jaccard_stability']:.3f} | n={s['n_nodes']}")

    stem = f"{a.dataset}_{model_tag}_{a.features}"
    pd.DataFrame(all_records).to_csv(out_dir / f"{stem}_records.csv", index=False)
    json.dump(examples, open(out_dir / f"{stem}_examples.json", "w"))
    tab, new = ROOT / "results/tables/explanations.csv", pd.DataFrame(summaries)
    if tab.exists() and len(new):
        old = pd.read_csv(tab)
        old = old[~((old.dataset == a.dataset) & (old.model == model_tag) & (old.features == a.features))]
        new = pd.concat([old, new])
    new.to_csv(tab, index=False)
    print("saved", tab)


if __name__ == "__main__":
    main()
