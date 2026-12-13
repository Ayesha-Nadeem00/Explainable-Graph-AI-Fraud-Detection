"""GCN and GraphSAGE node classifiers (PyTorch Geometric), full-batch.

    python -m src.gnn elliptic --archs gcn sage --splits temporal random --settings transductive inductive
    python -m src.gnn elliptic --archs gcn --splits temporal --rings      # ring graph (explanation study)

File-name model tags: gcn, sage (transductive) and gcnind, sageind (inductive).
Transductive: every split sees the whole edge set (labels of val/test are never used).
Inductive: train sees train-train edges, val adds val nodes, test sees the full graph.
"""
from __future__ import annotations

import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.nn import GCNConv, SAGEConv

from .baselines import run_name
from .features import build_feature_matrix, feature_tag, parse_feature_tag
from .noise import corrupt_edges, noise_tag, parse_noise_tag
from .preprocess import apply_scaler, fit_scaler
from .runio import MODELS_DIR, already_done, finish_run, prepare_inputs, save_curve
from .splits import inductive_edge_sets

ARCHS = ("gcn", "sage")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HP = {"hidden": 64, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4, "patience": 30}


class Net(nn.Module):
    """Two message-passing layers + a linear head. forward returns one logit per node, shape [N]."""

    def __init__(self, arch: str, in_dim: int, hidden: int = 64, dropout: float = 0.5):
        super().__init__()
        conv = GCNConv if arch == "gcn" else SAGEConv
        self.conv1, self.conv2 = conv(in_dim, hidden), conv(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(F.relu(self.conv1(x, edge_index)), self.dropout, self.training)
        x = F.dropout(F.relu(self.conv2(x, edge_index)), self.dropout, self.training)
        return self.head(x).squeeze(-1)


def undirected(edge_index: np.ndarray) -> torch.Tensor:
    """Both directions, no self-loops, no duplicates (edges packed into one int key: fast on millions of edges)."""
    both = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    both = both[:, both[0] != both[1]]
    n = int(both.max()) + 1
    key = np.unique(both[0].astype(np.int64) * n + both[1])
    return torch.from_numpy(np.stack([key // n, key % n]))


def _ap(y, score) -> float:
    return float(average_precision_score(y, score)) if y.sum() > 0 else 0.0


def run_gnn(
    g, dataset, split_name, split, arch, setting, base, aggregate, noise_kind, noise_frac,
    imbalance, seed, max_epochs=200, out_dir=None, model_dir=None, curve_dir=None,
    save_train=False, force=False,
) -> dict:
    if arch not in ARCHS or setting not in ("transductive", "inductive"):
        raise ValueError("arch must be gcn/sage and setting transductive/inductive")
    if imbalance not in ("none", "class_weight"):
        raise ValueError("GNNs support imbalance none or class_weight only (resampling would cut the graph)")
    model_tag = arch + ("ind" if setting == "inductive" else "")
    ftag, ntag = feature_tag(base, aggregate), noise_tag(noise_kind, noise_frac)
    name = run_name(dataset, split_name, model_tag, ftag, ntag, imbalance, seed)
    if not force and (done := already_done(name, out_dir)):
        return done

    started = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    noisy = corrupt_edges(g, noise_kind, noise_frac, seed)
    X, _ = build_feature_matrix(noisy, base=base, aggregate=aggregate)
    scaler = fit_scaler(X, split["train"])
    x = torch.from_numpy(apply_scaler(scaler, X).astype("float32")).to(DEVICE)
    y = torch.from_numpy(g.y.astype("float32")).to(DEVICE)
    idx = {k: torch.from_numpy(np.asarray(split[k]).astype(np.int64)).to(DEVICE) for k in ("train", "val", "test")}

    if setting == "inductive":
        sets = inductive_edge_sets(noisy, split)
        edges = {k: undirected(v).to(DEVICE) for k, v in sets.items()}
    else:
        full = undirected(noisy.edge_index).to(DEVICE)
        edges = {"train": full, "val": full, "test": full}

    pos = float(y[idx["train"]].sum())
    pos_weight = torch.tensor((len(idx["train"]) - pos) / max(pos, 1.0), device=DEVICE) if imbalance == "class_weight" else None
    model = Net(arch, x.shape[1], HP["hidden"], HP["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])

    def loss_on(logits, part):
        return F.binary_cross_entropy_with_logits(logits[idx[part]], y[idx[part]], pos_weight=pos_weight)

    @torch.no_grad()
    def predict(part):
        model.eval()
        return torch.sigmoid(model(x, edges[part]))[idx[part]].cpu().numpy()

    best_ap, best_state, best_epoch, curve = -1.0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        loss = loss_on(model(x, edges["train"]), "train")
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x, edges["val"])
            val_loss = float(loss_on(val_logits, "val"))
            val_score = torch.sigmoid(val_logits)[idx["val"]].cpu().numpy()
            train_logits = val_logits if edges["train"] is edges["val"] else model(x, edges["train"])
            train_score = torch.sigmoid(train_logits)[idx["train"]].cpu().numpy()
        val_ap = _ap(g.y[split["val"]], val_score)
        curve.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss,
                      "train_pr_auc": _ap(g.y[split["train"]], train_score), "val_pr_auc": val_ap})
        if val_ap > best_ap:
            best_ap, best_epoch = val_ap, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= HP["patience"]:
            break

    model.load_state_dict(best_state)
    scores = {part: predict(part) for part in ("train", "val", "test")}
    save_curve(name, curve, curve_dir)

    from .baselines import _best_f1_threshold
    threshold = _best_f1_threshold(g.y[split["val"]], scores["val"])
    model_dir = Path(model_dir or MODELS_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "arch": arch, "setting": setting, "in_dim": x.shape[1],
         "hidden": HP["hidden"], "dropout": HP["dropout"], "scaler_mean": scaler.mean_,
         "scaler_scale": scaler.scale_, "threshold": threshold, "name": name},
        model_dir / f"{name}.pt",
    )
    return finish_run(
        g=g, dataset=dataset, split_name=split_name, split=split, model=model_tag, ftag=ftag, ntag=ntag,
        imbalance=imbalance, seed=seed, params={**HP, "setting": setting}, scores=scores,
        started=started, out_dir=out_dir, save_train=save_train,
        extra={"epochs_run": len(curve), "best_epoch": best_epoch},
    )


def load_checkpoint(path):
    """Rebuild a trained Net from models/<name>.pt. Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Net(ckpt["arch"], ckpt["in_dim"], ckpt["hidden"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def main() -> None:
    p = argparse.ArgumentParser(description="GCN / GraphSAGE runs")
    p.add_argument("dataset", choices=["elliptic", "amazon"])
    p.add_argument("--archs", nargs="+", default=list(ARCHS), choices=ARCHS)
    p.add_argument("--splits", nargs="+", default=None, choices=["temporal", "random"])
    p.add_argument("--settings", nargs="+", default=["transductive"], choices=["transductive", "inductive"])
    p.add_argument("--features", nargs="+", default=None, help="local, all (aggregated tags are for tabular models)")
    p.add_argument("--noise", nargs="+", default=["none"])
    p.add_argument("--imbalance", nargs="+", default=["class_weight"], choices=["none", "class_weight"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rings", action="store_true", help="train on the ring-injected graph (explanation study)")
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--save-train", action="store_true")
    p.add_argument("--show-test", action="store_true", help="final run only")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    if a.rings:
        splits_to_run = a.splits or (["temporal"] if a.dataset == "elliptic" else ["random"])
    else:
        splits_to_run = a.splits or (["temporal", "random"] if a.dataset == "elliptic" else ["random"])
    features = a.features or (["local", "all"] if a.dataset == "elliptic" else ["all"])

    for split_name, ftag, ntag, imb, arch, setting, seed in itertools.product(
        splits_to_run, features, a.noise, a.imbalance, a.archs, a.settings, a.seeds
    ):
        g, split, dtag = prepare_inputs(a.dataset, split_name, seed, rings=a.rings)
        base, agg = parse_feature_tag(ftag)
        kind, frac = parse_noise_tag(ntag)
        s = run_gnn(g, dtag, split_name, split, arch, setting, base, agg, kind, frac, imb, seed,
                    max_epochs=a.max_epochs, save_train=a.save_train, force=a.force)
        line = (f"{s['name']}: val PR-AUC {s['val_pr_auc']:.3f}, val F1 {s['val_f1']:.3f}, "
                f"best epoch {s['best_epoch']}/{s['epochs_run']}")
        if a.show_test:
            line += f", test PR-AUC {s['test_pr_auc']:.3f}, test F1 {s['test_f1_at_val_threshold']:.3f}"
        print(line, f"({s['seconds']}s)")


if __name__ == "__main__":
    main()
