"""Shared helpers for the neural models (Keras MLP, PyG GNNs).

They write exactly the same prediction files as src/baselines.py, so Ayesha's
evaluation code does not care which model produced a file.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .baselines import _best_f1_threshold, _f1
from .data import PROCESSED_DIR, RESULTS_DIR, ROOT, GraphData, load_amazon, load_elliptic
from .rings import RingConfig, inject_rings
from .splits import load_split, random_split, temporal_split

MODELS_DIR = ROOT / "models"
CURVES_DIR = RESULTS_DIR / "curves"


def load_split_for(dataset: str, split_name: str, seed: int) -> dict:
    if split_name == "temporal":
        return load_split(RESULTS_DIR / "splits" / f"{dataset}_temporal.npz")
    return load_split(RESULTS_DIR / "splits" / f"{dataset}_random_seed{seed}.npz")


def load_dataset(dataset: str) -> GraphData:
    return load_elliptic() if dataset == "elliptic" else load_amazon()


def with_rings(g: GraphData, dataset: str, split_name: str, seed: int):
    """Rebuild the ring graph for this seed and give it a leak-free split.

    Ring features come from the original TRAIN nodes only (same rule as prepare.py).
    Elliptic: temporal split recomputed on the ring graph (ring nodes carry a time step).
    Amazon: original random split kept; every whole ring goes to one part at random.
    """
    cfg = RingConfig.from_json(ROOT / "configs" / f"rings_{dataset}.json")
    if dataset == "elliptic":
        if split_name != "temporal":
            raise ValueError("ring graph for Elliptic is used with the temporal split only")
        base = load_split_for(dataset, "temporal", seed)
        g_rings, rings = inject_rings(g, cfg, seed=seed, profile_idx=base["train"])
        return g_rings, temporal_split(g_rings)
    if split_name != "random":
        raise ValueError("ring graph for Amazon is used with the random split only")
    base = load_split_for(dataset, "random", seed)
    g_rings, rings = inject_rings(g, cfg, seed=seed, profile_idx=base["train"])
    rng = np.random.default_rng(seed + 12345)
    sizes = np.array([len(base["train"]), len(base["val"]), len(base["test"])], dtype=float)
    parts = {"train": [base["train"]], "val": [base["val"]], "test": [base["test"]]}
    for ring_nodes in rings.values():
        part = rng.choice(["train", "val", "test"], p=sizes / sizes.sum())
        parts[part].append(np.asarray(ring_nodes))
    return g_rings, {k: np.concatenate(v).astype(np.int64) for k, v in parts.items()}


def prepare_inputs(dataset: str, split_name: str, seed: int, rings: bool = False):
    """Return (graph, split, dataset tag used in file names)."""
    g = load_dataset(dataset)
    if rings:
        g, split = with_rings(g, dataset, split_name, seed)
        return g, split, f"{dataset}rings"
    return g, load_split_for(dataset, split_name, seed), dataset


def finish_run(
    *, g, dataset, split_name, split, model, ftag, ntag, imbalance, seed, params,
    scores: dict, started: float, out_dir=None, save_train=False, extra=None,
) -> dict:
    """Write <name>.csv.gz and <name>.json. `scores` maps part name -> y_score array."""
    from .baselines import run_name

    out_dir = Path(out_dir or RESULTS_DIR / "preds")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(dataset, split_name, model, ftag, ntag, imbalance, seed)
    y = g.y
    frames = []
    for part in ("train", "val", "test"):
        if part == "train" and not save_train:
            continue
        idx = np.asarray(split[part])
        frames.append(
            pd.DataFrame(
                {
                    "node_id": idx,
                    "split": part,
                    "time_step": g.time_step[idx] if g.time_step is not None else np.nan,
                    "y_true": y[idx],
                    "y_score": scores[part],
                }
            )
        )
    pd.concat(frames).to_csv(out_dir / f"{name}.csv.gz", index=False)

    val_y = y[split["val"]]
    threshold = _best_f1_threshold(val_y, scores["val"])
    summary = {
        "name": name, "dataset": dataset, "split": split_name, "model": model,
        "features": ftag, "noise": ntag, "imbalance": imbalance, "seed": seed,
        "params": params,
        "val_pr_auc": float(average_precision_score(val_y, scores["val"])),
        "val_threshold": threshold,
        "val_f1": _f1(val_y, scores["val"], threshold),
        "test_pr_auc": float(average_precision_score(y[split["test"]], scores["test"])),
        "test_f1_at_val_threshold": _f1(y[split["test"]], scores["test"], threshold),
        "seconds": round(time.time() - started, 1),
    }
    summary.update(extra or {})
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    return summary


def already_done(name: str, out_dir=None) -> dict | None:
    out_dir = Path(out_dir or RESULTS_DIR / "preds")
    j, c = out_dir / f"{name}.json", out_dir / f"{name}.csv.gz"
    return json.loads(j.read_text()) if j.exists() and c.exists() else None


def save_curve(name: str, rows: list, curve_dir=None) -> None:
    curve_dir = Path(curve_dir or CURVES_DIR)
    curve_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(curve_dir / f"{name}.csv", index=False)
