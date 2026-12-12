"""Tabular baselines: majority, logistic regression, random forest.

    python -m src.baselines elliptic --models lr rf --splits temporal random

Writes one predictions file per run to results/preds/ (see run_one).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import ParameterGrid
from sklearn.utils import resample

from .data import RESULTS_DIR, GraphData, load_amazon, load_elliptic
from .features import build_feature_matrix, feature_tag, parse_feature_tag
from .noise import corrupt_edges, noise_tag, parse_noise_tag
from .preprocess import apply_scaler, fit_scaler
from .splits import load_split

MODELS = ("majority", "lr", "rf")
IMBALANCE = ("none", "class_weight", "oversample", "undersample")
PARAM_GRIDS = {
    "majority": {},
    "lr": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "rf": {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5]},
}


def make_model(name: str, params: dict, seed: int, class_weight):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "lr":
        return LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=seed, **params)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, n_jobs=-1, class_weight=class_weight, random_state=seed, **params
        )
    raise ValueError(f"model must be one of {MODELS}")


def apply_imbalance(X: np.ndarray, y: np.ndarray, strategy: str, seed: int):
    """Resample training rows only. class_weight is handled by the model itself."""
    if strategy not in IMBALANCE:
        raise ValueError(f"imbalance must be one of {IMBALANCE}")
    if strategy in ("none", "class_weight"):
        return X, y

    minority = np.flatnonzero(y == 1)
    majority = np.flatnonzero(y == 0)
    if strategy == "oversample":
        minority = resample(minority, replace=True, n_samples=len(majority), random_state=seed)
    else:
        majority = resample(majority, replace=False, n_samples=len(minority), random_state=seed)
    rows = np.random.default_rng(seed).permutation(np.concatenate([minority, majority]))
    return X[rows], y[rows]


def tune(name: str, X_train, y_train, X_val, y_val, seed: int, class_weight):
    """Pick the parameters with the best validation PR-AUC. Training data only is fitted.

    GridSearchCV is avoided on purpose: its default refit would also use the
    validation rows, and shuffled k-fold would mix time steps.
    """
    best_params, best_score = {}, -1.0
    for params in ParameterGrid(PARAM_GRIDS[name]) or [{}]:
        model = make_model(name, params, seed, class_weight).fit(X_train, y_train)
        score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        if score > best_score:
            best_params, best_score = dict(params), float(score)
    return best_params, best_score


def _best_f1_threshold(y, score) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def _f1(y, score, threshold) -> float:
    pred = score >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    denom = 2 * tp + int(((pred == 1) & (y == 0)).sum()) + int(((pred == 0) & (y == 1)).sum())
    return 2 * tp / denom if denom else 0.0


def run_name(dataset, split_name, model, ftag, ntag, imbalance, seed) -> str:
    return f"{dataset}_{split_name}_{model}_{ftag}_{ntag}_{imbalance}_seed{seed}"


def run_one(
    g: GraphData,
    dataset: str,
    split_name: str,
    split: dict,
    model: str,
    base: str,
    aggregate: bool,
    noise_kind: str,
    noise_frac: float,
    imbalance: str,
    seed: int,
    out_dir=None,
    save_train: bool = False,
    force: bool = False,
) -> dict:
    """Train one baseline and save its predictions.

    Files: <out_dir>/<name>.csv.gz with node_id, split, time_step, y_true, y_score
    (val and test rows, plus train rows when save_train), and <name>.json with the
    chosen parameters and summary numbers. Threshold and parameters come from the
    validation rows only.
    """
    out_dir = Path(out_dir or RESULTS_DIR / "preds")
    out_dir.mkdir(parents=True, exist_ok=True)
    ftag = feature_tag(base, aggregate)
    ntag = noise_tag(noise_kind, noise_frac)
    name = run_name(dataset, split_name, model, ftag, ntag, imbalance, seed)
    csv_path, json_path = out_dir / f"{name}.csv.gz", out_dir / f"{name}.json"
    if json_path.exists() and csv_path.exists() and not force:
        return json.loads(json_path.read_text())

    started = time.time()
    noisy = corrupt_edges(g, noise_kind, noise_frac, seed)
    X, _ = build_feature_matrix(noisy, base=base, aggregate=aggregate)
    X = apply_scaler(fit_scaler(X, split["train"]), X)

    y = g.y
    X_train, y_train = apply_imbalance(X[split["train"]], y[split["train"]], imbalance, seed)
    class_weight = "balanced" if imbalance == "class_weight" else None
    params, val_ap = tune(model, X_train, y_train, X[split["val"]], y[split["val"]], seed, class_weight)
    fitted = make_model(model, params, seed, class_weight).fit(X_train, y_train)

    parts = ["train", "val", "test"] if save_train else ["val", "test"]
    frames, scores = [], {}
    for part in parts:
        idx = np.asarray(split[part])
        score = fitted.predict_proba(X[idx])[:, 1]
        scores[part] = score
        frames.append(
            pd.DataFrame(
                {
                    "node_id": idx,
                    "split": part,
                    "time_step": g.time_step[idx] if g.time_step is not None else np.nan,
                    "y_true": y[idx],
                    "y_score": score,
                }
            )
        )
    pd.concat(frames).to_csv(csv_path, index=False)

    # the majority baseline predicts the majority class, so its threshold is not tuned
    threshold = 0.5 if model == "majority" else _best_f1_threshold(y[split["val"]], scores["val"])
    summary = {
        "name": name,
        "dataset": dataset,
        "split": split_name,
        "model": model,
        "features": ftag,
        "noise": ntag,
        "imbalance": imbalance,
        "seed": seed,
        "params": params,
        "train_rows_after_imbalance": int(len(y_train)),
        "val_pr_auc": val_ap,
        "val_threshold": threshold,
        "val_f1": _f1(y[split["val"]], scores["val"], threshold),
        "test_pr_auc": float(average_precision_score(y[split["test"]], scores["test"])),
        "test_f1_at_val_threshold": _f1(y[split["test"]], scores["test"], threshold),
        "seconds": round(time.time() - started, 1),
    }
    json_path.write_text(json.dumps(summary, indent=2))
    return summary


def _load_split_for(dataset: str, split_name: str, seed: int) -> dict:
    if split_name == "temporal":
        return load_split(RESULTS_DIR / "splits" / f"{dataset}_temporal.npz")
    return load_split(RESULTS_DIR / "splits" / f"{dataset}_random_seed{seed}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tabular baselines")
    parser.add_argument("dataset", choices=["elliptic", "amazon"])
    parser.add_argument("--models", nargs="+", default=["majority", "lr", "rf"], choices=MODELS)
    parser.add_argument("--splits", nargs="+", default=None, choices=["temporal", "random"])
    parser.add_argument("--features", nargs="+", default=None, help="local, localagg, all, allagg")
    parser.add_argument("--noise", nargs="+", default=["none"], help="none, remove10, add5, shuffle100 ...")
    parser.add_argument("--imbalance", nargs="+", default=["class_weight"], choices=IMBALANCE)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--save-train", action="store_true")
    parser.add_argument("--show-test", action="store_true", help="print test numbers too (final run only)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    splits_to_run = args.splits or (["temporal", "random"] if args.dataset == "elliptic" else ["random"])
    features = args.features or (["local", "localagg", "all"] if args.dataset == "elliptic" else ["all", "allagg"])
    g = load_elliptic() if args.dataset == "elliptic" else load_amazon()

    rows = []
    for split_name, ftag, ntag, imbalance, model, seed in itertools.product(
        splits_to_run, features, args.noise, args.imbalance, args.models, args.seeds
    ):
        base, aggregate = parse_feature_tag(ftag)
        kind, frac = parse_noise_tag(ntag)
        split = _load_split_for(args.dataset, split_name, seed)
        summary = run_one(
            g, args.dataset, split_name, split, model, base, aggregate, kind, frac,
            imbalance, seed, save_train=args.save_train, force=args.force,
        )
        rows.append(summary)
        line = f"{summary['name']}: val PR-AUC {summary['val_pr_auc']:.3f}, val F1 {summary['val_f1']:.3f}"
        if args.show_test:
            line += f", test PR-AUC {summary['test_pr_auc']:.3f}, test F1 {summary['test_f1_at_val_threshold']:.3f}"
        print(line, f"({summary['seconds']}s)")

    table = pd.DataFrame(rows)
    keep = ["split", "model", "features", "noise", "imbalance", "seed", "params", "val_pr_auc", "val_f1"]
    if args.show_test:
        keep += ["test_pr_auc", "test_f1_at_val_threshold"]
    print(table[keep].to_string(index=False))


if __name__ == "__main__":
    main()
