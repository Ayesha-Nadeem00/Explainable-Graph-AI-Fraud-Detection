"""Keras MLP on tabular (optionally neighbour-aggregated) features.

    python -m src.mlp elliptic --splits temporal random --features local localagg all --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .baselines import IMBALANCE, apply_imbalance, run_name
from .features import build_feature_matrix, feature_tag, parse_feature_tag
from .noise import corrupt_edges, noise_tag, parse_noise_tag
from .preprocess import apply_scaler, fit_scaler
from .runio import (
    MODELS_DIR, already_done, finish_run, load_dataset, load_split_for, prepare_inputs, save_curve,
)

GRID = {"units": [64, 128], "dropout": [0.2, 0.4]}


def build_mlp(in_dim: int, units: int, dropout: float, lr: float = 1e-3):
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.layers.Input((in_dim,)),
            keras.layers.Dense(units, activation="relu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(units // 2, activation="relu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def _fit(X_tr, y_tr, X_va, y_va, units, dropout, class_weight, seed, max_epochs, batch_size=512):
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    model = build_mlp(X_tr.shape[1], units, dropout)
    stop = keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=10, restore_best_weights=True
    )
    history = model.fit(
        X_tr, y_tr.astype("float32"),
        validation_data=(X_va, y_va.astype("float32")),
        epochs=max_epochs, batch_size=batch_size, class_weight=class_weight,
        callbacks=[stop], verbose=0,
    )
    return model, history.history


def run_mlp(
    g, dataset, split_name, split, base, aggregate, noise_kind, noise_frac, imbalance, seed,
    tune=True, max_epochs=100, out_dir=None, model_dir=None, curve_dir=None,
    save_train=False, force=False,
) -> dict:
    ftag, ntag = feature_tag(base, aggregate), noise_tag(noise_kind, noise_frac)
    name = run_name(dataset, split_name, "mlp", ftag, ntag, imbalance, seed)
    if not force and (done := already_done(name, out_dir)):
        return done

    started = time.time()
    noisy = corrupt_edges(g, noise_kind, noise_frac, seed)
    X, _ = build_feature_matrix(noisy, base=base, aggregate=aggregate)
    scaler = fit_scaler(X, split["train"])
    X = apply_scaler(scaler, X).astype("float32")
    y = g.y

    X_tr, y_tr = apply_imbalance(X[split["train"]], y[split["train"]], imbalance, seed)
    X_va, y_va = X[split["val"]], y[split["val"]]
    class_weight = None
    if imbalance == "class_weight":
        n, pos = len(y_tr), max(int(y_tr.sum()), 1)
        class_weight = {0: n / (2 * (n - pos)), 1: n / (2 * pos)}

    best = None
    configs = [{"units": u, "dropout": d} for u, d in itertools.product(*GRID.values())] if tune \
        else [{"units": 64, "dropout": 0.2}]
    for cfg in configs:
        model, hist = _fit(X_tr, y_tr, X_va, y_va, cfg["units"], cfg["dropout"], class_weight, seed, max_epochs)
        ap = float(average_precision_score(y_va, model.predict(X_va, verbose=0).ravel()))
        if best is None or ap > best[0]:
            best = (ap, cfg, model, hist)
    _, params, model, hist = best

    scores = {
        part: model.predict(X[np.asarray(split[part])], verbose=0).ravel()
        for part in ("train", "val", "test")
    }
    val_curve = np.array(hist["val_pr_auc"])
    best_epoch = int(val_curve.argmax()) + 1
    save_curve(name, [
        {"epoch": i + 1, "train_loss": hist["loss"][i], "val_loss": hist["val_loss"][i],
         "train_pr_auc": hist["pr_auc"][i], "val_pr_auc": hist["val_pr_auc"][i]}
        for i in range(len(val_curve))
    ], curve_dir)
    model_dir = Path(model_dir or MODELS_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / f"{name}.keras")
    return finish_run(
        g=g, dataset=dataset, split_name=split_name, split=split, model="mlp", ftag=ftag, ntag=ntag,
        imbalance=imbalance, seed=seed, params=params, scores=scores, started=started,
        out_dir=out_dir, save_train=save_train,
        extra={"epochs_run": int(len(val_curve)), "best_epoch": best_epoch},
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Keras MLP runs")
    p.add_argument("dataset", choices=["elliptic", "amazon"])
    p.add_argument("--splits", nargs="+", default=None, choices=["temporal", "random"])
    p.add_argument("--features", nargs="+", default=None, help="local, localagg, all, allagg")
    p.add_argument("--noise", nargs="+", default=["none"])
    p.add_argument("--imbalance", nargs="+", default=["class_weight"], choices=IMBALANCE)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--no-tune", action="store_true", help="skip the small units/dropout grid")
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--save-train", action="store_true")
    p.add_argument("--show-test", action="store_true", help="final run only")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    splits_to_run = a.splits or (["temporal", "random"] if a.dataset == "elliptic" else ["random"])
    features = a.features or (["local", "localagg", "all"] if a.dataset == "elliptic" else ["all", "allagg"])
    g = load_dataset(a.dataset)
    for split_name, ftag, ntag, imb, seed in itertools.product(
        splits_to_run, features, a.noise, a.imbalance, a.seeds
    ):
        base, agg = parse_feature_tag(ftag)
        kind, frac = parse_noise_tag(ntag)
        s = run_mlp(g, a.dataset, split_name, load_split_for(a.dataset, split_name, seed), base, agg,
                    kind, frac, imb, seed, tune=not a.no_tune, max_epochs=a.max_epochs,
                    save_train=a.save_train, force=a.force)
        line = (f"{s['name']}: val PR-AUC {s['val_pr_auc']:.3f}, val F1 {s['val_f1']:.3f}, "
                f"best epoch {s['best_epoch']}/{s['epochs_run']}")
        if a.show_test:
            line += f", test PR-AUC {s['test_pr_auc']:.3f}, test F1 {s['test_f1_at_val_threshold']:.3f}"
        print(line, f"({s['seconds']}s)")


if __name__ == "__main__":
    main()
