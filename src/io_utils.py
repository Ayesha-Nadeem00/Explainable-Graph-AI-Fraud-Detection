"""Reads Zainab's prediction files and turns them into metric rows.

FILE CONTRACT (agreed with Zainab):
  results/preds/{dataset}_{model}_{split}[__{tag}]_seed{s}.csv
  columns: node_id, time_step, y_true, y_score, subset   (subset in train|val|test)
  dataset : elliptic | amazon
  model   : majority | logreg | rf | rf_agg | mlp | gcn | sage
  split   : random | temporal (elliptic)   transductive | inductive (amazon)
  tag     : omitted = default run; cw / rs = class-weight / resampling;
            rm5 rm10 rm20 = random edge removal %; add5 add10 add20 = edge addition %;
            shuf = shuffled edges
  Only LABELLED nodes (y_true in {0,1}) are saved.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import best_threshold, fraud_f1, pr_auc, recall_at_precision, bootstrap_ci

PRED_RE = re.compile(
    r"^(?P<ds>[a-z0-9]+)_(?P<model>.+?)_(?P<split>random|temporal|transductive|inductive)"
    r"(?:__(?P<tag>[a-z0-9]+))?_seed(?P<seed>\d+)\.csv$")
REQUIRED = ["node_id", "time_step", "y_true", "y_score", "subset"]


def parse_name(name: str):
    m = PRED_RE.match(name)
    if not m:
        return None
    return dict(dataset=m["ds"], model=m["model"], split=m["split"],
                tag=m["tag"] or "base", seed=int(m["seed"]))


def load_pred_file(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {missing}")
    df = df[df["y_true"].isin([0, 1])].copy()
    df["y_true"] = df["y_true"].astype(int)
    return df


def threshold_from_val(df: pd.DataFrame) -> float:
    val = df[df["subset"] == "val"]
    if len(val) == 0 or val["y_true"].sum() == 0:
        return 0.5
    return best_threshold(val["y_true"].values, val["y_score"].values)


def evaluate_df(df: pd.DataFrame, n_boot: int = 500) -> dict:
    thr = threshold_from_val(df)
    te = df[df["subset"] == "test"]
    y, s = te["y_true"].values, te["y_score"].values
    f1_lo, f1_hi = bootstrap_ci(y, s, thr, fraud_f1, n=n_boot)
    ap_lo, ap_hi = bootstrap_ci(y, s, thr, pr_auc, n=n_boot)
    return dict(thr=thr, n_test=len(te), n_fraud=int(y.sum()),
                f1=fraud_f1(y, s, thr), pr_auc=pr_auc(y, s),
                rec_at_p90=recall_at_precision(y, s, 0.9),
                f1_lo=f1_lo, f1_hi=f1_hi, ap_lo=ap_lo, ap_hi=ap_hi)


def list_runs(preds_dir):
    for p in sorted(Path(preds_dir).glob("*.csv")):
        meta = parse_name(p.name)
        if meta:
            yield p, meta


def evaluate_all(preds_dir, n_boot: int = 500) -> pd.DataFrame:
    rows = []
    for p, meta in list_runs(preds_dir):
        rows.append({**meta, **evaluate_df(load_pred_file(p), n_boot)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A1 addition
def table_from_preds(dataset: str, preds_dir=None, out_dir=None, n_boot: int = 500) -> pd.DataFrame:
    """Reads results/preds/{dataset}_*.csv, picks the threshold on VAL, evaluates on TEST,
    writes results/tables/{dataset}_per_run.csv and {dataset}_summary.csv (mean +- std over seeds)."""
    from metrics import summarize_seeds
    root = Path(__file__).resolve().parents[1]
    preds_dir = Path(preds_dir or root / "results/preds"); out_dir = Path(out_dir or root / "results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{**meta, **evaluate_df(load_pred_file(p), n_boot)}
            for p, meta in list_runs(preds_dir) if meta["dataset"] == dataset]
    if not rows:
        raise FileNotFoundError(f"No prediction files for dataset '{dataset}' in {preds_dir}")
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_dir / f"{dataset}_per_run.csv", index=False)
    summary = summarize_seeds(per_run, by=("model", "split", "tag"), cols=("f1", "pr_auc"))
    summary.to_csv(out_dir / f"{dataset}_summary.csv", index=False)
    return summary
