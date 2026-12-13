"""Collect every run in results/preds/*.json into summary tables (mean and std over seeds).

    python -m src.make_tables            # validation numbers only (safe while developing)
    python -m src.make_tables --test     # adds test numbers: use ONLY for the final report (SOP-8.2)

Writes results/tables/summary.csv, summary.md and gap_random_vs_temporal.csv (H1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import RESULTS_DIR

KEYS = ["dataset", "split", "model", "features", "noise", "imbalance"]


def load_runs(preds_dir) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in Path(preds_dir).glob("*.json")]
    if not rows:
        raise SystemExit(f"No .json run files in {preds_dir}")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, with_test: bool) -> pd.DataFrame:
    cols = {"val_pr_auc": "val_pr_auc", "val_f1": "val_f1"}
    if with_test:
        cols.update({"test_pr_auc": "test_pr_auc", "test_f1_at_val_threshold": "test_f1"})
    g = df.groupby(KEYS)
    out = g.size().rename("n_seeds").to_frame()
    for src, dst in cols.items():
        out[f"{dst}_mean"] = g[src].mean()
        out[f"{dst}_std"] = g[src].std(ddof=1)
    return out.reset_index().sort_values(KEYS).round(4)


def gap_table(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """H1: random minus temporal for the same dataset/model/features/noise/imbalance."""
    keep = [k for k in KEYS if k != "split"]
    wide = summary.pivot_table(index=keep, columns="split", values=f"{metric}_mean")
    if not {"random", "temporal"} <= set(wide.columns):
        return pd.DataFrame()
    wide["gap_random_minus_temporal"] = wide["random"] - wide["temporal"]
    return wide.reset_index().round(4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="include test numbers (final report only)")
    ap.add_argument("--preds", default=str(RESULTS_DIR / "preds"))
    a = ap.parse_args()

    summary = summarise(load_runs(a.preds), a.test)
    out = RESULTS_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    try:
        (out / "summary.md").write_text(summary.to_markdown(index=False))
    except ImportError:  # tabulate not installed
        (out / "summary.md").write_text(summary.to_string(index=False))
    metric = "test_f1" if a.test else "val_f1"
    gap = gap_table(summary, metric)
    if len(gap):
        gap.to_csv(out / "gap_random_vs_temporal.csv", index=False)
        print(f"\nH1 gap ({metric}, random minus temporal)\n", gap.to_string(index=False))
    print(summary.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
