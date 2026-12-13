<<<<<<< HEAD
"""Reads results/preds/*.csv.gz and builds every evaluation table + figure (O2, O3, O4, SOP-8.5).
  python src/make_tables.py --n_boot 1000
Bootstrap CIs are computed only for the MAIN runs (no noise + main imbalance) to keep it fast."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io_utils import evaluate_all, load_pred_file, threshold_for, is_clean, noise_info
from metrics import fraud_f1, pr_auc
from ayesha_config import PAIRS, REALISTIC_SPLIT, MAIN_IMBALANCE, GNN_MODELS, AGG_FEATURES

ROOT = Path(__file__).resolve().parents[1]
CFG = ["dataset", "model", "features", "noise", "imbalance"]


def ms(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def clean(r): return r if r.empty else r[r.noise.map(is_clean)]
def realistic(r):
    """Rows of the realistic split of each dataset (falls back to 'temporal' if the configured split is absent)."""
    keep = []
    for ds, g in (r.groupby("dataset") if len(r) else []):
        avail, want = set(g.split), REALISTIC_SPLIT.get(ds)
        sp = next((c for c in [want, "temporal", "inductive", "random"] if c in avail), None)
        if sp:
            keep.append(g[g.split == sp])
    return pd.concat(keep) if keep else r.iloc[0:0]
def main_imb(r): return r if r.empty else (r[r.imbalance == MAIN_IMBALANCE] if (r.imbalance == MAIN_IMBALANCE).any() else r)
def ci(g, lo, hi): return f"[{g[lo].mean():.3f}, {g[hi].mean():.3f}]" if g[lo].notna().any() else ""


def table_h1_gap(runs):
    rows = []
    for keys, g in clean(runs).groupby(CFG):
        cfg = dict(zip(CFG, keys))
        for first, second in PAIRS.items():
            a = g[g.split == first].set_index("seed"); b = g[g.split == second].set_index("seed")
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            for metric in ["f1", "pr_auc"]:
                gap = a.loc[common, metric] - b.loc[common, metric]
                fm, fs = ms(a.loc[common, metric]); sm, ss = ms(b.loc[common, metric]); gm, gs = ms(gap)
                lo, hi = ("f1_lo", "f1_hi") if metric == "f1" else ("ap_lo", "ap_hi")
                rows.append(dict(**cfg, metric=metric, first_split=first, second_split=second, n_seeds=len(common),
                                 first_mean=fm, first_std=fs, first_ci=ci(a.loc[common], lo, hi),
                                 second_mean=sm, second_std=ss, second_ci=ci(b.loc[common], lo, hi),
                                 gap_mean=gm, gap_std=gs, h1_supported=bool(gm > 0 and gm > max(fs, ss))))
    return pd.DataFrame(rows)


def table_compare(runs):
    base = realistic(clean(runs)); rows = []
    for keys, g in base.groupby(["dataset", "split", "model", "features", "imbalance"]):
        f, fs = ms(g.f1); p, ps = ms(g.pr_auc)
        rows.append(dict(zip(["dataset", "split", "model", "features", "imbalance"], keys), n_seeds=len(g),
                         f1_mean=f, f1_std=fs, f1_ci=ci(g, "f1_lo", "f1_hi"), pr_auc_mean=p, pr_auc_std=ps, rec_at_p90=g.rec_at_p90.mean()))
    comp = pd.DataFrame(rows); h2 = []
    for ds, c in (comp.groupby("dataset") if len(comp) else []):
        ref = c[(c.model == "rf") & c.features.isin(AGG_FEATURES)]
        gnn = c[c.model.isin(GNN_MODELS)]
        for _, r in ref.iterrows():
            for _, gr in gnn[gnn.imbalance == r.imbalance].iterrows():
                diff = gr.f1_mean - r.f1_mean; spread = max(gr.f1_std, r.f1_std)
                h2.append(dict(dataset=ds, imbalance=r.imbalance, gnn=gr.model, gnn_features=gr.features, reference=f"rf+{r.features}",
                               f1_diff_vs_reference=diff, seed_spread=spread, gnn_advantage=bool(diff > spread)))
    return comp, pd.DataFrame(h2)


def per_step(runs):
    r = main_imb(realistic(clean(runs)))
    r = r[r.dataset == "elliptic"]; out = []
    for _, x in r.iterrows():
        df = load_pred_file(x.path); te = df[df.subset == "test"]
        for step, g in te.groupby("time_step"):
            out.append(dict(model=f"{x.model}+{x.features}", seed=x.seed, time_step=int(step),
                            f1=fraud_f1(g.y_true.values, g.y_score.values, x.thr), n_fraud=int(g.y_true.sum())))
    if not out: return pd.DataFrame()
    return pd.DataFrame(out).groupby(["model", "time_step"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), n_fraud=("n_fraud", "mean")).reset_index()


def degree_bins(runs, degrees_dir):
    from metrics import per_group_f1
    rows = []
    for _, x in main_imb(realistic(clean(runs))).iterrows():
        dp = Path(degrees_dir) / f"{x.dataset}.csv"
        if not dp.exists(): continue
        te = load_pred_file(x.path); te = te[te.subset == "test"].merge(pd.read_csv(dp), on="node_id", how="left").dropna(subset=["degree"])
        if te.empty: continue
        te["bucket"] = pd.qcut(te.degree.rank(method="first"), 3, labels=["low", "mid", "high"])
        for _, b in per_group_f1(te, "bucket", x.thr).iterrows():
            rows.append(dict(dataset=x.dataset, model=f"{x.model}+{x.features}", seed=x.seed, bin=str(b.bucket), f1=b.f1, n=b.n))
    if not rows: return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["dataset", "model", "bin"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), n=("n", "mean")).reset_index()


def noise_table(runs):
    r = main_imb(realistic(runs)).copy()
    if r.empty: return pd.DataFrame()
    info = r.noise.map(noise_info); r["noise_type"] = info.map(lambda t: t[0]); r["level"] = info.map(lambda t: t[1])
    r["model"] = r.model + "+" + r.features
    return r.groupby(["dataset", "model", "noise_type", "level"], dropna=False).agg(
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), pr_auc_mean=("pr_auc", "mean"), n_seeds=("seed", "nunique")).reset_index()


def imbalance_table(runs):
    r = realistic(clean(runs))
    if r.empty: return pd.DataFrame()
    return r.groupby(["dataset", "model", "features", "imbalance"]).agg(
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std")).reset_index()


def aggregation_table(runs):
    r = main_imb(realistic(clean(runs)))
    if r.empty: return pd.DataFrame()
    out = r.groupby(["dataset", "model", "features"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), pr_auc_mean=("pr_auc", "mean")).reset_index()
    out["uses_neighbour_aggregation"] = out.features.isin(AGG_FEATURES)
    return out


def overfit_table(runs):
    """Train vs val vs test score (needs files saved with --save-train). SOP-8.5."""
    rows = []
    if not runs.has_train.any():
        return pd.DataFrame()          # files were saved without train rows (no --save-train)
    for _, x in main_imb(realistic(clean(runs[runs.has_train]))).iterrows():
        df = load_pred_file(x.path); rec = dict(dataset=x.dataset, model=f"{x.model}+{x.features}", seed=x.seed)
        for sub in ["train", "val", "test"]:
            d = df[df.subset == sub]
            if len(d) and d.y_true.sum() > 0:
                rec[f"{sub}_f1"] = fraud_f1(d.y_true.values, d.y_score.values, x.thr); rec[f"{sub}_pr_auc"] = pr_auc(d.y_true.values, d.y_score.values)
        rows.append(rec)
    if not rows: return pd.DataFrame()
    t = pd.DataFrame(rows).groupby(["dataset", "model"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    t["train_minus_val_f1"] = t.train_f1 - t.val_f1
    return t


def plot_per_step(ps, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, g in ps.groupby("model"):
        ax.errorbar(g.time_step, g.f1_mean, yerr=g.f1_std.fillna(0), marker="o", capsize=2, label=m)
    ax.axvline(43, color="red", ls="--", label="dark-market shutdown (~step 43)")
    ax.set_xlabel("time step"); ax.set_ylabel("fraud-class F1"); ax.legend(fontsize=7); ax.set_title("Elliptic: F1 per test time step")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_noise(nz, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, kind in zip(axes[:2], ["removal", "addition"]):
        for m, g in nz.groupby("model"):
            sub = pd.concat([g[g.noise_type == "none"].assign(level=0), g[g.noise_type == kind]]).sort_values("level")
            if len(sub) > 1:
                ax.errorbar(sub.level, sub.f1_mean, yerr=sub.f1_std.fillna(0), marker="o", capsize=2, label=m)
        ax.set_title(f"Random edge {kind}"); ax.set_xlabel("% of edges"); ax.set_ylabel("fraud-class F1"); ax.legend(fontsize=6)
    sh = nz[nz.noise_type.isin(["none", "shuffled"])]
    if not sh.empty:
        p = sh.pivot_table(index="model", columns="noise_type", values="f1_mean")
        p.plot.bar(ax=axes[2], rot=60); axes[2].set_title("Real vs shuffled edges"); axes[2].set_ylabel("F1")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n_boot", type=int, default=200)
    a = ap.parse_args()
    preds, tabs, figs = ROOT / "results/preds", ROOT / "results/tables", ROOT / "results/figures"
    tabs.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    runs = evaluate_all(preds, a.n_boot)
    if runs.empty:
        raise SystemExit("No prediction files found in results/preds/ (expected *.csv.gz).")
    if not runs.noise.map(is_clean).any():
        print("WARNING: no file has a 'no noise' token. Edit NO_NOISE in src/ayesha_config.py. Tokens found:", sorted(runs.noise.unique()))
    if not (runs.imbalance == MAIN_IMBALANCE).any():
        print(f"NOTE: MAIN_IMBALANCE='{MAIN_IMBALANCE}' not found; using all imbalance settings. Found:", sorted(runs.imbalance.unique()))
    bad = runs[runs.f1_matches_json.eq(False)]
    print(f"Cross-check with Zainab's json: {int(runs.f1_matches_json.eq(True).sum())} files match, {len(bad)} differ")
    if len(bad):
        print(bad[["path", "f1", "json_test_f1"]].head().to_string())
    runs.to_csv(tabs / "all_runs.csv", index=False)
    out = {"h1_gap": table_h1_gap(runs)}
    out["model_comparison"], out["h2_check"] = table_compare(runs)
    out["per_step_f1"] = per_step(runs); out["degree_bins"] = degree_bins(runs, ROOT / "results/degrees")
    out["noise"] = noise_table(runs); out["imbalance"] = imbalance_table(runs)
    out["aggregation_ablation"] = aggregation_table(runs); out["overfitting"] = overfit_table(runs)
    for name, df in out.items():
        if len(df): df.to_csv(tabs / f"{name}.csv", index=False); print(f"saved {name}.csv ({len(df)} rows)")
        else: print(f"skipped {name} (no matching files yet)")
    if len(out["per_step_f1"]): plot_per_step(out["per_step_f1"], figs / "per_step_f1.png")
    if len(out["noise"]): plot_noise(out["noise"], figs / "noise.png")
=======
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
>>>>>>> 51ae5a7200a547f7f96e98f7eff25ab804013f21


if __name__ == "__main__":
    main()
