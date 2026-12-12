"""Reads results/preds/*.csv and builds every evaluation table + figure (O2, O3, O4, SOP-8.5).
Run:  python src/make_tables.py            (add --n_boot 1000 for the final run)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io_utils import evaluate_all, list_runs, load_pred_file, threshold_from_val
from metrics import fraud_f1

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {"random": "temporal", "transductive": "inductive"}   # (first, second) split
TEST_SPLIT = {"elliptic": "temporal", "amazon": "inductive"}   # the realistic split per dataset


def ms(x):
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def table_h1_gap(runs):
    base = runs[runs.tag == "base"]
    rows = []
    for (ds, model), g in base.groupby(["dataset", "model"]):
        for first, second in PAIRS.items():
            a = g[g.split == first].set_index("seed")
            b = g[g.split == second].set_index("seed")
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            for metric in ["f1", "pr_auc"]:
                gap = a.loc[common, metric] - b.loc[common, metric]
                fm, fs = ms(a.loc[common, metric]); sm, ss = ms(b.loc[common, metric])
                gm, gs = ms(gap)
                lo, hi = ("f1_lo", "f1_hi") if metric == "f1" else ("ap_lo", "ap_hi")
                rows.append(dict(dataset=ds, model=model, metric=metric,
                                 first_split=first, second_split=second, n_seeds=len(common),
                                 first_mean=fm, first_std=fs, first_ci=f"[{a.loc[common, lo].mean():.3f}, {a.loc[common, hi].mean():.3f}]",
                                 second_mean=sm, second_std=ss, second_ci=f"[{b.loc[common, lo].mean():.3f}, {b.loc[common, hi].mean():.3f}]",
                                 gap_mean=gm, gap_std=gs,
                                 h1_supported=bool(gm > 0 and gm > max(fs, ss))))
    return pd.DataFrame(rows)


def table_compare(runs):
    """Main model comparison on the realistic split + H2 check (GNN vs RF+aggregated)."""
    rows = []
    base = runs[runs.tag == "base"]
    for ds, split in TEST_SPLIT.items():
        g = base[(base.dataset == ds) & (base.split == split)]
        for model, gm in g.groupby("model"):
            f, fs = ms(gm.f1); p, ps = ms(gm.pr_auc)
            rows.append(dict(dataset=ds, split=split, model=model, n_seeds=len(gm),
                             f1_mean=f, f1_std=fs, f1_ci=f"[{gm.f1_lo.mean():.3f}, {gm.f1_hi.mean():.3f}]",
                             pr_auc_mean=p, pr_auc_std=ps, rec_at_p90=gm.rec_at_p90.mean()))
    comp = pd.DataFrame(rows)
    h2 = []
    for ds in comp.dataset.unique() if len(comp) else []:
        c = comp[comp.dataset == ds].set_index("model")
        if "rf_agg" not in c.index:
            continue
        for gnn in ["gcn", "sage"]:
            if gnn in c.index:
                diff = c.loc[gnn, "f1_mean"] - c.loc["rf_agg", "f1_mean"]
                spread = max(c.loc[gnn, "f1_std"], c.loc["rf_agg", "f1_std"])
                h2.append(dict(dataset=ds, gnn=gnn, f1_diff_vs_rf_agg=diff, seed_spread=spread,
                               gnn_advantage=bool(diff > spread)))
    return comp, pd.DataFrame(h2)


def per_step(preds_dir):
    frames = []
    for p, meta in list_runs(preds_dir):
        if meta["dataset"] == "elliptic" and meta["split"] == "temporal" and meta["tag"] == "base":
            df = load_pred_file(p); thr = threshold_from_val(df)
            te = df[df.subset == "test"]
            for step, g in te.groupby("time_step"):
                frames.append(dict(model=meta["model"], seed=meta["seed"], time_step=int(step),
                                   f1=fraud_f1(g.y_true.values, g.y_score.values, thr), n_fraud=int(g.y_true.sum())))
    if not frames:
        return pd.DataFrame()
    d = pd.DataFrame(frames)
    return d.groupby(["model", "time_step"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                                                 n_fraud=("n_fraud", "mean")).reset_index()


def degree_bins(preds_dir, degrees_dir):
    rows = []
    for p, meta in list_runs(preds_dir):
        if meta["tag"] != "base" or meta["split"] != TEST_SPLIT.get(meta["dataset"]):
            continue
        dp = Path(degrees_dir) / f"{meta['dataset']}.csv"
        if not dp.exists():
            continue
        df = load_pred_file(p); thr = threshold_from_val(df)
        te = df[df.subset == "test"].merge(pd.read_csv(dp), on="node_id", how="left").dropna(subset=["degree"])
        if te.empty:
            continue
        q1, q2 = te.degree.quantile([1 / 3, 2 / 3])
        te["bin"] = np.where(te.degree <= q1, "low", np.where(te.degree <= q2, "mid", "high"))
        for b, g in te.groupby("bin"):
            rows.append(dict(dataset=meta["dataset"], model=meta["model"], seed=meta["seed"], bin=b,
                             f1=fraud_f1(g.y_true.values, g.y_score.values, thr), n=len(g)))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["dataset", "model", "bin"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), n=("n", "mean")).reset_index()


def noise_table(runs):
    r = runs[runs.dataset == "elliptic"]
    r = r[(r.split == "temporal")]
    def parse(tag):
        if tag == "base": return ("none", 0)
        if tag == "shuf": return ("shuffled", 100)
        if tag.startswith("rm"): return ("removal", int(tag[2:]))
        if tag.startswith("add"): return ("addition", int(tag[3:]))
        return (None, None)
    r = r.assign(noise=r.tag.map(lambda t: parse(t)[0]), level=r.tag.map(lambda t: parse(t)[1])).dropna(subset=["noise"])
    r = r[r.noise.isin(["none", "removal", "addition", "shuffled"])]
    if r.empty:
        return pd.DataFrame()
    return r.groupby(["model", "noise", "level"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                                                      pr_auc_mean=("pr_auc", "mean")).reset_index()


def imbalance_table(runs):
    r = runs[runs.tag.isin(["base", "cw", "rs"]) & (runs.dataset == "elliptic") & (runs.split == "temporal")]
    if r.empty:
        return pd.DataFrame()
    r = r.assign(strategy=r.tag.map({"base": "default", "cw": "class_weight", "rs": "resampling"}))
    return r.groupby(["model", "strategy"]).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                                                pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std")).reset_index()


def aggregation_ablation(runs):
    """Neighbourhood aggregation on/off: rf vs rf_agg (and logreg vs logreg_agg if present), realistic split."""
    rows = []
    base = runs[runs.tag == "base"]
    for ds, split in TEST_SPLIT.items():
        g = base[(base.dataset == ds) & (base.split == split)]
        for plain, agg in [("rf", "rf_agg"), ("logreg", "logreg_agg")]:
            a, b = g[g.model == plain], g[g.model == agg]
            if len(a) and len(b):
                rows.append(dict(dataset=ds, split=split, model_family=plain, f1_without_agg=a.f1.mean(), f1_with_agg=b.f1.mean(),
                                 f1_std_without=a.f1.std(), f1_std_with=b.f1.std(), gain=b.f1.mean() - a.f1.mean(),
                                 pr_auc_without=a.pr_auc.mean(), pr_auc_with=b.pr_auc.mean()))
    return pd.DataFrame(rows)


def plot_per_step(ps, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, g in ps.groupby("model"):
        ax.errorbar(g.time_step, g.f1_mean, yerr=g.f1_std.fillna(0), marker="o", capsize=2, label=m)
    ax.axvline(43, color="red", ls="--", label="dark-market shutdown (~step 43)")
    ax.set_xlabel("time step"); ax.set_ylabel("fraud-class F1"); ax.legend(fontsize=7); ax.set_title("Elliptic: F1 per test time step")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_noise(nz, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kind in zip(axes, ["removal", "addition"]):
        for m, g in nz.groupby("model"):
            base = nz[(nz.model == m) & (nz.noise == "none")]
            sub = pd.concat([base.assign(level=0), g[g.noise == kind]]).sort_values("level")
            if len(sub) > 1:
                ax.errorbar(sub.level, sub.f1_mean, yerr=sub.f1_std.fillna(0), marker="o", capsize=2, label=m)
        ax.set_title(f"Random edge {kind}"); ax.set_xlabel("% of edges"); ax.set_ylabel("fraud-class F1"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_overfit(logs_dir, out):
    files = sorted(Path(logs_dir).glob("*.csv"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in files:
        d = pd.read_csv(f)
        if {"epoch", "train_loss", "val_loss"} <= set(d.columns):
            ax.plot(d.epoch, d.train_loss, label=f"{f.stem} train")
            ax.plot(d.epoch, d.val_loss, ls="--", label=f"{f.stem} val")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(fontsize=6); ax.set_title("Training vs validation (overfitting check)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=500)
    a = ap.parse_args()
    preds, tabs, figs = ROOT / "results/preds", ROOT / "results/tables", ROOT / "results/figures"
    tabs.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    runs = evaluate_all(preds, a.n_boot)
    if runs.empty:
        raise SystemExit("No prediction files found in results/preds/. Ask Zainab for the CSVs.")
    runs.to_csv(tabs / "all_runs.csv", index=False)
    out = {"h1_gap": table_h1_gap(runs)}
    out["model_comparison"], out["h2_check"] = table_compare(runs)
    out["per_step_f1"] = per_step(preds)
    out["degree_bins"] = degree_bins(preds, ROOT / "results/degrees")
    out["noise"] = noise_table(runs)
    out["imbalance"] = imbalance_table(runs)
    out["aggregation_ablation"] = aggregation_ablation(runs)
    for name, df in out.items():
        if len(df):
            df.to_csv(tabs / f"{name}.csv", index=False); print(f"saved {name}.csv ({len(df)} rows)")
        else:
            print(f"skipped {name} (no matching files yet)")
    if len(out["per_step_f1"]): plot_per_step(out["per_step_f1"], figs / "per_step_f1.png")
    if len(out["noise"]): plot_noise(out["noise"], figs / "noise.png")
    plot_overfit(ROOT / "results/logs", figs / "overfitting.png")


if __name__ == "__main__":
    main()
