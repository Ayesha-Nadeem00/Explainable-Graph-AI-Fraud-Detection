"""Evaluation metrics. Primary: fraud-class F1 and PR-AUC (accuracy is misleading
because only ~2-15% of nodes are fraud). Thresholds are chosen on VALIDATION only."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, average_precision_score, precision_recall_curve


def best_threshold(y_val, s_val) -> float:
    """Threshold that maximises fraud-class F1 on the validation set (SOP-8.1)."""
    p, r, t = precision_recall_curve(y_val, s_val)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(t[int(np.argmax(f1))])


def fraud_f1(y, s, thr) -> float:
    return float(f1_score(y, (np.asarray(s) >= thr).astype(int), pos_label=1, zero_division=0))


def pr_auc(y, s, thr=None) -> float:
    return float(average_precision_score(y, s))


def recall_at_precision(y, s, target=0.9) -> float:
    p, r, _ = precision_recall_curve(y, s)
    ok = p >= target
    return float(r[ok].max()) if ok.any() else 0.0


def bootstrap_ci(y, s, thr, metric, n=500, seed=0):
    """95% bootstrap CI of metric(y, s, thr)."""
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y))
        if y[b].sum() == 0:
            continue
        vals.append(metric(y[b], s[b], thr))
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def per_time_step_f1(df: pd.DataFrame, thr: float) -> pd.Series:
    """df needs columns time_step, y_true, y_score. Returns F1 per time step."""
    out = {}
    for step, g in df.groupby("time_step"):
        out[step] = fraud_f1(g["y_true"].values, g["y_score"].values, thr)
    return pd.Series(out, name="f1")


# ---------------------------------------------------------------- A1 additions
def per_group_f1(df: pd.DataFrame, group_col: str, thr: float,
                 y_col: str = "y_true", s_col: str = "y_score") -> pd.DataFrame:
    """Fraud-class F1 for each value of `group_col` (e.g. 'time_step' -> step 43 check).
    F1 is NaN for groups that contain no fraud (it is undefined there)."""
    rows = []
    for g, d in df.groupby(group_col):
        n_fraud = int(d[y_col].sum())
        f1 = fraud_f1(d[y_col].values, d[s_col].values, thr) if n_fraud > 0 else float("nan")
        rows.append({group_col: g, "n": len(d), "n_fraud": n_fraud, "f1": f1})
    return pd.DataFrame(rows)


def degree_bucket_f1(df: pd.DataFrame, degrees, thr: float, n_buckets: int = 3,
                     key: str = "node_id") -> pd.DataFrame:
    """F1 by degree bucket (low/mid/high by quantiles) -> H2: where do graph models help?
    `degrees`: pd.Series indexed by node id, or dict {node_id: degree}
    (use the degree array from your EDA module, e.g. pd.Series(eda_degrees))."""
    deg = pd.Series(degrees)
    d = df.copy()
    d["degree"] = d[key].map(deg)
    d = d.dropna(subset=["degree"])
    names = ["low", "mid", "high"] if n_buckets == 3 else [f"b{i}" for i in range(n_buckets)]
    d["bucket"] = pd.qcut(d["degree"].rank(method="first"), n_buckets, labels=names)
    out = per_group_f1(d, "bucket", thr)
    out["bucket"] = out["bucket"].astype(str)
    rng = d.groupby("bucket", observed=True)["degree"].agg(["min", "max"]).reset_index()
    rng["bucket"] = rng["bucket"].astype(str)
    return out.merge(rng, on="bucket")


def summarize_seeds(runs: pd.DataFrame, by=("model",), cols=("f1", "pr_auc")) -> pd.DataFrame:
    """Mean +- std (ddof=1) over seeds. `runs` has one row per (group, seed)."""
    g = runs.groupby(list(by))
    out = g[list(cols)].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out["n_seeds"] = g["seed"].nunique() if "seed" in runs else g.size()
    out = out.reset_index()
    for c in cols:
        out[f"{c}_mean±std"] = out[f"{c}_mean"].map("{:.3f}".format) + " ± " + out[f"{c}_std"].fillna(0).map("{:.3f}".format)
    return out
