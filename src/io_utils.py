"""Reads Zainab's prediction files and turns them into metric rows.

FILE CONTRACT (Zainab):
  results/preds/<dataset>_<split>_<model>_<features>_<noise>_<imbalance>_seed<k>.csv.gz
  e.g. elliptic_temporal_rf_localagg_remove20_class_weight_seed0.csv.gz
  columns: node_id, split, time_step, y_true, y_score     (split column = val | test | train)
  next to each file: same name with .json (val threshold + chosen params)
"""
import json
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import best_threshold, fraud_f1, pr_auc, recall_at_precision, bootstrap_ci
from ayesha_config import NO_NOISE, MAIN_IMBALANCE

FN_RE = re.compile(
    r"^(?P<dataset>[a-z0-9]+)_(?P<split>random|temporal|transductive|inductive)_(?P<model>[a-z0-9]+)"
    r"_(?P<features>[a-z0-9]+)_(?P<noise>[a-z0-9]+)_(?P<imbalance>.+)_seed(?P<seed>\d+)$")
REQUIRED = ["node_id", "split", "time_step", "y_true", "y_score"]


def stem(path) -> str:
    name = Path(path).name
    for suf in (".csv.gz", ".csv"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def parse_name(name: str):
    m = FN_RE.match(stem(name).lower())
    if not m:
        return None
    d = m.groupdict(); d["seed"] = int(d["seed"])
    return d


def noise_info(token: str):
    """'remove20' -> ('removal', 20); 'add10' -> ('addition', 10); 'shuffle' -> ('shuffled', 100)."""
    t = token.lower()
    if t in NO_NOISE: return "none", 0
    m = re.fullmatch(r"(?:remove|rm|removal)(\d+)", t)
    if m: return "removal", int(m.group(1))
    m = re.fullmatch(r"(?:add|addition)(\d+)", t)
    if m: return "addition", int(m.group(1))
    if t.startswith("shuf"): return "shuffled", 100
    return t, np.nan


def is_clean(token: str) -> bool:
    return token.lower() in NO_NOISE


def load_pred_file(path) -> pd.DataFrame:
    df = pd.read_csv(path)                      # .csv.gz is read directly
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {missing}")
    df = df.rename(columns={"split": "subset"})
    df = df[df["y_true"].isin([0, 1])].copy()
    df["y_true"] = df["y_true"].astype(int)
    return df


def find_threshold(obj):
    """First numeric value whose key contains 'thr'/'thresh' (searches nested dicts)."""
    if isinstance(obj, dict):
        v = obj.get("val_threshold")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and re.search(r"thr|thresh", str(k).lower()):
                return float(v)
        for v in obj.values():
            r = find_threshold(v)
            if r is not None:
                return r
    return None


def threshold_for(path, df):
    """Threshold chosen on VAL. Uses Zainab's .json if it has one, else recomputes on val rows."""
    jp = Path(path).with_name(stem(path) + ".json")
    if jp.exists():
        try:
            t = find_threshold(json.load(open(jp)))
            if t is not None:
                return t, "json"
        except Exception:
            pass
    val = df[df["subset"] == "val"]
    if len(val) and val["y_true"].sum() > 0:
        return best_threshold(val["y_true"].values, val["y_score"].values), "recomputed_on_val"
    return 0.5, "default_0.5"


def evaluate_df(df: pd.DataFrame, thr: float, n_boot: int = 500) -> dict:
    te = df[df["subset"] == "test"]
    y, s = te["y_true"].values, te["y_score"].values
    nan = (float("nan"), float("nan"))
    f1_lo, f1_hi = bootstrap_ci(y, s, thr, fraud_f1, n=n_boot) if n_boot else nan
    ap_lo, ap_hi = bootstrap_ci(y, s, thr, pr_auc, n=n_boot) if n_boot else nan
    return dict(thr=thr, n_test=len(te), n_fraud=int(y.sum()),
                f1=fraud_f1(y, s, thr), pr_auc=pr_auc(y, s), rec_at_p90=recall_at_precision(y, s, 0.9),
                f1_lo=f1_lo, f1_hi=f1_hi, ap_lo=ap_lo, ap_hi=ap_hi)


def list_runs(preds_dir, quiet=False):
    """[(path, meta)] for every parseable prediction file. Unparseable names are reported, not hidden."""
    runs, skipped = [], []
    files = sorted(list(Path(preds_dir).glob("*.csv.gz")) + list(Path(preds_dir).glob("*.csv")))
    for p in files:
        meta = parse_name(p.name)
        (runs.append((p, meta)) if meta else skipped.append(p.name))
    if skipped and not quiet:
        warnings.warn(f"{len(skipped)} file(s) did not match the naming pattern, e.g. {skipped[:3]}")
    return runs


def evaluate_all(preds_dir, n_boot: int = 500) -> pd.DataFrame:
    """CI is computed only for MAIN runs (no noise + main imbalance) to save time; other rows get NaN CI."""
    runs = list_runs(preds_dir)
    has_main = any(m["imbalance"] == MAIN_IMBALANCE for _, m in runs)
    rows = []
    for p, meta in runs:
        df = load_pred_file(p)
        thr, src = threshold_for(p, df)
        main = is_clean(meta["noise"]) and (meta["imbalance"] == MAIN_IMBALANCE or not has_main)
        ev = evaluate_df(df, thr, n_boot if main else 0)
        jf1 = None                                   # cross-check against Zainab's own number in the .json
        jp = Path(p).with_name(stem(p) + ".json")
        if jp.exists():
            try:
                jf1 = json.load(open(jp)).get("test_f1_at_val_threshold")
            except Exception:
                jf1 = None
        ok = (abs(ev["f1"] - jf1) < 1e-4) if (jf1 is not None and src == "json") else None
        rows.append({**meta, "path": str(p), "thr_source": src, "has_train": bool((df.subset == "train").any()),
                     "json_test_f1": jf1, "f1_matches_json": ok, **ev})
    return pd.DataFrame(rows)


def table_from_preds(dataset: str, preds_dir=None, out_dir=None, n_boot: int = 500) -> pd.DataFrame:
    """Evaluates every file of `dataset` (threshold from val, metrics on test) and writes
    results/tables/{dataset}_per_run.csv and {dataset}_summary.csv (mean +- std over seeds)."""
    from metrics import summarize_seeds
    root = Path(__file__).resolve().parents[1]
    preds_dir = Path(preds_dir or root / "results/preds"); out_dir = Path(out_dir or root / "results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = evaluate_all(preds_dir, n_boot)
    runs = runs[runs.dataset == dataset] if len(runs) else runs
    if runs.empty:
        raise FileNotFoundError(f"No prediction files for dataset '{dataset}' in {preds_dir}")
    runs.to_csv(out_dir / f"{dataset}_per_run.csv", index=False)
    summary = summarize_seeds(runs, by=("split", "model", "features", "noise", "imbalance"), cols=("f1", "pr_auc"))
    summary.to_csv(out_dir / f"{dataset}_summary.csv", index=False)
    return summary
