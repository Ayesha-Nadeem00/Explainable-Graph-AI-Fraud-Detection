"""SOP-8.6 error analysis: 10 misclassified nodes + 10 poorly explained rings, grouped by cause.
Run after the final models exist:
  python src/error_analysis.py --stem elliptic_temporal_gcn_graph_none_class_weight
It writes CSVs with a *suggested* cause. READ each case and correct the `cause` column by hand,
then re-run with --summarise to get the grouped table for the report."""
import argparse
from pathlib import Path
import pandas as pd
from io_utils import load_pred_file, threshold_for

ROOT = Path(__file__).resolve().parents[1]


def suggest_node_cause(r):
    if r.time_step == 43 or r.time_step == 44: return "dark-market shutdown (step 43)"
    if r.get("degree", 99) <= 1: return "isolated / very low degree"
    if r.y_true == 1: return "fraud looks like legitimate (features)"
    return "legitimate looks like fraud (features)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default=None, help="file name without _seedK.csv.gz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results/tables"
    if a.summarise:
        for f in ["error_nodes.csv", "error_rings.csv"]:
            if not (out / f).exists():
                print(f"{f} not found, skipping"); continue
            d = pd.read_csv(out / f)
            print(f, "\n", d.groupby("cause").size().sort_values(ascending=False).to_string(), "\n")
            d.groupby("cause").size().rename("count").to_csv(out / f.replace(".csv", "_by_cause.csv"))
        return
    if not a.stem:
        raise SystemExit("Give --stem, e.g. elliptic_temporal_gcn_graph_none_class_weight (see inspect_preds.py)")
    path = ROOT / f"results/preds/{a.stem}_seed{a.seed}.csv.gz"
    dataset, model = a.stem.split("_")[0], a.stem.split("_")[2]
    df = load_pred_file(path)
    thr, _ = threshold_for(path, df); te = df[df.subset == "test"].copy()
    te["pred"] = (te.y_score >= thr).astype(int)
    dp = ROOT / f"results/degrees/{dataset}.csv"
    if dp.exists(): te = te.merge(pd.read_csv(dp), on="node_id", how="left")
    wrong = te[te.pred != te.y_true].copy()
    wrong["confidence_error"] = (wrong.y_score - thr).abs()
    fn = wrong[wrong.y_true == 1].nlargest(5, "confidence_error"); fp = wrong[wrong.y_true == 0].nlargest(5, "confidence_error")
    sel = pd.concat([fn, fp]); sel["error_type"] = ["FN"] * len(fn) + ["FP"] * len(fp)
    sel["cause"] = sel.apply(suggest_node_cause, axis=1)
    sel.to_csv(out / "error_nodes.csv", index=False); print(f"wrote error_nodes.csv ({len(sel)} rows) - CHECK the cause column")

    recs = sorted((ROOT / "results/explanations").glob(f"{dataset}_{model}*_records.csv"))
    if recs:
        r = pd.read_csv(recs[0]); r = r[r.condition == "base"]; print("ring records:", recs[0].name)
        g = r.groupby("ring_id").agg(recall=("recall", "mean"), ring_size=("ring_size", "first"),
                                     in_sub=("ring_in_subgraph", "mean"), score=("score", "mean")).reset_index().nsmallest(10, "recall")
        def why(x):
            if x.in_sub < 0.8: return "ring members outside explained neighbourhood"
            if x.ring_size <= 6: return "small ring"
            if x.score < 0.5: return "model did not flag the node"
            return "camouflage links / needs manual review"
        g["cause"] = g.apply(why, axis=1)
        g.to_csv(out / "error_rings.csv", index=False); print("wrote error_rings.csv - CHECK the cause column")


if __name__ == "__main__":
    main()
