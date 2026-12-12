"""Copies ONLY precomputed, small, derived files into app/artifacts/ (no raw data, no feature matrix:
the Elliptic licence must be checked first; see README). Run before every deploy:
  python src/build_artifacts.py --ring_thr 0.5"""
import argparse, json, shutil
from pathlib import Path
import pandas as pd
from io_utils import list_runs, load_pred_file, threshold_from_val

ROOT = Path(__file__).resolve().parents[1]; ART = ROOT / "app/artifacts"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ring_thr", type=float, default=0.5)
    ap.add_argument("--best", nargs="*", default=["elliptic:gcn:temporal", "amazon:gcn:inductive"],
                    help="dataset:model:split to show in Investigate (seed 0, default run)")
    a = ap.parse_args()
    for sub in ["tables", "figures", "explanations", "preds"]:
        (ART / sub).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "results/tables").glob("*.csv"): shutil.copy(f, ART / "tables" / f.name)
    for f in (ROOT / "results/figures").glob("*.png"): shutil.copy(f, ART / "figures" / f.name)
    for f in (ROOT / "results/explanations").glob("*_examples.json"): shutil.copy(f, ART / "explanations" / f.name)
    meta = {"ring_thr": a.ring_thr, "thresholds": {}}
    for item in a.best:
        ds, model, split = item.split(":")
        for p, m in list_runs(ROOT / "results/preds"):
            if (m["dataset"], m["model"], m["split"], m["tag"], m["seed"]) == (ds, model, split, "base", 0):
                df = load_pred_file(p); thr = threshold_from_val(df)
                te = df[df.subset == "test"][["node_id", "time_step", "y_true", "y_score"]]     # scores only, no features
                te.to_csv(ART / "preds" / f"{ds}.csv", index=False); meta["thresholds"][ds] = thr
    json.dump(meta, open(ART / "meta.json", "w"), indent=1); print("artifacts ready:", meta)


if __name__ == "__main__":
    main()
