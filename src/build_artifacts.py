"""Copies ONLY small precomputed files into app/artifacts/ (no raw data, no features, no train rows).
  python src/build_artifacts.py --best elliptic_temporal_gcn_graph_none_class_weight amazon_inductive_gcn_graph_none_class_weight
--best = file name WITHOUT '_seed0.csv.gz' (seed 0 is used). Use `python src/inspect_preds.py` to see names."""
import argparse, json, shutil
from pathlib import Path
from io_utils import load_pred_file, threshold_for, parse_name

ROOT = Path(__file__).resolve().parents[1]; ART = ROOT / "app/artifacts"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ring_thr", type=float, default=0.5)
    ap.add_argument("--best", nargs="*", default=[])
    a = ap.parse_args()
    for sub in ["tables", "figures", "explanations", "preds"]:
        (ART / sub).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "results/tables").glob("*.csv"):
        if f.name != "all_runs.csv": shutil.copy(f, ART / "tables" / f.name)      # all_runs has file paths: not needed
    for f in (ROOT / "results/figures").glob("*.png"): shutil.copy(f, ART / "figures" / f.name)
    for f in (ROOT / "results/explanations").glob("*_examples.json"): shutil.copy(f, ART / "explanations" / f.name)
    meta = {"ring_thr": a.ring_thr, "thresholds": {}}
    for stem_ in a.best:
        p = ROOT / "results/preds" / f"{stem_}_seed0.csv.gz"
        if not p.exists():
            print(f"NOT FOUND: {p.name}"); continue
        ds = parse_name(p.name)["dataset"]; df = load_pred_file(p); thr, _ = threshold_for(p, df)
        df[df.subset == "test"][["node_id", "time_step", "y_true", "y_score"]].to_csv(ART / "preds" / f"{ds}.csv", index=False)
        meta["thresholds"][ds] = thr
    json.dump(meta, open(ART / "meta.json", "w"), indent=1); print("artifacts ready:", meta)


if __name__ == "__main__":
    main()
