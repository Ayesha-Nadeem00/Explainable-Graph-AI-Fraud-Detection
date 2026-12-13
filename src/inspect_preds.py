"""Run this FIRST on real files:  python src/inspect_preds.py
Shows which tokens exist (so ayesha_config.py can be set correctly) and one .json so we can check its keys."""
import json
from pathlib import Path
import pandas as pd
from io_utils import list_runs, find_threshold, stem, load_pred_file

ROOT = Path(__file__).resolve().parents[1]
runs = list_runs(ROOT / "results/preds")
print(f"{len(runs)} prediction files parsed")
if runs:
    df = pd.DataFrame([m for _, m in runs])
    for c in ["dataset", "split", "model", "features", "noise", "imbalance", "seed"]:
        print(f"{c:10s}:", sorted(df[c].unique().tolist()))
    print("\nfiles per dataset x split:\n", pd.crosstab(df.dataset, df.split).to_string())
    print("\nfiles per dataset x model x features:\n", pd.crosstab([df.dataset, df.model], df.features).to_string())
    p = runs[0][0]; print("\nExample file:", p.name)
    d = load_pred_file(p); print(d.head(3).to_string()); print("subsets:", d.subset.value_counts().to_dict())
    jp = p.with_name(stem(p) + ".json")
    if jp.exists():
        j = json.load(open(jp)); print("\nJSON keys:", list(j.keys())); print("threshold found:", find_threshold(j))
    size = sum(f.stat().st_size for f in (ROOT / "results/preds").glob("*")) / 1e6
    print(f"\nresults/preds size: {size:.1f} MB")
