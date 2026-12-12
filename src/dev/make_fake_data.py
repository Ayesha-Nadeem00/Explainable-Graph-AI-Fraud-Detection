"""FAKE prediction files in Zainab's format, only to test the pipeline. NEVER use these numbers in the report.
  python src/dev/make_fake_data.py          create fake files
  python src/dev/make_fake_data.py --clean  delete results/preds, tables, figures, degrees (DANGER with real files!)"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; rng = np.random.default_rng(0)


def make(ds, split, model, feat, noise, imb, seed, quality):
    n = 3000
    t = rng.integers(1, 50, n); y = (rng.random(n) < 0.1).astype(int)
    sub = np.where(t <= 34, "train", np.where(t <= 41, "val", "test"))
    s = np.clip(0.5 * y * quality + rng.normal(0.2, 0.15, n), 0, 1)
    name = f"{ds}_{split}_{model}_{feat}_{noise}_{imb}_seed{seed}"
    pd.DataFrame(dict(node_id=np.arange(n), split=sub, time_step=t, y_true=y, y_score=s)).to_csv(ROOT / "results/preds" / f"{name}.csv.gz", index=False)
    json.dump({"val_threshold": 0.35, "params": {"n_estimators": 100}}, open(ROOT / "results/preds" / f"{name}.json", "w"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clean", action="store_true"); a = ap.parse_args()
    for d in ["preds", "tables", "figures", "logs", "degrees"]:
        if a.clean: shutil.rmtree(ROOT / "results" / d, ignore_errors=True)
        (ROOT / "results" / d).mkdir(parents=True, exist_ok=True)
    if a.clean: return
    models = {("logreg", "raw"): 1.0, ("logreg", "localagg"): 1.2, ("rf", "raw"): 1.4, ("rf", "localagg"): 1.5, ("mlp", "raw"): 1.3, ("gcn", "graph"): 1.4, ("sage", "graph"): 1.45}
    for seed in range(3):
        for (m, f), q in models.items():
            for split, ds, qq in [("random", "elliptic", 1.2), ("temporal", "elliptic", 1.0), ("transductive", "amazon", 1.2), ("inductive", "amazon", 1.0)]:
                make(ds, split, m, f, "none", "class_weight", seed, q * qq)
        for imb in ["none", "resample"]:
            make("elliptic", "temporal", "rf", "localagg", "none", imb, seed, 1.4)
        for nz in ["remove5", "remove10", "remove20", "add5", "add10", "add20", "shuffle"]:
            make("elliptic", "temporal", "gcn", "graph", nz, "class_weight", seed, 1.3)
    for ds in ["elliptic", "amazon"]:
        pd.DataFrame(dict(node_id=np.arange(3000), degree=rng.integers(1, 40, 3000))).to_csv(ROOT / "results/degrees" / f"{ds}.csv", index=False)
    print("fake data written")


if __name__ == "__main__":
    main()
