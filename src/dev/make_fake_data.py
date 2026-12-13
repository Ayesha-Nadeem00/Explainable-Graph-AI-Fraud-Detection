"""FAKE prediction files in Zainab's real format/tokens, only to test the pipeline. NEVER use these numbers in the report.
  python src/dev/make_fake_data.py          create fake files
  python src/dev/make_fake_data.py --clean  delete results/preds, tables, figures, degrees (DANGER with real files!)"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; rng = np.random.default_rng(0)
sys.path.insert(0, str(ROOT / "src"))
from metrics import fraud_f1


def make(ds, split, model, feat, noise, imb, seed, quality):
    n = 3000
    t = rng.integers(1, 50, n).astype(float); y = (rng.random(n) < 0.1).astype(int)
    sub = np.where(t <= 34, "train", np.where(t <= 41, "val", "test"))
    s = np.clip(0.5 * y * quality + rng.normal(0.2, 0.15, n), 0, 1)
    if ds == "amazon":
        t[:] = np.nan
    name = f"{ds}_{split}_{model}_{feat}_{noise}_{imb}_seed{seed}"
    d = pd.DataFrame(dict(node_id=np.arange(n), split=sub, time_step=t, y_true=y, y_score=s))
    d[d.split != "train"].to_csv(ROOT / "results/preds" / f"{name}.csv.gz", index=False)   # no train rows, like Zainab
    te = d[d.split == "test"]
    json.dump({"name": name, "val_threshold": 0.35, "test_f1_at_val_threshold": fraud_f1(te.y_true, te.y_score, 0.35), "params": {}},
              open(ROOT / "results/preds" / f"{name}.json", "w"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clean", action="store_true"); a = ap.parse_args()
    for d in ["preds", "tables", "figures", "logs", "degrees"]:
        if a.clean:
            shutil.rmtree(ROOT / "results" / d, ignore_errors=True)
        (ROOT / "results" / d).mkdir(parents=True, exist_ok=True)
    if a.clean:
        return
    models = {("majority", "all"): 0.0, ("lr", "all"): 1.0, ("lr", "localagg"): 1.2, ("rf", "all"): 1.4,
              ("rf", "local"): 1.3, ("rf", "localagg"): 1.5, ("rf", "allagg"): 1.5}
    for seed in range(3):
        for (m, f), q in models.items():
            for ds in ["elliptic", "amazon"]:
                make(ds, "random", m, f, "none", "class_weight", seed, q * 1.2)
                make(ds, "temporal", m, f, "none", "class_weight", seed, q)
        for imb in ["none", "oversample", "undersample"]:
            make("elliptic", "temporal", "rf", "localagg", "none", imb, seed, 1.4)
        for nz in ["remove10", "remove20", "add10", "add20", "shuffle100"]:
            make("elliptic", "temporal", "rf", "localagg", nz, "class_weight", seed, 1.3)
    for ds in ["elliptic", "amazon"]:
        pd.DataFrame(dict(node_id=np.arange(3000), degree=rng.integers(1, 40, 3000))).to_csv(ROOT / "results/degrees" / f"{ds}.csv", index=False)
    print("fake data written")


if __name__ == "__main__":
    main()
