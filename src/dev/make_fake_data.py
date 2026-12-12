"""Creates FAKE prediction files so Ayesha can test her pipeline before Zainab's real files exist.
NEVER put these numbers in the report. Delete results/ afterwards:  python src/dev/make_fake_data.py --clean"""
import argparse, shutil
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(0)


def make(ds, model, split, tag, seed, quality):
    n = 3000
    t = rng.integers(1, 50, n)
    y = (rng.random(n) < 0.1).astype(int)
    subset = np.where(t <= 34, "train", np.where(t <= 41, "val", "test"))
    s = np.clip(0.5 * y * quality + rng.normal(0.2, 0.15, n), 0, 1)
    pd.DataFrame(dict(node_id=np.arange(n), time_step=t, y_true=y, y_score=s, subset=subset)).to_csv(
        ROOT / "results/preds" / f"{ds}_{model}_{split}{'__' + tag if tag else ''}_seed{seed}.csv", index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clean", action="store_true"); a = ap.parse_args()
    for d in ["preds", "tables", "figures", "logs", "degrees"]:
        if a.clean: shutil.rmtree(ROOT / "results" / d, ignore_errors=True)
        (ROOT / "results" / d).mkdir(parents=True, exist_ok=True)
    if a.clean: return
    q = dict(logreg=1.0, rf=1.4, rf_agg=1.5, mlp=1.3, gcn=1.4, sage=1.45)
    for seed in range(3):
        for m, qq in q.items():
            for split in ["random", "temporal"]:
                make("elliptic", m, split, "", seed, qq * (1.2 if split == "random" else 1.0))
            make("amazon", m, "transductive", "", seed, qq * 1.2); make("amazon", m, "inductive", "", seed, qq)
        for tag in ["cw", "rs", "rm5", "rm10", "rm20", "add5", "add10", "add20", "shuf"]:
            make("elliptic", "gcn", "temporal", tag, seed, 1.3)
    pd.DataFrame(dict(node_id=np.arange(3000), degree=rng.integers(1, 40, 3000))).to_csv(ROOT / "results/degrees/elliptic.csv", index=False)
    pd.DataFrame(dict(node_id=np.arange(3000), degree=rng.integers(1, 40, 3000))).to_csv(ROOT / "results/degrees/amazon.csv", index=False)
    pd.DataFrame(dict(epoch=range(30), train_loss=np.exp(-np.arange(30) / 10), val_loss=np.exp(-np.arange(30) / 15) + 0.05)).to_csv(
        ROOT / "results/logs/elliptic_gcn_temporal_seed0.csv", index=False)
    print("fake data written")


if __name__ == "__main__":
    main()
