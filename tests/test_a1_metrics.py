import sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
import metrics as M
from io_utils import table_from_preds
import explain_scoring as sc


def fake(n=4000, quality="random", seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(1, 50, n); y = (rng.random(n) < 0.1).astype(int)
    s = rng.random(n) if quality == "random" else y.astype(float)
    sub = np.where(t <= 34, "train", np.where(t <= 41, "val", "test"))
    return pd.DataFrame(dict(node_id=np.arange(n), time_step=t, y_true=y, y_score=s, subset=sub))


def test_random_low_perfect_one():
    for q, lo, hi in [("random", 0.0, 0.35), ("perfect", 1.0, 1.0)]:
        df = fake(quality=q); thr = M.best_threshold(df[df.subset == "val"].y_true, df[df.subset == "val"].y_score)
        te = df[df.subset == "test"]; f1 = M.fraud_f1(te.y_true, te.y_score, thr)
        assert lo <= f1 <= hi, (q, f1)


def test_groups_and_buckets():
    df = fake(quality="perfect"); te = df[df.subset == "test"]
    pg = M.per_group_f1(te, "time_step", 0.5); assert (pg.f1.dropna() == 1.0).all()
    deg = pd.Series(np.random.default_rng(1).integers(1, 50, len(df)), index=df.node_id)
    b = M.degree_bucket_f1(te, deg, 0.5); assert set(b.bucket) == {"low", "mid", "high"} and (b.f1 == 1.0).all()


def test_summarize_and_table(tmp_path):
    for seed in range(3):
        for model, q in [("rf", "perfect"), ("logreg", "random")]:
            fake(quality=q, seed=seed).rename(columns={"subset": "split"}).to_csv(
                tmp_path / f"elliptic_temporal_{model}_raw_none_class_weight_seed{seed}.csv.gz", index=False)
    out = table_from_preds("elliptic", tmp_path, tmp_path / "tables", n_boot=0)
    rf = out[out.model == "rf"].iloc[0]; lg = out[out.model == "logreg"].iloc[0]
    assert rf.f1_mean == 1.0 and lg.f1_mean < 0.35 and rf.n_seeds == 3
    assert (tmp_path / "tables/elliptic_summary.csv").exists()


def test_perfect_explainer_sanity():
    ring = list(range(1000, 1006)); cands = list(range(1000, 1006)) + list(range(0, 300))
    deg = np.random.default_rng(0).integers(1, 20, 1100)
    r = sc.sanity_check(ring, cands, deg, k=6); assert r["perfect_recall"] == 1.0 and r["random_recall"] < 0.2
