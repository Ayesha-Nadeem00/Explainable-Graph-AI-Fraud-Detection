import numpy as np
import pandas as pd
import pytest

from src import data, runio, splits, synthetic

tf = pytest.importorskip("tensorflow")
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from src import gnn, mlp  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    synthetic.write_synthetic_elliptic(raw / "elliptic", n_steps=49, per_step=250, seed=0)
    synthetic.write_synthetic_amazon(raw / "amazon", n=3305 + 1500, first_labelled=3305, seed=0)
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")
    ell = data.load_elliptic()
    return ell, tmp_path


def _kw(tmp_path):
    return dict(out_dir=tmp_path / "preds", model_dir=tmp_path / "models", curve_dir=tmp_path / "curves")


def test_mlp_writes_contract_files(world):
    g, tmp = world
    sp = splits.temporal_split(g)
    s = mlp.run_mlp(g, "elliptic", "temporal", sp, "local", False, "none", 0.0, "class_weight", 0,
                    tune=False, max_epochs=3, **_kw(tmp))
    df = pd.read_csv(tmp / "preds" / f"{s['name']}.csv.gz")
    assert list(df.columns) == ["node_id", "split", "time_step", "y_true", "y_score"]
    assert set(df["split"]) == {"val", "test"} and df["y_score"].between(0, 1).all()
    assert len(df) == len(sp["val"]) + len(sp["test"])
    assert (tmp / "models" / f"{s['name']}.keras").exists()
    assert {"train_loss", "val_loss", "val_pr_auc"} <= set(pd.read_csv(tmp / "curves" / f"{s['name']}.csv").columns)


def test_mlp_ignores_test_labels(world):
    g, tmp = world
    sp = splits.temporal_split(g)
    a = mlp.run_mlp(g, "elliptic", "temporal", sp, "local", False, "none", 0.0, "none", 0,
                    tune=False, max_epochs=3, **_kw(tmp))
    y2 = g.y.copy()
    y2[sp["test"]] = 1 - y2[sp["test"]]
    mlp.run_mlp(g.copy_with(y=y2), "elliptic", "temporal", sp, "local", False, "none", 0.0, "none", 0,
                tune=False, max_epochs=3, force=True, **{**_kw(tmp), "out_dir": tmp / "p2"})
    s1 = pd.read_csv(tmp / "preds" / f"{a['name']}.csv.gz").query("split=='test'")["y_score"].to_numpy()
    s2 = pd.read_csv(tmp / "p2" / f"{a['name']}.csv.gz").query("split=='test'")["y_score"].to_numpy()
    assert a["best_epoch"] >= 1 and np.allclose(s1, s2, atol=1e-4)


@pytest.mark.parametrize("arch", ["gcn", "sage"])
def test_gnn_files_and_checkpoint(world, arch):
    g, tmp = world
    sp = splits.temporal_split(g)
    s = gnn.run_gnn(g, "elliptic", "temporal", sp, arch, "transductive", "local", False, "none", 0.0,
                    "class_weight", 0, max_epochs=5, **_kw(tmp))
    df = pd.read_csv(tmp / "preds" / f"{s['name']}.csv.gz")
    assert len(df) == len(sp["val"]) + len(sp["test"]) and df["y_score"].between(0, 1).all()
    model, ckpt = gnn.load_checkpoint(tmp / "models" / f"{s['name']}.pt")
    x = torch.randn(10, ckpt["in_dim"])
    assert model(x, torch.tensor([[0, 1], [1, 0]])).shape == (10,)


def test_gnn_inductive_val_ignores_test_features(world):
    g, tmp = world
    sp = splits.temporal_split(g)
    args = ("elliptic", "temporal", sp, "gcn", "inductive", "local", False, "none", 0.0, "none", 0)
    a = gnn.run_gnn(g, *args, max_epochs=4, **_kw(tmp))
    x2 = g.x.copy()
    x2[sp["test"]] += 5.0
    gnn.run_gnn(g.copy_with(x=x2), *args, max_epochs=4, force=True, **{**_kw(tmp), "out_dir": tmp / "p2"})
    v1 = pd.read_csv(tmp / "preds" / f"{a['name']}.csv.gz").query("split=='val'")["y_score"].to_numpy()
    v2 = pd.read_csv(tmp / "p2" / f"{a['name']}.csv.gz").query("split=='val'")["y_score"].to_numpy()
    assert a["model"] == "gcnind" and np.allclose(v1, v2, atol=1e-5)


def test_gnn_transductive_uses_neighbours(world):
    g, tmp = world
    sp = splits.temporal_split(g)
    args = ("elliptic", "temporal", sp, "gcn", "transductive", "local", False, "none", 0.0, "none", 0)
    a = gnn.run_gnn(g, *args, max_epochs=4, **_kw(tmp))
    rng = np.random.default_rng(0)
    g2 = g.copy_with(edge_index=g.edge_index[:, rng.permutation(g.num_edges)[: g.num_edges // 2]])
    gnn.run_gnn(g2, *args, max_epochs=4, force=True, **{**_kw(tmp), "out_dir": tmp / "p2"})
    t1 = pd.read_csv(tmp / "preds" / f"{a['name']}.csv.gz")["y_score"].to_numpy()
    t2 = pd.read_csv(tmp / "p2" / f"{a['name']}.csv.gz")["y_score"].to_numpy()
    assert not np.allclose(t1, t2)


def test_gnn_rejects_resampling(world):
    g, tmp = world
    sp = splits.temporal_split(g)
    with pytest.raises(ValueError):
        gnn.run_gnn(g, "elliptic", "temporal", sp, "gcn", "transductive", "local", False, "none", 0.0,
                    "oversample", 0, max_epochs=1, **_kw(tmp))


def test_rings_graph_amazon_and_elliptic(world, monkeypatch):
    g, tmp = world
    monkeypatch.setattr(runio, "RESULTS_DIR", tmp / "results")
    sp_a = splits.random_split(data.load_amazon(), 0)
    splits.save_split(sp_a, tmp / "results" / "splits" / "amazon_random_seed0.npz")
    ga, spa = runio.with_rings(data.load_amazon(), "amazon", "random", 0)
    allidx = np.concatenate([spa["train"], spa["val"], spa["test"]])
    assert len(np.unique(allidx)) == len(allidx) and ga.num_nodes > data.load_amazon().num_nodes
    sp_e = splits.temporal_split(g)
    splits.save_split(sp_e, tmp / "results" / "splits" / "elliptic_temporal.npz")
    ge, spe = runio.with_rings(g, "elliptic", "temporal", 0)
    assert ge.num_nodes > g.num_nodes and len(spe["train"]) > len(sp_e["train"])
