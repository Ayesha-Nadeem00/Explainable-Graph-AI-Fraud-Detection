import numpy as np
import pandas as pd
import pytest

from src import baselines, data, eda, features, noise, splits, synthetic
from src.data import GraphData


@pytest.fixture
def ell(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    synthetic.write_synthetic_elliptic(raw / "elliptic", n_steps=49, per_step=250, seed=0)
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")
    return data.load_elliptic()


def edge_set(edge_index):
    return set(zip(edge_index[0].tolist(), edge_index[1].tolist()))


def test_remove_edges(ell):
    out = noise.corrupt_edges(ell, "remove", 0.2, seed=0)
    assert out.num_edges == ell.num_edges - round(0.2 * ell.num_edges)
    assert edge_set(out.edge_index) <= edge_set(ell.edge_index)
    assert ell.num_edges == data.load_elliptic().num_edges


def test_add_edges_stay_within_time_step(ell):
    out = noise.corrupt_edges(ell, "add", 0.2, seed=0)
    new = out.edge_index[:, ell.num_edges:]
    assert 0.9 * round(0.2 * ell.num_edges) <= new.shape[1] <= round(0.2 * ell.num_edges)
    assert (ell.time_step[new[0]] == ell.time_step[new[1]]).all()
    assert (new[0] != new[1]).all()
    assert np.array_equal(out.edge_index[:, : ell.num_edges], ell.edge_index)


def test_shuffle_edges_keeps_steps_and_changes_edges(ell):
    out = noise.corrupt_edges(ell, "shuffle", 1.0, seed=0)
    assert (ell.time_step[out.edge_index[0]] == ell.time_step[out.edge_index[1]]).all()
    assert out.num_edges > 0.95 * ell.num_edges
    changed = 1 - len(edge_set(out.edge_index) & edge_set(ell.edge_index)) / out.num_edges
    assert changed > 0.9


def test_noise_is_deterministic_and_none_is_identity(ell):
    a = noise.corrupt_edges(ell, "add", 0.1, seed=3)
    b = noise.corrupt_edges(ell, "add", 0.1, seed=3)
    c = noise.corrupt_edges(ell, "add", 0.1, seed=4)
    assert np.array_equal(a.edge_index, b.edge_index)
    assert not np.array_equal(a.edge_index, c.edge_index)
    assert noise.corrupt_edges(ell, "none", 0.5, seed=0) is ell
    with pytest.raises(ValueError):
        noise.corrupt_edges(ell, "bogus", 0.1, 0)


def test_noise_tags_roundtrip():
    for tag in ("none", "remove10", "add5", "shuffle100"):
        kind, frac = noise.parse_noise_tag(tag)
        assert noise.noise_tag(kind, frac) == tag


def tiny_graph():
    x = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0], [9.0, 9.0]], dtype=np.float32)
    return GraphData(
        "tiny", x, np.array([0, 1, 0, 1], dtype=np.int8),
        np.array([[0, 1], [1, 2]]), ["local_1", "local_2"],
        time_step=np.array([1, 1, 2, 1]),
    )


def test_aggregation_values_and_isolated_nodes():
    g = tiny_graph()
    mean, deg = features.aggregate_neighbours(g.x, g.edge_index, direction="both")
    assert np.allclose(mean[1], [(1 + 5) / 2, (0 + 4) / 2])
    assert np.allclose(mean[0], g.x[1])
    assert deg.tolist() == [1, 2, 1, 0]
    assert np.allclose(mean[3], 0)

    mean_in, deg_in = features.aggregate_neighbours(g.x, g.edge_index, direction="in")
    assert deg_in.tolist() == [0, 1, 1, 0] and np.allclose(mean_in[1], g.x[0])


def test_aggregation_ignores_future_neighbours():
    g = tiny_graph()
    mean, deg = features.aggregate_neighbours(g.x, g.edge_index, g.time_step, "both")
    assert deg[1] == 1 and np.allclose(mean[1], g.x[0])
    assert deg[2] == 1 and np.allclose(mean[2], g.x[1])


def test_build_feature_matrix_shapes(ell):
    X, names = features.build_feature_matrix(ell, "local", False)
    assert X.shape[1] == 93 == len(names)
    X, names = features.build_feature_matrix(ell, "local", True)
    assert X.shape[1] == 93 * 2 + 1 == len(names)
    X, _ = features.build_feature_matrix(ell, "all", False)
    assert X.shape[1] == 165
    assert features.parse_feature_tag(features.feature_tag("local", True)) == ("local", True)


def test_apply_imbalance(ell):
    sp = splits.temporal_split(ell)
    X, y = ell.x[sp["train"]], ell.y[sp["train"]]
    n_fraud, n_legit = int((y == 1).sum()), int((y == 0).sum())

    Xo, yo = baselines.apply_imbalance(X, y, "oversample", 0)
    assert (yo == 1).sum() == (yo == 0).sum() == n_legit
    Xu, yu = baselines.apply_imbalance(X, y, "undersample", 0)
    assert (yu == 1).sum() == (yu == 0).sum() == n_fraud
    assert baselines.apply_imbalance(X, y, "class_weight", 0)[0] is X
    with pytest.raises(ValueError):
        baselines.apply_imbalance(X, y, "smote", 0)


def run(g, sp, tmp_path, model="lr", **kw):
    args = dict(base="local", aggregate=False, noise_kind="none", noise_frac=0.0,
                imbalance="class_weight", seed=0, out_dir=tmp_path / "preds")
    args.update(kw)
    return baselines.run_one(g, "elliptic", "temporal", sp, model, **args)


def test_run_one_writes_expected_files(ell, tmp_path):
    sp = splits.temporal_split(ell)
    summary = run(ell, sp, tmp_path)
    df = pd.read_csv(tmp_path / "preds" / f"{summary['name']}.csv.gz")
    assert list(df.columns) == ["node_id", "split", "time_step", "y_true", "y_score"]
    assert set(df["split"]) == {"val", "test"}
    assert len(df[df.split == "val"]) == len(sp["val"]) and len(df[df.split == "test"]) == len(sp["test"])
    assert df["y_score"].between(0, 1).all()
    assert set(df["node_id"]) .isdisjoint(set(sp["train"].tolist()))
    assert summary["params"]["C"] in baselines.PARAM_GRIDS["lr"]["C"]
    assert 0 <= summary["val_f1"] <= 1

    df_train = pd.read_csv(run_and_path(ell, sp, tmp_path, save_train=True, force=True))
    assert set(df_train["split"]) == {"train", "val", "test"}


def run_and_path(ell, sp, tmp_path, **kw):
    summary = run(ell, sp, tmp_path, **kw)
    return tmp_path / "preds" / f"{summary['name']}.csv.gz"


def test_run_one_skips_existing(ell, tmp_path):
    sp = splits.temporal_split(ell)
    first = run(ell, sp, tmp_path)
    again = run(ell, sp, tmp_path)
    assert again["seconds"] == first["seconds"]


def test_test_labels_never_influence_predictions(ell, tmp_path):
    sp = splits.temporal_split(ell)
    flipped_y = ell.y.copy()
    flipped_y[sp["test"]] = 1 - flipped_y[sp["test"]]
    flipped = ell.copy_with(y=flipped_y)

    for model, extra in [("lr", {}), ("rf", {}), ("lr", {"imbalance": "oversample"})]:
        a = run_and_path(ell, sp, tmp_path / "a", model=model, **extra)
        b = run_and_path(flipped, sp, tmp_path / "b", model=model, **extra)
        sa, sb = pd.read_csv(a), pd.read_csv(b)
        assert np.allclose(sa["y_score"], sb["y_score"])


def test_test_features_do_not_change_validation_predictions(ell, tmp_path):
    sp = splits.temporal_split(ell)
    x = ell.x.copy()
    x[sp["test"]] += 100.0
    changed = ell.copy_with(x=x)
    a = pd.read_csv(run_and_path(ell, sp, tmp_path / "a"))
    b = pd.read_csv(run_and_path(changed, sp, tmp_path / "b"))
    assert np.allclose(a[a.split == "val"]["y_score"], b[b.split == "val"]["y_score"])


def test_noise_and_aggregation_runs(ell, tmp_path):
    sp = splits.temporal_split(ell)
    s = run(ell, sp, tmp_path, aggregate=True, noise_kind="remove", noise_frac=0.2)
    assert s["features"] == "localagg" and s["noise"] == "remove20"
    s = run(ell, sp, tmp_path, model="majority")
    assert s["val_f1"] == 0.0


def test_graph_signal_is_used_by_aggregation(tmp_path):
    """Half the nodes carry the class signal, the rest are pure noise but link to same-class nodes."""
    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.2).astype(np.int8)
    informative = rng.random(n) < 0.5
    x = rng.standard_normal((n, 3)).astype(np.float32)
    x[informative, 0] += y[informative] * 3.0

    fraud, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    edges = np.concatenate(
        [np.stack([rng.choice(fraud, 6000), rng.choice(fraud, 6000)]),
         np.stack([rng.choice(legit, 6000), rng.choice(legit, 6000)])], axis=1)
    g = GraphData("toy", x, y, edges, ["f0", "f1", "f2"])
    sp = {"train": np.arange(0, 2400), "val": np.arange(2400, 3200), "test": np.arange(3200, n)}

    def go(aggregate, name):
        return baselines.run_one(g, "toy", "random", sp, "rf", "all", aggregate, "none", 0.0,
                                 "class_weight", 0, tmp_path / name)

    assert go(True, "agg")["val_pr_auc"] > go(False, "plain")["val_pr_auc"] + 0.03
