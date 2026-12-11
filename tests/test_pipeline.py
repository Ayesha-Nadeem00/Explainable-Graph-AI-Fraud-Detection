import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src import data, eda, preprocess, rings, splits, synthetic


@pytest.fixture
def ell(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    synthetic.write_synthetic_elliptic(raw / "elliptic", n_steps=49, per_step=250, seed=0)
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")
    return data.load_elliptic()


@pytest.fixture
def amz(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    synthetic.write_synthetic_amazon(raw / "amazon", n=1500, first_labelled=300)
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")
    return data.load_amazon(first_labelled=300)


def test_elliptic_loader_shapes_and_labels(ell):
    assert ell.x.shape[1] == 165
    assert ell.time_step.min() == 1 and ell.time_step.max() == 49
    assert set(np.unique(ell.y)) <= {-1, 0, 1}
    assert ell.edge_index.min() >= 0 and ell.edge_index.max() < ell.num_nodes
    assert eda.graph_stats(ell)["edges_crossing_time_steps"] == 0


def test_elliptic_labels_aligned_with_features(ell):
    # synthetic illicit nodes have shifted first features, so alignment errors show up here
    assert ell.x[ell.y == 1, :10].mean() > ell.x[ell.y == 0, :10].mean() + 1.0


def test_elliptic_cache_roundtrip(ell):
    again = data.load_elliptic(use_cache=True)
    assert np.array_equal(again.x, ell.x) and np.array_equal(again.edge_index, ell.edge_index)
    assert again.feature_names == ell.feature_names


def test_amazon_loader(amz):
    assert amz.x.shape[1] == 25
    assert (amz.y[:300] == -1).all()
    assert (amz.y[300:] >= 0).all()
    assert (amz.edge_index[0] != amz.edge_index[1]).all()
    assert amz.time_step is None


def test_temporal_split(ell):
    sp = splits.temporal_split(ell)
    splits.check_split(ell, sp)
    assert ell.time_step[sp["train"]].max() <= 34
    assert ell.time_step[sp["val"]].min() >= 35 and ell.time_step[sp["val"]].max() <= 41
    assert ell.time_step[sp["test"]].min() >= 42
    assert (ell.y[np.concatenate(list(sp.values()))] >= 0).all()


def test_random_split_matches_temporal_pool_and_sizes(ell):
    temporal = splits.temporal_split(ell)
    rnd = splits.random_split(ell, seed=1, like=temporal)
    splits.check_split(ell, rnd)
    for k in temporal:
        assert len(rnd[k]) == len(temporal[k])
    pool_t = np.sort(np.concatenate(list(temporal.values())))
    pool_r = np.sort(np.concatenate(list(rnd.values())))
    assert np.array_equal(pool_t, pool_r)
    rates = [(ell.y[rnd[k]] == 1).mean() for k in rnd]
    assert max(rates) - min(rates) < 0.03


def test_random_split_seed_behaviour(ell):
    temporal = splits.temporal_split(ell)
    a = splits.random_split(ell, 1, like=temporal)
    b = splits.random_split(ell, 1, like=temporal)
    c = splits.random_split(ell, 2, like=temporal)
    assert np.array_equal(a["train"], b["train"])
    assert not np.array_equal(a["train"], c["train"])


def test_split_save_load(ell, tmp_path):
    sp = splits.temporal_split(ell)
    splits.save_split(sp, tmp_path / "s.npz")
    back = splits.load_split(tmp_path / "s.npz")
    assert all(np.array_equal(sp[k], back[k]) for k in sp)


def test_scaler_uses_train_only(ell):
    sp = splits.temporal_split(ell)
    scaled, scaler = preprocess.scale_graph(ell, sp["train"])
    assert np.allclose(scaled.x[sp["train"]].mean(axis=0), 0, atol=1e-3)
    assert np.allclose(scaler.mean_, ell.x[sp["train"]].mean(axis=0), atol=1e-4)
    assert not np.allclose(scaled.x[sp["test"]].mean(axis=0), 0, atol=1e-3)


def test_inductive_edges(amz):
    sp = splits.random_split(amz, seed=0)
    sets = splits.inductive_edge_sets(amz, sp)
    train_nodes = set(sp["train"].tolist())
    assert all(s in train_nodes and d in train_nodes for s, d in sets["train"].T)
    allowed = train_nodes | set(sp["val"].tolist())
    assert all(s in allowed and d in allowed for s, d in sets["val"].T)
    assert sets["test"].shape == amz.edge_index.shape


def test_edges_up_to_step(ell):
    edges = splits.edges_up_to_step(ell, 10)
    assert ell.time_step[edges].max() <= 10


@pytest.fixture
def ring_cfg():
    return rings.RingConfig(n_rings=30, size_min=5, size_max=10, density=0.8,
                            feature_shift=1.0, feature_noise=0.5, camouflage_edges=3)


def test_rings_basic_structure(ell, ring_cfg):
    train = splits.temporal_split(ell)["train"]
    g2, rg = rings.inject_rings(ell, ring_cfg, seed=0, profile_idx=train)
    sizes = np.array([len(v) for v in rg.values()])
    assert len(rg) == 30 and sizes.min() >= 5 and sizes.max() <= 10
    assert g2.num_nodes == ell.num_nodes + sizes.sum()
    new_nodes = np.concatenate(list(rg.values()))
    assert (g2.y[new_nodes] == 1).all()
    assert (g2.ring_id[: ell.num_nodes] == -1).all()
    assert np.array_equal(g2.x[: ell.num_nodes], ell.x)
    assert g2.edge_index.max() < g2.num_nodes
    for nodes in rg.values():
        assert len(np.unique(g2.time_step[nodes])) == 1


def test_rings_connected_and_camouflage_targets(ell, ring_cfg):
    train = splits.temporal_split(ell)["train"]
    g2, rg = rings.inject_rings(ell, ring_cfg, seed=0, profile_idx=train)
    src, dst = g2.edge_index
    for r, nodes in rg.items():
        inside = (g2.ring_id[src] == r) & (g2.ring_id[dst] == r)
        local = {n: i for i, n in enumerate(nodes)}
        a = [local[s] for s in src[inside]]
        b = [local[d] for d in dst[inside]]
        comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(nodes),) * 2), directed=False)[0]
        assert comp == 1
        out = (g2.ring_id[src] == r) & (g2.ring_id[dst] == -1)
        targets = dst[out]
        assert (g2.y[targets] == 0).all()
        assert (g2.time_step[targets] == g2.time_step[nodes[0]]).all()


def test_rings_density_extremes(ell):
    train = splits.temporal_split(ell)["train"]
    full = rings.RingConfig(n_rings=10, density=1.0, camouflage_edges=0)
    g_full, rg_full = rings.inject_rings(ell, full, 0, train)
    assert np.allclose(rings.ring_report(g_full, rg_full)["internal_density"], 1.0)

    path = rings.RingConfig(n_rings=10, density=0.0, camouflage_edges=0)
    g_path, rg_path = rings.inject_rings(ell, path, 0, train)
    rep = rings.ring_report(g_path, rg_path)
    expected = 2 * (rep["size"] - 1) / (rep["size"] * (rep["size"] - 1))
    assert np.allclose(rep["internal_density"], expected)
    assert (rep["camouflage_edges"] == 0).all()


def test_rings_feature_profile_comes_from_train_rows(ell):
    train = splits.temporal_split(ell)["train"]
    cfg = rings.RingConfig(n_rings=5, feature_shift=1.0, feature_noise=0.0)
    g2, rg = rings.inject_rings(ell, cfg, 0, train)
    fraud_rows = {row.tobytes() for row in ell.x[train[ell.y[train] == 1]]}
    new = np.concatenate(list(rg.values()))
    assert all(row.tobytes() in fraud_rows for row in g2.x[new])

    cfg0 = rings.RingConfig(n_rings=5, feature_shift=0.0, feature_noise=0.0)
    g0, rg0 = rings.inject_rings(ell, cfg0, 0, train)
    legit_rows = {row.tobytes() for row in ell.x[train[ell.y[train] == 0]]}
    new0 = np.concatenate(list(rg0.values()))
    assert all(row.tobytes() in legit_rows for row in g0.x[new0])


def test_rings_deterministic_and_seed_sensitive(ell, ring_cfg):
    train = splits.temporal_split(ell)["train"]
    a, _ = rings.inject_rings(ell, ring_cfg, 0, train)
    b, _ = rings.inject_rings(ell, ring_cfg, 0, train)
    c, _ = rings.inject_rings(ell, ring_cfg, 1, train)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.edge_index, b.edge_index)
    assert not np.array_equal(a.edge_index, c.edge_index)


def test_rings_on_static_graph_and_errors(amz, ring_cfg):
    train = splits.random_split(amz, 0)["train"]
    g2, rg = rings.inject_rings(amz, ring_cfg, 0, train)
    assert g2.time_step is None and (g2.y[np.concatenate(list(rg.values()))] == 1).all()
    with pytest.raises(ValueError):
        rings.inject_rings(g2, ring_cfg, 0, train)
    with pytest.raises(ValueError):
        rings.RingConfig(density=1.5).validate()
    with pytest.raises(ValueError):
        rings.inject_rings(amz, ring_cfg, 0, np.flatnonzero(amz.y == 0)[:50])


def test_select_and_save_rings(ell, ring_cfg, tmp_path):
    sp = splits.temporal_split(ell)
    g2, rg = rings.inject_rings(ell, ring_cfg, 0, sp["train"])
    g_split = splits.temporal_split(g2)
    test_rings = rings.select_rings(rg, g_split["test"])
    assert all(g2.time_step[n[0]] >= 42 for n in test_rings.values())
    assert len(test_rings) > 0
    rings.save_rings(tmp_path / "r.json", rg, ring_cfg, 0)
    back, cfg, seed = rings.load_rings(tmp_path / "r.json")
    assert cfg == ring_cfg and seed == 0
    assert all(np.array_equal(rg[k], back[k]) for k in rg)


def test_graph_save_load_with_rings(ell, ring_cfg, tmp_path):
    g2, _ = rings.inject_rings(ell, ring_cfg, 0, splits.temporal_split(ell)["train"])
    data.save_graph(g2, tmp_path / "g.npz")
    back = data.load_graph(tmp_path / "g.npz")
    assert np.array_equal(back.ring_id, g2.ring_id) and np.array_equal(back.time_step, g2.time_step)
    assert back.name == g2.name


def test_eda_functions_run(ell):
    assert eda.class_summary(ell)["nodes"] == ell.num_nodes
    table = eda.per_step_table(ell)
    assert len(table) == 49
    stats = eda.graph_stats(ell)
    assert stats["nodes"] == ell.num_nodes and stats["self_loops"] >= 0
    assert len(eda.degree_by_class(ell)) == 3
    assert eda.feature_summary(ell)["features"] == 165


def test_draw_subgraph_smoke(ell, ring_cfg):
    import matplotlib

    matplotlib.use("Agg")
    from src import viz

    g2, rg = rings.inject_rings(ell, ring_cfg, 0, splits.temporal_split(ell)["train"])
    nodes = viz.with_neighbours(g2, rg[0])
    assert set(rg[0].tolist()) <= set(nodes.tolist())
    fig = viz.draw_subgraph(g2, nodes, highlight=rg[0], title="ring 0")
    assert fig is not None
