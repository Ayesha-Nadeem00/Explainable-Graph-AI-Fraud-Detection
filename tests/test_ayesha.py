import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from metrics import best_threshold, fraud_f1, pr_auc
from rings_demo import inject_rings, RingConfig
import explain_scoring as sc
from io_utils import parse_name


def test_metrics_range():
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 500); s = rng.random(500)
    thr = best_threshold(y, s)
    assert 0 <= fraud_f1(y, s, thr) <= 1 and 0 <= pr_auc(y, s) <= 1


def test_parse_name():
    m = parse_name("elliptic_temporal_rf_localagg_remove20_class_weight_seed0.csv.gz")
    assert (m["dataset"], m["split"], m["model"], m["features"], m["noise"], m["imbalance"], m["seed"]) == \
        ("elliptic", "temporal", "rf", "localagg", "remove20", "class_weight", 0)
    assert parse_name("not_a_valid_name.csv.gz") is None


def test_rings():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 8)).astype(np.float32); y = rng.integers(0, 2, 300)
    ei = rng.integers(0, 300, (2, 900))
    cfg = RingConfig(n_rings=5, size_min=5, size_max=7)
    g = inject_rings(x, ei, y, cfg, seed=1)
    assert len(g.rings) == 5 and all(5 <= len(r) <= 7 for r in g.rings)
    assert g.x.shape[0] == g.y.shape[0] == 300 + sum(map(len, g.rings))
    assert (g.y[300:] == 1).all() and g.edge_index.max() < g.x.shape[0]
    g2 = inject_rings(x, ei, y, cfg, seed=1)
    assert np.array_equal(g.edge_index, g2.edge_index)          # reproducible
    # every ring is connected internally
    import networkx as nx
    G = nx.Graph(); G.add_edges_from(g.edge_index.T.tolist())
    for r in g.rings: assert nx.is_connected(G.subgraph(r))


def test_scoring():
    ring = [10, 11, 12, 13]
    assert sc.recall_at_k([10, 11, 99, 98], ring) == 0.5
    assert sc.precision_at_k([10, 11, 99, 98], ring, 2) == 1.0
    assert sc.jaccard([1, 2, 3], [2, 3, 4]) == 0.5
    assert sc.mean_pairwise_jaccard([[1, 2], [1, 2], [1, 2]]) == 1.0
    deg = np.array([5, 1, 9, 3]); assert list(sc.degree_baseline([0, 1, 2, 3], deg, 2)) == [2, 0]


def test_summarize():
    recs = [dict(seed=s, node_id=n, recall=0.8, precision=0.8, recall_random=0.2, recall_degree=0.3, precision_random=0.2,
                 precision_degree=0.3, fid_plus=0.3, fid_minus=0.1, sparsity=0.9, score=0.9) for s in range(3) for n in range(4)]
    out = sc.summarize(recs, {n: 0.7 for n in range(4)})
    assert out["o5_recall_ok"] and out["o5_stability_ok"] and out["n_nodes"] == 4
