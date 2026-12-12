"""Torch-free scoring of explanations against planted ring ground truth."""
import numpy as np


def recall_at_k(ranked, ring, k=None):
    k = k or len(ring)
    return len(set(map(int, ranked[:k])) & set(map(int, ring))) / max(len(ring), 1)


def precision_at_k(ranked, ring, k=None):
    k = k or len(ring)
    return len(set(map(int, ranked[:k])) & set(map(int, ring))) / max(k, 1)


def jaccard(a, b):
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / max(len(a | b), 1)


def mean_pairwise_jaccard(lists):
    """Stability: mean Jaccard over all pairs of top-k lists (one per seed)."""
    vals = [jaccard(lists[i], lists[j])
            for i in range(len(lists)) for j in range(i + 1, len(lists))]
    return float(np.mean(vals)) if vals else float("nan")


def random_baseline(candidates, k, rng):
    candidates = np.asarray(candidates)
    return rng.choice(candidates, size=min(k, len(candidates)), replace=False)


def degree_baseline(candidates, degrees, k):
    """The k candidate nodes with the highest degree."""
    candidates = np.asarray(candidates)
    order = np.argsort(-np.asarray(degrees)[candidates], kind="stable")
    return candidates[order[:k]]


def summarize(records, stability):
    """records: list of dict (one per node x seed). stability: dict node->mean pairwise Jaccard.
    Returns one summary dict (means; 'recall_seed_std' = std of per-seed mean recall)."""
    import pandas as pd
    df = pd.DataFrame(records)
    per_seed = df.groupby("seed")["recall"].mean()
    out = {c: float(df[c].mean()) for c in ["recall", "precision", "recall_random", "recall_degree",
                                           "precision_random", "precision_degree", "fid_plus",
                                           "fid_minus", "sparsity", "score"] if c in df}
    best_base = max(out["recall_random"], out["recall_degree"])
    out.update(n_nodes=int(df["node_id"].nunique()), n_seeds=int(df["seed"].nunique()),
               recall_seed_std=float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
               best_baseline_recall=best_base, recall_gain_vs_best_baseline=out["recall"] - best_base,
               jaccard_stability=float(pd.Series(stability).mean()) if stability else float("nan"),
               o5_recall_ok=bool(out["recall"] >= 0.60 and out["recall"] - best_base >= 0.15),
               o5_stability_ok=bool(stability and pd.Series(stability).mean() >= 0.50))
    return out


def sanity_check(ring, candidates, degrees, k=None, n_random=200, seed=0):
    """A 'perfect explainer' (true ring members first) must score 1.0; random must score low.
    If this fails, the METRIC CODE has a bug. `candidates` = all nodes the explainer may pick from."""
    rng = np.random.default_rng(seed)
    ring = list(map(int, ring)); k = k or len(ring)
    cands = np.asarray(candidates)
    rest = [c for c in cands if int(c) not in set(ring)]
    perfect = ring + rest                                   # ring members ranked first
    rand = [recall_at_k(random_baseline(cands, k, rng), ring, k) for _ in range(n_random)]
    res = dict(perfect_recall=recall_at_k(perfect, ring, k), perfect_precision=precision_at_k(perfect, ring, k),
               random_recall=float(np.mean(rand)), degree_recall=recall_at_k(degree_baseline(cands, degrees, k), ring, k))
    assert res["perfect_recall"] == 1.0 and res["perfect_precision"] == 1.0, "perfect explainer must score 1.0"
    assert res["random_recall"] < 0.5, "random explainer scored too high: check the metric code"
    return res
