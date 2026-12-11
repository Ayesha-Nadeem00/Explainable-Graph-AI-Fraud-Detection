"""Fake data in the real file formats, for testing the code before the real download."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import savemat

from .data import ELLIPTIC_FILES, N_AGG, N_LOCAL


def write_synthetic_elliptic(folder, n_steps: int = 49, per_step: int = 250, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    n = n_steps * per_step
    tx_ids = rng.permutation(np.arange(n)) + 100_000_000
    step = np.repeat(np.arange(1, n_steps + 1), per_step)
    kind = rng.choice(["unknown", "1", "2"], size=n, p=[0.77, 0.04, 0.19])

    feats = rng.standard_normal((n, N_LOCAL + N_AGG)).astype(np.float32)
    feats[kind == "1", :10] += 1.5

    table = pd.DataFrame(feats)
    table.insert(0, "step", step)
    table.insert(0, "id", tx_ids)
    table.to_csv(folder / ELLIPTIC_FILES["features"], header=False, index=False)

    classes = pd.DataFrame({"txId": tx_ids, "class": kind}).sample(frac=1, random_state=seed)
    classes.to_csv(folder / ELLIPTIC_FILES["classes"], index=False)

    pairs = []
    for s in range(1, n_steps + 1):
        nodes = np.flatnonzero(step == s)
        a = rng.choice(nodes, int(1.2 * len(nodes)))
        b = rng.choice(nodes, int(1.2 * len(nodes)))
        pairs.append(np.stack([tx_ids[a], tx_ids[b]], axis=1))
    edges = pd.DataFrame(np.concatenate(pairs), columns=["txId1", "txId2"])
    edges.to_csv(folder / ELLIPTIC_FILES["edges"], index=False)


def write_synthetic_amazon(folder, n: int = 1500, first_labelled: int = 300, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    label = (rng.random(n) < 0.1).astype(np.int8)
    features = rng.standard_normal((n, 25))
    features[label == 1, :5] += 1.0

    a = rng.integers(0, n, 8 * n)
    b = rng.integers(0, n, 8 * n)
    adj = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    adj = ((adj + adj.T) > 0).astype(np.float64).tocsr()

    savemat(folder / "Amazon.mat", {"features": features, "label": label.reshape(1, -1), "homo": adj})
