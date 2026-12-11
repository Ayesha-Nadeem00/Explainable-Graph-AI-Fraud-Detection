import numpy as np
from sklearn.preprocessing import StandardScaler

from .data import GraphData


def fit_scaler(x: np.ndarray, train_idx: np.ndarray) -> StandardScaler:
    """Scaler statistics come from training nodes only (SOP-8.1)."""
    return StandardScaler().fit(x[train_idx])


def apply_scaler(scaler: StandardScaler, x: np.ndarray) -> np.ndarray:
    return scaler.transform(x).astype(np.float32)


def scale_graph(g: GraphData, train_idx: np.ndarray):
    """Return a copy of g with scaled features, plus the fitted scaler."""
    scaler = fit_scaler(g.x, train_idx)
    return g.copy_with(x=apply_scaler(scaler, g.x)), scaler
