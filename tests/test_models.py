"""Tests for the model layer: one fit/predict protocol for all models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
import torch

from gnn_equity.graph import edges_from_returns
from gnn_equity.models import make_models

MODEL_NAMES = ["lasso", "ridge", "gb", "mlp", "gcn"]


def _make_data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = X[:, 0] + 0.1 * rng.normal(size=n)
    return X, y


def _edge_index(n: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    feats = pd.DataFrame(rng.normal(size=(30, n)))
    return edges_from_returns(feats.pct_change(), k=3)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_fit_predict_basic(name: str) -> None:
    X, y = _make_data()
    models = make_models(seed=0)
    assert set(models) == set(MODEL_NAMES)
    model = models[name]
    edge_index = _edge_index(len(X)) if name == "gcn" else None
    out = model.fit(X, y, edge_index=edge_index).predict(X, edge_index=edge_index)
    out = np.asarray(out).ravel()
    assert len(out) == len(X)
    rho = spearmanr(out, X[:, 0]).statistic
    assert rho > 0.5, f"{name}: spearman {rho}"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_determinism(name: str) -> None:
    X, y = _make_data()
    edge_index = _edge_index(len(X)) if name == "gcn" else None
    m1 = make_models(seed=3)[name].fit(X, y, edge_index=edge_index)
    p1 = np.asarray(m1.predict(X, edge_index=edge_index)).ravel()
    m2 = make_models(seed=3)[name].fit(X, y, edge_index=edge_index)
    p2 = np.asarray(m2.predict(X, edge_index=edge_index)).ravel()
    assert np.allclose(p1, p2, equal_nan=True)
