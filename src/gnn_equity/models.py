"""Model layer: five regressors behind one fit/predict protocol.

Every model exposes::

    fit(X, y, edge_index=None) -> self
    predict(X, edge_index=None) -> np.ndarray   # len == len(X)

Graph-ignoring models accept and silently ignore ``edge_index``; only
:class:`GCNRegressor` uses it. Inputs are assumed to be already
standardized by the caller (the backtest does that); no model here
standardizes internally.

``lasso`` / ``ridge`` use small fixed alphas (chosen once on an internal
time-ordered validation split during development; kept fixed for
simplicity and determinism).
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.neural_network import MLPRegressor as SkMLPRegressor
import torch
from torch import nn
from torch_geometric.nn import GCNConv

__all__ = [
    "SklearnWrapper",
    "MLPRegressorWrapper",
    "GCNRegressor",
    "make_models",
]


class SklearnWrapper:
    """Thin adapter so sklearn estimators accept/ignore ``edge_index``."""

    def __init__(self, estimator) -> None:
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray, edge_index=None):  # noqa: ANN001
        self.estimator.fit(X, y)
        return self

    def predict(self, X: np.ndarray, edge_index=None) -> np.ndarray:  # noqa: ANN001
        return np.asarray(self.estimator.predict(X))


class MLPRegressorWrapper:
    """sklearn MLPRegressor (hidden (32, 16)) with early stopping.

    Uses sklearn's built-in ``early_stopping=True`` (internal random
    validation split). Seeding: ``random_state=seed`` covers weight init
    and the validation split shuffling, which is enough for identical
    predictions across repeated fits with the same seed.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.model = SkMLPRegressor(
            hidden_layer_sizes=(32, 16),
            early_stopping=True,
            n_iter_no_change=10,
            max_iter=300,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, edge_index=None):  # noqa: ANN001
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray, edge_index=None) -> np.ndarray:  # noqa: ANN001
        return np.asarray(self.model.predict(X))


class GCNRegressor:
    """2-layer GCN (in -> 16 -> 1) regressor on the correlation graph.

    Adam lr=1e-2, MSE loss on the (rank) target, at most ``max_epochs``
    epochs with early stopping on the last 20% of training rows
    (time-ordered: rows are assumed already sorted by date). The graph
    used at fit time is reused at predict time when ``edge_index`` is
    omitted. Standardization is the caller's job.
    """

    def __init__(self, seed: int = 0, max_epochs: int = 300, patience: int = 20) -> None:
        self.seed = seed
        self.max_epochs = max_epochs
        self.patience = patience
        self.model: nn.Module | None = None
        self._edge_index: torch.Tensor | None = None

    class _Net(nn.Module):
        def __init__(self, in_dim: int) -> None:
            super().__init__()
            self.conv1 = GCNConv(in_dim, 16)
            self.conv2 = GCNConv(16, 1)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            return self.conv2(torch.relu(self.conv1(x, edge_index)), edge_index)

    def _build(self, in_dim: int) -> nn.Module:
        torch.manual_seed(self.seed)
        return self._Net(in_dim)

    def fit(self, X: np.ndarray, y: np.ndarray, edge_index: torch.Tensor | None = None):  # noqa: ANN001
        if edge_index is None:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        self._edge_index = edge_index
        X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
        y_t = torch.as_tensor(np.asarray(y, dtype=np.float32)).ravel()

        n = len(X_t)
        n_val = max(1, int(0.2 * n))
        n_tr = n - n_val
        X_tr, X_val = X_t[:n_tr], X_t[n_tr:]
        y_tr, y_val = y_t[:n_tr], y_t[n_tr:]

        # Keep only edges whose endpoints fall inside each node subset.
        def _sub_edges(ei: torch.Tensor, size: int) -> torch.Tensor:
            mask = (ei[0] < size) & (ei[1] < size)
            return ei[:, mask]

        ei_tr = _sub_edges(edge_index, n_tr)
        in_val = (edge_index[0] >= n_tr) & (edge_index[0] < n) & (edge_index[1] >= n_tr) & (edge_index[1] < n)
        ei_val = edge_index[:, in_val] - n_tr

        self.model = self._build(X_t.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        epochs_since_best = 0
        for _ in range(self.max_epochs):
            self.model.train()
            opt.zero_grad()
            out = self.model(X_tr, ei_tr).ravel()
            loss = loss_fn(out, y_tr)
            loss.backward()
            opt.step()

            self.model.eval()
            with torch.no_grad():
                val = float(loss_fn(self.model(X_val, ei_val).ravel(), y_val))
            if val < best_val - 1e-7:
                best_val = val
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                epochs_since_best = 0
            else:
                epochs_since_best += 1
                if epochs_since_best >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray, edge_index: torch.Tensor | None = None) -> np.ndarray:  # noqa: ANN001
        assert self.model is not None, "fit must be called before predict"
        if edge_index is None:
            edge_index = self._edge_index
        X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
        self.model.eval()
        with torch.no_grad():
            out = self.model(X_t, edge_index).ravel()
        return out.cpu().numpy()


def make_models(seed: int = 0) -> dict[str, object]:
    """All five models with the common fit/predict interface."""
    return {
        "lasso": SklearnWrapper(Lasso(alpha=0.01, random_state=seed)),
        "ridge": SklearnWrapper(Ridge(alpha=1.0, random_state=seed)),
        "gb": SklearnWrapper(
            LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=15,
                seed=seed,
                verbose=-1,
            )
        ),
        "mlp": MLPRegressorWrapper(seed=seed),
        "gcn": GCNRegressor(seed=seed),
    }
