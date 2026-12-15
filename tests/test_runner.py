import json
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(PROJECT_ROOT))  # ensure scripts/ is importable


@pytest.mark.slow
def test_quick_run_produces_outputs(monkeypatch, tmp_path):
    """End-to-end smoke: main(['--quick']) writes all expected artifacts."""
    import scripts.run_experiments as runner

    outdir = tmp_path / "results"
    monkeypatch.setattr(runner, "RESULTS_DIR", outdir)

    rc = runner.main(["--quick"])
    assert rc == 0

    metrics = pd.read_csv(outdir / "metrics_summary.csv")
    assert len(metrics) > 0
    assert set(
        ["model", "arm", "graph_arm", "window",
         "ic_mean", "ic_t_stat", "ic_n", "spread_mean", "spread_sharpe"]
    ).issubset(metrics.columns)

    pred_files = list(outdir.glob("predictions_*.csv"))
    assert len(pred_files) >= 5

    for name in ("ic_over_time.png", "cumulative_curves.png", "arm_comparison.png"):
        assert (outdir / name).exists(), name

    config = json.loads((outdir / "run_config.json").read_text())
    assert config["quick"] is True
    from gnn_equity.backtest import SEED

    assert config["seed"] == SEED
