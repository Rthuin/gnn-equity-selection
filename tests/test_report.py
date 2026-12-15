"""Report generator test: runs against the current results/ artifacts."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from make_progress_report_2 import build_report  # noqa: E402

SEP_ROW = re.compile(r"^\|[:\-\s|]+\|$")


def test_report_builds_from_current_results(tmp_path: Path):
    out = tmp_path / "progress_report_2.md"
    out.write_text(build_report(), encoding="utf-8")
    assert out.exists()
    lines = out.read_text(encoding="utf-8").splitlines()
    # a markdown table = a separator row directly under a header row
    n_tables = sum(
        1
        for i in range(1, len(lines))
        if SEP_ROW.match(lines[i]) and lines[i - 1].startswith("|")
    )
    assert n_tables >= 2, f"expected >=2 markdown tables, found {n_tables}"
    # the three figures are embedded
    for fig in ("ic_over_time.png", "cumulative_curves.png", "arm_comparison.png"):
        assert fig in out.read_text(encoding="utf-8")
