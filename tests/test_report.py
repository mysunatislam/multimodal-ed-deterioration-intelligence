import json
from pathlib import Path

import pandas as pd

from mdsed.report import build_report


def _write_eval_dir(path: Path, auroc: float):
    path.mkdir(parents=True)
    (path / "metrics_summary.json").write_text(
        json.dumps(
            {
                "summary": {
                    "macro_auroc": auroc,
                    "macro_average_precision": 0.4,
                    "macro_brier": 0.2,
                    "macro_ece": 0.1,
                    "macro_sensitivity_at_0.90_specificity": 0.3,
                },
                "bootstrap": {
                    "macro_auroc": {"low": auroc - 0.1, "high": auroc + 0.1},
                    "macro_average_precision": {"low": 0.3, "high": 0.5},
                },
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "target": ["icu_24h", "mortality_7d"],
            "auroc": [auroc, auroc - 0.05],
            "average_precision": [0.4, 0.35],
        }
    ).to_csv(path / "metrics_by_target.csv", index=False)


def test_build_report_creates_markdown_and_comparison(tmp_path: Path):
    advanced = tmp_path / "advanced"
    baseline = tmp_path / "baseline"
    output = tmp_path / "report"
    _write_eval_dir(advanced, 0.7)
    _write_eval_dir(baseline, 0.6)

    report_path = build_report(advanced, baseline, output, "Test Report")

    assert report_path.exists()
    assert (output / "model_comparison.csv").exists()
    assert (output / "macro_metrics.png").exists()
    assert "Test Report" in report_path.read_text(encoding="utf-8")
