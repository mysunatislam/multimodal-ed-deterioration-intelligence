from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from .utils import ensure_dir


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_run(name: str, evaluation_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    summary_path = evaluation_dir / "metrics_summary.json"
    target_path = evaluation_dir / "metrics_by_target.csv"
    if not summary_path.exists() or not target_path.exists():
        raise FileNotFoundError(f"Missing evaluation files in {evaluation_dir}")
    summary = _read_json(summary_path)
    by_target = pd.read_csv(target_path)
    by_target["run"] = name
    return summary, by_target


def _comparison_frame(runs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for run_name, report in runs.items():
        summary = report.get("summary", {})
        bootstrap = report.get("bootstrap", {})
        rows.append(
            {
                "run": run_name,
                "macro_auroc": summary.get("macro_auroc"),
                "macro_auroc_low": bootstrap.get("macro_auroc", {}).get("low"),
                "macro_auroc_high": bootstrap.get("macro_auroc", {}).get("high"),
                "macro_average_precision": summary.get("macro_average_precision"),
                "macro_average_precision_low": bootstrap.get("macro_average_precision", {}).get("low"),
                "macro_average_precision_high": bootstrap.get("macro_average_precision", {}).get("high"),
                "macro_brier": summary.get("macro_brier"),
                "macro_ece": summary.get("macro_ece"),
                "macro_sensitivity_at_0.90_specificity": summary.get(
                    "macro_sensitivity_at_0.90_specificity"
                ),
            }
        )
    return pd.DataFrame(rows)


def _plot_macro_metrics(comparison: pd.DataFrame, output_path: Path) -> None:
    metrics = ["macro_auroc", "macro_average_precision", "macro_brier", "macro_ece"]
    plot_df = comparison.melt(id_vars="run", value_vars=metrics, var_name="metric", value_name="value")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for idx, metric in enumerate(metrics):
        sub = plot_df[plot_df["metric"] == metric]
        ax.bar(
            [idx + offset * 0.28 for offset in range(len(sub))],
            sub["value"],
            width=0.26,
            label=None,
        )
    ax.clear()
    pivot = plot_df.pivot(index="metric", columns="run", values="value").loc[metrics]
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(bottom=0)
    ax.legend(title="Run")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_target_auroc(by_target: pd.DataFrame, output_path: Path) -> None:
    if "auroc" not in by_target.columns:
        return
    pivot = by_target.pivot_table(index="target", columns="run", values="auroc")
    pivot = pivot.sort_values(pivot.columns[-1], ascending=False)
    fig_height = max(5.0, 0.26 * len(pivot))
    fig, ax = plt.subplots(figsize=(9, fig_height))
    pivot.plot(kind="barh", ax=ax)
    ax.invert_yaxis()
    ax.set_xlabel("AUROC")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    ax.legend(title="Run")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _markdown_table(df: pd.DataFrame) -> str:
    rounded = df.round(4).fillna("")
    headers = list(rounded.columns)
    rows = ["| " + " | ".join(headers) + " |"]
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in rounded.iterrows():
        rows.append("| " + " | ".join(str(row[column]) for column in headers) + " |")
    return "\n".join(rows)


def build_report(
    advanced_dir: Path,
    baseline_dir: Path | None,
    output_dir: Path,
    title: str,
    advanced_name: str = "advanced_model",
) -> Path:
    output_dir = ensure_dir(output_dir)
    runs: dict[str, dict[str, Any]] = {}
    target_frames = []

    advanced_summary, advanced_targets = _load_run(advanced_name, advanced_dir)
    runs[advanced_name] = advanced_summary
    target_frames.append(advanced_targets)

    if baseline_dir is not None and baseline_dir.exists():
        baseline_summary, baseline_targets = _load_run("tabular_logistic", baseline_dir)
        runs["tabular_logistic"] = baseline_summary
        target_frames.append(baseline_targets)

    comparison = _comparison_frame(runs)
    by_target = pd.concat(target_frames, ignore_index=True)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    by_target.to_csv(output_dir / "target_metrics_long.csv", index=False)

    _plot_macro_metrics(comparison, output_dir / "macro_metrics.png")
    _plot_target_auroc(by_target, output_dir / "target_auroc.png")

    report_path = output_dir / "portfolio_report.md"
    lines = [
        f"# {title}",
        "",
        "## Model Comparison",
        "",
        _markdown_table(comparison),
        "",
        "## Generated Figures",
        "",
        "- `macro_metrics.png`: macro validation metrics across runs.",
        "- `target_auroc.png`: per-target AUROC comparison.",
        "",
        "## Validation Notes",
        "",
        "- Missing labels are masked from metrics.",
        "- Bootstrap intervals are patient-level resamples of the evaluated split.",
        "- Smoke-data numbers are for pipeline validation only, not clinical evidence.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a portfolio validation report.")
    parser.add_argument("--advanced-dir", required=True, help="Advanced model evaluation directory.")
    parser.add_argument("--baseline-dir", default=None, help="Baseline evaluation directory.")
    parser.add_argument("--output-dir", default="reports/smoke", help="Output report directory.")
    parser.add_argument("--title", default="MDS-ED Deterioration Prediction Report")
    parser.add_argument("--advanced-name", default="advanced_model")
    args = parser.parse_args()

    report_path = build_report(
        advanced_dir=Path(args.advanced_dir),
        baseline_dir=Path(args.baseline_dir) if args.baseline_dir else None,
        output_dir=Path(args.output_dir),
        title=args.title,
        advanced_name=args.advanced_name,
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
