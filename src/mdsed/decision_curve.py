from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import ensure_dir, to_jsonable, write_json


def target_names_from_prediction_frame(df: pd.DataFrame, probability_kind: str = "auto") -> list[str]:
    if probability_kind in {"auto", "calibrated"}:
        calibrated = [
            column.removeprefix("calibrated_prob_")
            for column in df.columns
            if column.startswith("calibrated_prob_")
        ]
        if calibrated:
            return calibrated
        if probability_kind == "calibrated":
            raise ValueError("No calibrated_prob_* columns found.")

    raw = [column.removeprefix("prob_") for column in df.columns if column.startswith("prob_")]
    if not raw:
        raise ValueError("No probability columns found.")
    return raw


def probability_column(target: str, df: pd.DataFrame, probability_kind: str = "auto") -> str:
    calibrated = f"calibrated_prob_{target}"
    raw = f"prob_{target}"
    if probability_kind in {"auto", "calibrated"} and calibrated in df.columns:
        return calibrated
    if probability_kind == "calibrated":
        raise ValueError(f"Missing calibrated probability column: {calibrated}")
    if raw not in df.columns:
        raise ValueError(f"Missing probability column: {raw}")
    return raw


def binary_counts(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, int]:
    pred = (y_prob >= threshold).astype(int)
    return {
        "tp": int(np.sum((pred == 1) & (y_true == 1))),
        "fp": int(np.sum((pred == 1) & (y_true == 0))),
        "tn": int(np.sum((pred == 0) & (y_true == 0))),
        "fn": int(np.sum((pred == 0) & (y_true == 1))),
    }


def net_benefit(tp: int, fp: int, n: int, threshold: float) -> float:
    if n <= 0:
        return float("nan")
    odds = threshold / (1.0 - threshold)
    return float(tp / n - fp / n * odds)


def decision_curve_for_target(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target: str,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y = y_true[valid].astype(int)
    p = np.clip(y_prob[valid].astype(float), 0.0, 1.0)
    n = len(y)
    prevalence = float(np.mean(y)) if n else np.nan
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        counts = binary_counts(y, p, float(threshold)) if n else {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        model_nb = net_benefit(counts["tp"], counts["fp"], n, float(threshold))
        treat_all_nb = net_benefit(positives, negatives, n, float(threshold))
        treat_none_nb = 0.0
        for strategy, nb_value in [
            ("model", model_nb),
            ("treat_all", treat_all_nb),
            ("treat_none", treat_none_nb),
        ]:
            rows.append(
                {
                    "target": target,
                    "threshold": float(threshold),
                    "strategy": strategy,
                    "net_benefit": nb_value,
                    "standardized_net_benefit": float(nb_value / prevalence)
                    if prevalence and np.isfinite(nb_value)
                    else np.nan,
                    "n": n,
                    "prevalence": prevalence,
                    **counts,
                }
            )
    return pd.DataFrame(rows)


def build_decision_curves(
    predictions: pd.DataFrame,
    probability_kind: str,
    thresholds: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    targets = target_names_from_prediction_frame(predictions, probability_kind)
    frames = []
    for target in targets:
        label_col = f"label_{target}"
        mask_col = f"mask_{target}"
        prob_col = probability_column(target, predictions, probability_kind)
        labels = predictions[label_col].to_numpy(dtype=float).copy()
        probs = predictions[prob_col].to_numpy(dtype=float)
        if mask_col in predictions.columns:
            masks = predictions[mask_col].to_numpy(dtype=float)
            labels[masks < 0.5] = np.nan
        frames.append(decision_curve_for_target(labels, probs, target, thresholds))

    by_target = pd.concat(frames, ignore_index=True)
    macro = (
        by_target.groupby(["threshold", "strategy"], as_index=False)
        .agg(
            net_benefit=("net_benefit", "mean"),
            standardized_net_benefit=("standardized_net_benefit", "mean"),
            target_count=("target", "nunique"),
        )
        .sort_values(["strategy", "threshold"])
    )
    summary = summarize_clinical_utility(by_target)
    return by_target, macro, summary


def summarize_clinical_utility(by_target: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    for target, group in by_target.groupby("target"):
        pivot = group.pivot(index="threshold", columns="strategy", values="net_benefit")
        if "model" not in pivot:
            continue
        comparator = pivot[[column for column in ["treat_all", "treat_none"] if column in pivot]].max(axis=1)
        model = pivot["model"]
        useful = model > comparator
        best_threshold = float(model.idxmax())
        summaries.append(
            {
                "target": target,
                "best_threshold": best_threshold,
                "best_net_benefit": float(model.max()),
                "low_threshold_best": bool(best_threshold <= 0.02),
                "useful_threshold_min": float(model[useful].index.min()) if useful.any() else np.nan,
                "useful_threshold_max": float(model[useful].index.max()) if useful.any() else np.nan,
                "useful_threshold_count": int(useful.sum()),
                "prevalence": float(group["prevalence"].dropna().iloc[0])
                if group["prevalence"].notna().any()
                else np.nan,
                "n": int(group["n"].dropna().iloc[0]) if group["n"].notna().any() else 0,
            }
        )
    return pd.DataFrame(summaries).sort_values("best_net_benefit", ascending=False)


def _plot_macro_decision_curve(macro: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for strategy, group in macro.groupby("strategy"):
        ax.plot(group["threshold"], group["net_benefit"], label=strategy)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Risk threshold")
    ax.set_ylabel("Macro net benefit")
    ax.set_title("Decision Curve Analysis")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_top_target_curves(by_target: pd.DataFrame, summary: pd.DataFrame, output_path: Path, top_k: int = 6) -> None:
    if summary.empty:
        return
    targets = summary.head(top_k)["target"].tolist()
    filtered = by_target[(by_target["target"].isin(targets)) & (by_target["strategy"] == "model")]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for target, group in filtered.groupby("target"):
        ax.plot(group["threshold"], group["net_benefit"], label=target)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Risk threshold")
    ax.set_ylabel("Net benefit")
    ax.set_title("Top Target Model Net Benefit")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_markdown_report(
    summary: pd.DataFrame,
    probability_kind: str,
    thresholds: np.ndarray,
) -> str:
    lines = [
        "# Clinical Utility Report",
        "",
        f"Probability source: `{probability_kind}`",
        f"Threshold grid: `{thresholds.min():.2f}` to `{thresholds.max():.2f}`",
        "",
        "## Top Useful Targets",
        "",
    ]
    if summary.empty:
        lines.append("No target summaries were generated.")
    else:
        for _, row in summary.head(10).iterrows():
            low = row["useful_threshold_min"]
            high = row["useful_threshold_max"]
            useful_range = "none" if pd.isna(low) or pd.isna(high) else f"{low:.2f}-{high:.2f}"
            lines.append(
                f"- `{row['target']}`: best net benefit `{row['best_net_benefit']:.4f}` "
                f"at threshold `{row['best_threshold']:.2f}`; useful range `{useful_range}`"
            )
            if bool(row.get("low_threshold_best", False)):
                lines.append("  - Best threshold is very low; interpret against treat-all carefully.")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Net benefit compares model-guided action against treating everyone or treating no one.",
            "- Utility depends on the clinical action linked to the prediction threshold.",
            "- Smoke-data curves validate the pipeline only; real conclusions require MDS-ED.",
        ]
    )
    return "\n".join(lines)


def parse_threshold_grid(min_threshold: float, max_threshold: float, step: float) -> np.ndarray:
    if min_threshold <= 0 or max_threshold >= 1 or min_threshold >= max_threshold:
        raise ValueError("Thresholds must satisfy 0 < min < max < 1.")
    if step <= 0:
        raise ValueError("Threshold step must be positive.")
    values = np.arange(min_threshold, max_threshold + step / 2, step)
    return values[(values > 0) & (values < 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run decision curve analysis for model predictions.")
    parser.add_argument("--predictions", required=True, help="Predictions CSV with labels, masks, and risks.")
    parser.add_argument("--output-dir", required=True, help="Output directory for DCA artifacts.")
    parser.add_argument("--probability-kind", choices=["auto", "raw", "calibrated"], default="auto")
    parser.add_argument("--threshold-min", type=float, default=0.01)
    parser.add_argument("--threshold-max", type=float, default=0.50)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    thresholds = parse_threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)
    output_dir = ensure_dir(args.output_dir)
    by_target, macro, summary = build_decision_curves(
        predictions=predictions,
        probability_kind=args.probability_kind,
        thresholds=thresholds,
    )
    by_target.to_csv(output_dir / "decision_curve_by_target.csv", index=False)
    macro.to_csv(output_dir / "decision_curve_macro.csv", index=False)
    summary.to_csv(output_dir / "clinical_utility_summary.csv", index=False)
    _plot_macro_decision_curve(macro, output_dir / "decision_curve_macro.png")
    _plot_top_target_curves(by_target, summary, output_dir / "decision_curve_top_targets.png")
    (output_dir / "clinical_utility_report.md").write_text(
        build_markdown_report(summary, args.probability_kind, thresholds),
        encoding="utf-8",
    )
    write_json(
        to_jsonable(
            {
                "probability_kind": args.probability_kind,
                "threshold_min": float(thresholds.min()),
                "threshold_max": float(thresholds.max()),
                "threshold_step": args.threshold_step,
                "target_count": int(summary.shape[0]),
                "targets_with_useful_thresholds": int((summary["useful_threshold_count"] > 0).sum())
                if not summary.empty
                else 0,
            }
        ),
        output_dir / "clinical_utility_summary.json",
    )
    print(f"targets={len(summary)}")
    print(
        "targets_with_useful_thresholds="
        f"{int((summary['useful_threshold_count'] > 0).sum()) if not summary.empty else 0}"
    )
    print(f"Wrote decision curve artifacts to {output_dir}")


if __name__ == "__main__":
    main()
