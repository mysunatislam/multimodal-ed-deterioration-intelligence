from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from .metrics import expected_calibration_error
from .utils import ensure_dir, to_jsonable, write_json


EPS = 1e-6


@dataclass
class FittedCalibrator:
    method: str
    model: Any | None = None

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.clip(np.asarray(probabilities, dtype=float), EPS, 1.0 - EPS)
        if self.method == "identity" or self.model is None:
            return probabilities
        if self.method == "platt":
            logits = _logit(probabilities).reshape(-1, 1)
            return self.model.predict_proba(logits)[:, 1]
        if self.method == "isotonic":
            return self.model.predict(probabilities)
        raise ValueError(f"Unknown calibrator method: {self.method}")


def _logit(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(probabilities, EPS, 1.0 - EPS)
    return np.log(probabilities / (1.0 - probabilities))


def target_names_from_predictions(df: pd.DataFrame) -> list[str]:
    return [column.removeprefix("prob_") for column in df.columns if column.startswith("prob_")]


def arrays_from_predictions(
    df: pd.DataFrame, target_names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = df[[f"prob_{target}" for target in target_names]].to_numpy(dtype=float)
    labels = df[[f"label_{target}" for target in target_names]].to_numpy(dtype=float).copy()
    masks = df[[f"mask_{target}" for target in target_names]].to_numpy(dtype=float)
    labels[masks < 0.5] = np.nan
    return labels, probs, masks


def fit_calibrator(y_true: np.ndarray, y_prob: np.ndarray, method: str = "auto") -> FittedCalibrator:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y = y_true[valid].astype(int)
    p = np.clip(y_prob[valid], EPS, 1.0 - EPS)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return FittedCalibrator("identity")

    candidates: list[FittedCalibrator] = []
    if method in {"auto", "identity"}:
        candidates.append(FittedCalibrator("identity"))
    if method in {"auto", "platt"}:
        platt = LogisticRegression(solver="lbfgs")
        platt.fit(_logit(p).reshape(-1, 1), y)
        candidates.append(FittedCalibrator("platt", platt))
    if method in {"auto", "isotonic"}:
        isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        isotonic.fit(p, y)
        candidates.append(FittedCalibrator("isotonic", isotonic))

    if method != "auto":
        return candidates[-1]

    def score(calibrator: FittedCalibrator) -> float:
        calibrated = calibrator.predict(p)
        return float(brier_score_loss(y, calibrated))

    return min(candidates, key=score)


def binary_operating_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y = y_true[valid].astype(int)
    p = y_prob[valid]
    if len(y) == 0:
        return {
            "n": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "sensitivity": np.nan,
            "specificity": np.nan,
            "ppv": np.nan,
            "npv": np.nan,
            "f1": np.nan,
            "accuracy": np.nan,
            "predicted_positive_rate": np.nan,
        }

    pred = (p >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    accuracy = (tp + tn) / len(y)
    return {
        "n": int(len(y)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "predicted_positive_rate": float(np.mean(pred)),
    }


def choose_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    specificity_targets: list[float],
) -> list[dict[str, float | str]]:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y = y_true[valid].astype(int)
    p = y_prob[valid]
    if len(y) == 0:
        return []

    candidates = np.unique(np.concatenate([[0.0, 1.0 + EPS], p]))
    rows = []
    scored = []
    for threshold in candidates:
        metrics = binary_operating_metrics(y, p, float(threshold))
        scored.append((float(threshold), metrics))

    for specificity in specificity_targets:
        valid_specificity = [
            (threshold, metrics)
            for threshold, metrics in scored
            if np.isfinite(metrics["specificity"]) and metrics["specificity"] >= specificity
        ]
        if valid_specificity:
            threshold, metrics = max(
                valid_specificity,
                key=lambda item: (
                    -np.inf if not np.isfinite(item[1]["sensitivity"]) else item[1]["sensitivity"],
                    -item[0],
                ),
            )
        else:
            threshold, metrics = 1.0 + EPS, binary_operating_metrics(y, p, 1.0 + EPS)
        rows.append(
            {
                "operating_point": f"specificity_{specificity:.2f}",
                "threshold": threshold,
                "target_specificity": specificity,
                **metrics,
            }
        )

    threshold, metrics = max(
        scored,
        key=lambda item: -np.inf if not np.isfinite(item[1]["f1"]) else item[1]["f1"],
    )
    rows.append({"operating_point": "max_f1", "threshold": threshold, "target_specificity": np.nan, **metrics})

    threshold, metrics = max(
        scored,
        key=lambda item: (
            -np.inf
            if not np.isfinite(item[1]["sensitivity"]) or not np.isfinite(item[1]["specificity"])
            else item[1]["sensitivity"] + item[1]["specificity"] - 1.0
        ),
    )
    rows.append(
        {"operating_point": "max_youden", "threshold": threshold, "target_specificity": np.nan, **metrics}
    )
    return rows


def reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target: str,
    split: str,
    probability_type: str,
    bins: int = 10,
) -> list[dict[str, float | str]]:
    valid = np.isfinite(y_true) & np.isfinite(y_prob)
    y = y_true[valid].astype(int)
    p = np.clip(y_prob[valid], 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for bin_index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = (p >= low) & (p < high)
        if high == 1.0:
            in_bin = (p >= low) & (p <= high)
        rows.append(
            {
                "split": split,
                "target": target,
                "probability_type": probability_type,
                "bin": bin_index,
                "bin_low": float(low),
                "bin_high": float(high),
                "n": int(in_bin.sum()),
                "mean_probability": float(np.mean(p[in_bin])) if np.any(in_bin) else np.nan,
                "observed_rate": float(np.mean(y[in_bin])) if np.any(in_bin) else np.nan,
            }
        )
    return rows


def _plot_reliability(reliability: pd.DataFrame, output_path: Path) -> None:
    if reliability.empty:
        return
    aggregate = (
        reliability.groupby(["split", "probability_type", "bin"], as_index=False)
        .agg(
            n=("n", "sum"),
            mean_probability=("mean_probability", "mean"),
            observed_rate=("observed_rate", "mean"),
        )
        .dropna(subset=["mean_probability", "observed_rate"])
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for (split, probability_type), group in aggregate.groupby(["split", "probability_type"]):
        ax.plot(
            group["mean_probability"],
            group["observed_rate"],
            marker="o",
            label=f"{split} {probability_type}",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed event rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _target_metric_rows(
    target_names: list[str],
    labels: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    masks: np.ndarray,
    split: str,
) -> list[dict[str, Any]]:
    rows = []
    for idx, target in enumerate(target_names):
        valid = masks[:, idx].astype(bool) & np.isfinite(labels[:, idx])
        y = labels[valid, idx].astype(int)
        raw_p = raw[valid, idx]
        cal_p = calibrated[valid, idx]
        row = {
            "split": split,
            "target": target,
            "n": int(len(y)),
            "raw_brier": np.nan,
            "calibrated_brier": np.nan,
            "raw_ece": np.nan,
            "calibrated_ece": np.nan,
        }
        if len(y) > 0:
            row["raw_brier"] = float(brier_score_loss(y, raw_p))
            row["calibrated_brier"] = float(brier_score_loss(y, cal_p))
            row["raw_ece"] = expected_calibration_error(y, raw_p)
            row["calibrated_ece"] = expected_calibration_error(y, cal_p)
        rows.append(row)
    return rows


def calibrate_predictions(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    method: str,
    specificity_targets: list[float],
    bins: int,
) -> dict[str, Any]:
    target_names = target_names_from_predictions(val_df)
    if target_names != target_names_from_predictions(test_df):
        raise ValueError("Validation and test prediction files have different target columns.")

    val_labels, val_raw, val_masks = arrays_from_predictions(val_df, target_names)
    test_labels, test_raw, test_masks = arrays_from_predictions(test_df, target_names)
    val_calibrated = np.zeros_like(val_raw)
    test_calibrated = np.zeros_like(test_raw)
    calibration_rows = []
    threshold_rows = []
    test_threshold_rows = []
    reliability_rows = []

    for idx, target in enumerate(target_names):
        calibrator = fit_calibrator(val_labels[:, idx], val_raw[:, idx], method=method)
        val_calibrated[:, idx] = calibrator.predict(val_raw[:, idx])
        test_calibrated[:, idx] = calibrator.predict(test_raw[:, idx])

        valid_val = val_masks[:, idx].astype(bool) & np.isfinite(val_labels[:, idx])
        y_val = val_labels[valid_val, idx].astype(int)
        raw_val = val_raw[valid_val, idx]
        cal_val = val_calibrated[valid_val, idx]
        calibration_rows.append(
            {
                "target": target,
                "method": calibrator.method,
                "validation_n": int(len(y_val)),
                "validation_raw_brier": float(brier_score_loss(y_val, raw_val)) if len(y_val) else np.nan,
                "validation_calibrated_brier": float(brier_score_loss(y_val, cal_val))
                if len(y_val)
                else np.nan,
                "validation_raw_ece": expected_calibration_error(y_val, raw_val) if len(y_val) else np.nan,
                "validation_calibrated_ece": expected_calibration_error(y_val, cal_val)
                if len(y_val)
                else np.nan,
            }
        )

        for row in choose_thresholds(val_labels[:, idx], val_calibrated[:, idx], specificity_targets):
            threshold_row = {"target": target, **row}
            threshold_rows.append(threshold_row)
            test_metrics = binary_operating_metrics(test_labels[:, idx], test_calibrated[:, idx], row["threshold"])
            test_threshold_rows.append(
                {
                    "target": target,
                    "operating_point": row["operating_point"],
                    "threshold": row["threshold"],
                    **test_metrics,
                }
            )

        reliability_rows.extend(
            reliability_bins(val_labels[:, idx], val_raw[:, idx], target, "validation", "raw", bins)
        )
        reliability_rows.extend(
            reliability_bins(val_labels[:, idx], val_calibrated[:, idx], target, "validation", "calibrated", bins)
        )
        reliability_rows.extend(reliability_bins(test_labels[:, idx], test_raw[:, idx], target, "test", "raw", bins))
        reliability_rows.extend(
            reliability_bins(test_labels[:, idx], test_calibrated[:, idx], target, "test", "calibrated", bins)
        )

    return {
        "target_names": target_names,
        "val_calibrated": val_calibrated,
        "test_calibrated": test_calibrated,
        "calibration": pd.DataFrame(calibration_rows),
        "thresholds": pd.DataFrame(threshold_rows),
        "test_operating_points": pd.DataFrame(test_threshold_rows),
        "reliability": pd.DataFrame(reliability_rows),
        "validation_metrics": pd.DataFrame(
            _target_metric_rows(target_names, val_labels, val_raw, val_calibrated, val_masks, "validation")
        ),
        "test_metrics": pd.DataFrame(
            _target_metric_rows(target_names, test_labels, test_raw, test_calibrated, test_masks, "test")
        ),
    }


def _write_calibrated_predictions(
    df: pd.DataFrame,
    target_names: list[str],
    calibrated: np.ndarray,
    output_path: Path,
) -> None:
    out = df.copy()
    for idx, target in enumerate(target_names):
        out[f"calibrated_prob_{target}"] = calibrated[:, idx]
    out.to_csv(output_path, index=False)


def _summary(calibration_result: dict[str, Any]) -> dict[str, Any]:
    validation_metrics = calibration_result["validation_metrics"]
    test_metrics = calibration_result["test_metrics"]
    return {
        "validation_macro_raw_brier": float(np.nanmean(validation_metrics["raw_brier"])),
        "validation_macro_calibrated_brier": float(np.nanmean(validation_metrics["calibrated_brier"])),
        "validation_macro_raw_ece": float(np.nanmean(validation_metrics["raw_ece"])),
        "validation_macro_calibrated_ece": float(np.nanmean(validation_metrics["calibrated_ece"])),
        "test_macro_raw_brier": float(np.nanmean(test_metrics["raw_brier"])),
        "test_macro_calibrated_brier": float(np.nanmean(test_metrics["calibrated_brier"])),
        "test_macro_raw_ece": float(np.nanmean(test_metrics["raw_ece"])),
        "test_macro_calibrated_ece": float(np.nanmean(test_metrics["calibrated_ece"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate risks and choose clinical thresholds.")
    parser.add_argument("--val-dir", required=True, help="Validation evaluation directory.")
    parser.add_argument("--test-dir", required=True, help="Test evaluation directory.")
    parser.add_argument("--output-dir", required=True, help="Output calibration directory.")
    parser.add_argument("--method", choices=["auto", "identity", "platt", "isotonic"], default="auto")
    parser.add_argument("--specificities", nargs="+", type=float, default=[0.90, 0.95])
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    val_dir = Path(args.val_dir)
    test_dir = Path(args.test_dir)
    output_dir = ensure_dir(args.output_dir)
    val_df = pd.read_csv(val_dir / "predictions.csv")
    test_df = pd.read_csv(test_dir / "predictions.csv")

    result = calibrate_predictions(
        val_df=val_df,
        test_df=test_df,
        method=args.method,
        specificity_targets=args.specificities,
        bins=args.bins,
    )
    result["calibration"].to_csv(output_dir / "calibration_by_target.csv", index=False)
    result["thresholds"].to_csv(output_dir / "validation_thresholds.csv", index=False)
    result["test_operating_points"].to_csv(output_dir / "test_operating_points.csv", index=False)
    result["reliability"].to_csv(output_dir / "reliability_bins.csv", index=False)
    result["validation_metrics"].to_csv(output_dir / "validation_calibration_metrics.csv", index=False)
    result["test_metrics"].to_csv(output_dir / "test_calibration_metrics.csv", index=False)
    _write_calibrated_predictions(
        val_df, result["target_names"], result["val_calibrated"], output_dir / "validation_calibrated_predictions.csv"
    )
    _write_calibrated_predictions(
        test_df, result["target_names"], result["test_calibrated"], output_dir / "test_calibrated_predictions.csv"
    )
    _plot_reliability(result["reliability"], output_dir / "reliability.png")

    summary = {
        "method": args.method,
        "specificities": args.specificities,
        "bins": args.bins,
        **_summary(result),
    }
    write_json(to_jsonable(summary), output_dir / "calibration_summary.json")
    print(f"test_macro_raw_brier={summary['test_macro_raw_brier']:.4f}")
    print(f"test_macro_calibrated_brier={summary['test_macro_calibrated_brier']:.4f}")
    print(f"test_macro_raw_ece={summary['test_macro_raw_ece']:.4f}")
    print(f"test_macro_calibrated_ece={summary['test_macro_calibrated_ece']:.4f}")
    print(f"Wrote calibration artifacts to {output_dir}")


if __name__ == "__main__":
    main()
