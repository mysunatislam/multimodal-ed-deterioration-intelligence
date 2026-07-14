from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    if len(y_true) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        in_bin = (y_prob >= low) & (y_prob < high)
        if high == 1.0:
            in_bin = (y_prob >= low) & (y_prob <= high)
        if not np.any(in_bin):
            continue
        accuracy = np.mean(y_true[in_bin])
        confidence = np.mean(y_prob[in_bin])
        ece += np.mean(in_bin) * abs(accuracy - confidence)
    return float(ece)


def sensitivity_at_specificity(
    y_true: np.ndarray, y_prob: np.ndarray, specificity: float = 0.90
) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    specificities = 1.0 - fpr
    valid = specificities >= specificity
    if not np.any(valid):
        return float("nan")
    return float(np.max(tpr[valid]))


def _valid_target(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = mask.astype(bool) & np.isfinite(y_true) & np.isfinite(y_prob)
    return y_true[valid].astype(int), y_prob[valid]


def per_target_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    target_names: list[str],
    specificity: float = 0.90,
) -> pd.DataFrame:
    rows = []
    for target_idx, target_name in enumerate(target_names):
        yt, yp = _valid_target(y_true[:, target_idx], y_prob[:, target_idx], mask[:, target_idx])
        row = {
            "target": target_name,
            "n": int(len(yt)),
            "prevalence": float(np.mean(yt)) if len(yt) else np.nan,
            "auroc": np.nan,
            "average_precision": np.nan,
            "brier": np.nan,
            "ece": np.nan,
            f"sensitivity_at_{specificity:.2f}_specificity": np.nan,
        }
        if len(yt) > 0:
            row["brier"] = float(brier_score_loss(yt, yp))
            row["ece"] = expected_calibration_error(yt, yp)
        if len(np.unique(yt)) >= 2:
            row["auroc"] = float(roc_auc_score(yt, yp))
            row["average_precision"] = float(average_precision_score(yt, yp))
            row[f"sensitivity_at_{specificity:.2f}_specificity"] = sensitivity_at_specificity(
                yt, yp, specificity
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_metrics(by_target: pd.DataFrame) -> dict[str, float]:
    metric_columns = [
        column
        for column in by_target.columns
        if column not in {"target", "n"} and pd.api.types.is_numeric_dtype(by_target[column])
    ]
    summary = {}
    for column in metric_columns:
        summary[f"macro_{column}"] = float(np.nanmean(by_target[column].to_numpy(dtype=float)))
    return summary


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    target_names: list[str],
    specificity: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, float]]:
    by_target = per_target_metrics(y_true, y_prob, mask, target_names, specificity)
    return by_target, summarize_metrics(by_target)


def bootstrap_macro_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    target_names: list[str],
    metric: str,
    specificity: float = 0.90,
    n_iterations: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    if n == 0:
        return {"point": np.nan, "low": np.nan, "high": np.nan}

    _, point_summary = evaluate_predictions(y_true, y_prob, mask, target_names, specificity)
    key = f"macro_{metric}"
    point = point_summary.get(key, np.nan)
    values = []
    for _ in range(n_iterations):
        indices = rng.integers(0, n, n)
        _, summary = evaluate_predictions(
            y_true[indices], y_prob[indices], mask[indices], target_names, specificity
        )
        value = summary.get(key, np.nan)
        if np.isfinite(value):
            values.append(value)
    if not values:
        return {"point": float(point), "low": np.nan, "high": np.nan}
    low, high = np.percentile(values, [2.5, 97.5])
    return {"point": float(point), "low": float(low), "high": float(high)}


def subgroup_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    target_names: list[str],
    specificity: float = 0.90,
) -> pd.DataFrame:
    candidate_columns = [
        "demographics_gender",
        "general_race",
        "race_mapped",
        "demographics_ethnicity",
    ]
    rows = []
    for column in candidate_columns:
        if column not in df.columns:
            continue
        values = df[column].fillna("missing")
        unique = values.unique()
        if len(unique) > 12:
            continue
        for group in unique:
            indices = np.where(values.to_numpy() == group)[0]
            if len(indices) < 10:
                continue
            _, summary = evaluate_predictions(
                y_true[indices], y_prob[indices], mask[indices], target_names, specificity
            )
            rows.append({"column": column, "group": str(group), "n": int(len(indices)), **summary})
    return pd.DataFrame(rows)
