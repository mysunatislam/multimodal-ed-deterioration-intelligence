from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from .config import load_config, save_config
from .data import MDSDataset, build_datasets
from .labels import label_names_from_columns
from .metrics import bootstrap_macro_ci, evaluate_predictions, subgroup_metrics
from .utils import ensure_dir, set_seed, to_jsonable, write_json


@dataclass
class TargetEstimator:
    model: Any | None
    constant_probability: float | None = None
    positive_class_index: int | None = 1

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.constant_probability is not None:
            return np.full(len(x), self.constant_probability, dtype=np.float32)
        if self.model is None:
            raise RuntimeError("TargetEstimator has neither a model nor a constant probability.")
        probs = self.model.predict_proba(x)
        if probs.shape[1] == 1:
            only_class = int(self.model.classes_[0])
            return np.ones(len(x), dtype=np.float32) if only_class == 1 else np.zeros(len(x), dtype=np.float32)
        if self.positive_class_index is not None:
            return probs[:, self.positive_class_index].astype(np.float32)
        class_positions = {int(cls): idx for idx, cls in enumerate(self.model.classes_)}
        return probs[:, class_positions.get(1, 0)].astype(np.float32)


def fit_tabular_logistic_baseline(
    dataset: MDSDataset,
    max_iter: int = 1000,
    seed: int = 42,
) -> list[TargetEstimator]:
    estimators: list[TargetEstimator] = []
    x = dataset.tabular
    targets = dataset.targets

    for target_idx in range(targets.shape[1]):
        y = targets[:, target_idx]
        valid = np.isfinite(y)
        y_valid = y[valid].astype(int)
        x_valid = x[valid]

        if len(y_valid) == 0:
            estimators.append(TargetEstimator(model=None, constant_probability=0.0))
            continue

        if len(np.unique(y_valid)) < 2:
            model = DummyClassifier(strategy="prior", random_state=seed)
            model.fit(x_valid, y_valid)
            estimators.append(TargetEstimator(model=model))
            continue

        model = LogisticRegression(
            class_weight="balanced",
            max_iter=max_iter,
            random_state=seed,
            solver="lbfgs",
        )
        model.fit(x_valid, y_valid)
        estimators.append(TargetEstimator(model=model))

    return estimators


def predict_tabular_baseline(estimators: list[TargetEstimator], dataset: MDSDataset) -> np.ndarray:
    predictions = [estimator.predict_proba(dataset.tabular) for estimator in estimators]
    return np.stack(predictions, axis=1).astype(np.float32)


def _labels_and_mask(dataset: MDSDataset) -> tuple[np.ndarray, np.ndarray]:
    labels = dataset.targets.copy()
    mask = np.isfinite(labels).astype(np.float32)
    labels[~np.isfinite(labels)] = 0.0
    return labels.astype(np.float32), mask


def evaluate_baseline_split(
    estimators: list[TargetEstimator],
    dataset: MDSDataset,
    target_names: list[str],
    specificity: float,
    bootstrap_iterations: int,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    y_true, mask = _labels_and_mask(dataset)
    y_prob = predict_tabular_baseline(estimators, dataset)
    by_target, summary = evaluate_predictions(y_true, y_prob, mask, target_names, specificity)
    bootstrap = {
        "macro_auroc": bootstrap_macro_ci(
            y_true,
            y_prob,
            mask,
            target_names,
            "auroc",
            specificity=specificity,
            n_iterations=bootstrap_iterations,
            seed=seed,
        ),
        "macro_average_precision": bootstrap_macro_ci(
            y_true,
            y_prob,
            mask,
            target_names,
            "average_precision",
            specificity=specificity,
            n_iterations=bootstrap_iterations,
            seed=seed + 1,
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    by_target.to_csv(output_dir / "metrics_by_target.csv", index=False)
    predictions = pd.DataFrame({"sample_index": np.arange(len(dataset))})
    for idx, name in enumerate(target_names):
        labels = y_true[:, idx].copy()
        labels[mask[:, idx] < 0.5] = np.nan
        predictions[f"prob_{name}"] = y_prob[:, idx]
        predictions[f"label_{name}"] = labels
        predictions[f"mask_{name}"] = mask[:, idx].astype(int)
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    subgroups = subgroup_metrics(dataset.df, y_true, y_prob, mask, target_names, specificity)
    if not subgroups.empty:
        subgroups.to_csv(output_dir / "subgroup_metrics.csv", index=False)

    report = {
        "split": output_dir.name.removeprefix("evaluation_"),
        "summary": summary,
        "bootstrap": bootstrap,
        "model": "tabular_logistic_regression",
    }
    write_json(to_jsonable(report), output_dir / "metrics_summary.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate tabular MDS-ED baselines.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Optional baseline output directory.")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    output_dir = ensure_dir(args.output_dir or Path(config["project"]["output_dir"]) / "baseline")
    save_config(config, output_dir / "config.yaml")

    baseline_config = dict(config)
    baseline_config["data"] = dict(config["data"])
    baseline_config["data"]["use_ecg"] = False

    bundle = build_datasets(baseline_config, fit_preprocessor=True)
    target_names = label_names_from_columns(bundle.target_columns, config["data"]["target_prefix"])
    estimators = fit_tabular_logistic_baseline(bundle.train, max_iter=args.max_iter, seed=seed)
    joblib.dump(
        {
            "estimators": estimators,
            "preprocessor": bundle.preprocessor,
            "target_columns": bundle.target_columns,
            "feature_columns": bundle.feature_columns,
            "target_names": target_names,
            "config": config,
        },
        output_dir / "tabular_logistic.joblib",
    )

    specificity = float(config["training"].get("threshold_specificity", 0.90))
    val_report = evaluate_baseline_split(
        estimators,
        bundle.val,
        target_names,
        specificity,
        args.bootstrap,
        seed,
        output_dir / "evaluation_val",
    )
    test_report = evaluate_baseline_split(
        estimators,
        bundle.test,
        target_names,
        specificity,
        args.bootstrap,
        seed + 7,
        output_dir / "evaluation_test",
    )

    write_json(
        to_jsonable({"validation": val_report, "test": test_report}),
        output_dir / "baseline_summary.json",
    )
    print(f"Saved baseline artifacts to {output_dir}")
    print(f"test_macro_auroc={test_report['summary'].get('macro_auroc', np.nan):.4f}")
    print(
        "test_macro_average_precision="
        f"{test_report['summary'].get('macro_average_precision', np.nan):.4f}"
    )


if __name__ == "__main__":
    main()
