from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .config import load_config
from .data import MDSDataset, build_datasets
from .labels import label_names_from_columns
from .metrics import evaluate_predictions
from .models import create_model
from .train import collect_predictions
from .utils import ensure_dir, get_device, set_seed, to_jsonable, write_json


ECG_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


class LeadOcclusionDataset(Dataset):
    def __init__(self, base: MDSDataset, lead_index: int):
        self.base = base
        self.lead_index = lead_index

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.base[index]
        sample = {key: value.clone() for key, value in sample.items()}
        if sample["ecg"].ndim == 2 and self.lead_index < sample["ecg"].shape[0]:
            sample["ecg"][self.lead_index, :] = 0.0
        return sample


def _torch_load(path: str | Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def subset_dataset(dataset: MDSDataset, max_samples: int | None, seed: int) -> MDSDataset:
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(dataset), size=max_samples, replace=False))
    return MDSDataset(
        df=dataset.df.iloc[indices].copy(),
        tabular=dataset.tabular[indices].copy(),
        targets=dataset.targets[indices].copy(),
        target_columns=dataset.target_columns,
        ecg_store=dataset.ecg_store,
        use_ecg=dataset.use_ecg,
    )


def clone_with_tabular(dataset: MDSDataset, tabular: np.ndarray) -> MDSDataset:
    return MDSDataset(
        df=dataset.df.copy(),
        tabular=tabular.astype(np.float32),
        targets=dataset.targets.copy(),
        target_columns=dataset.target_columns,
        ecg_store=dataset.ecg_store,
        use_ecg=dataset.use_ecg,
    )


def make_loader(dataset: Dataset, batch_size: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def metric_from_summary(summary: dict[str, float], metric: str) -> float:
    value = summary.get(metric)
    if value is None:
        raise KeyError(f"Metric {metric!r} not found in summary.")
    return float(value)


def score_dataset(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    target_names: list[str],
    batch_size: int,
    specificity: float,
    metric: str,
) -> tuple[float, dict[str, float]]:
    y_true, y_prob, mask, _ = collect_predictions(model, make_loader(dataset, batch_size), device)
    _, summary = evaluate_predictions(y_true, y_prob, mask, target_names, specificity)
    return metric_from_summary(summary, metric), summary


def tabular_permutation_importance(
    model: torch.nn.Module,
    dataset: MDSDataset,
    device: torch.device,
    target_names: list[str],
    feature_names: list[str],
    baseline_score: float,
    batch_size: int,
    specificity: float,
    metric: str,
    repeats: int,
    seed: int,
    max_features: int | None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    feature_indices = list(range(dataset.tabular.shape[1]))
    if max_features is not None and max_features > 0:
        variances = np.nanvar(dataset.tabular, axis=0)
        feature_indices = list(np.argsort(variances)[::-1][:max_features])

    rows = []
    for feature_idx in feature_indices:
        scores = []
        for _ in range(repeats):
            permuted = dataset.tabular.copy()
            permuted[:, feature_idx] = rng.permutation(permuted[:, feature_idx])
            perturbed = clone_with_tabular(dataset, permuted)
            score, _ = score_dataset(
                model, perturbed, device, target_names, batch_size, specificity, metric
            )
            scores.append(score)
        scores_np = np.asarray(scores, dtype=float)
        rows.append(
            {
                "feature": feature_names[feature_idx],
                "feature_index": feature_idx,
                "baseline_metric": baseline_score,
                "permuted_metric_mean": float(np.nanmean(scores_np)),
                "permuted_metric_std": float(np.nanstd(scores_np)),
                "importance": float(baseline_score - np.nanmean(scores_np)),
                "metric": metric,
                "repeats": repeats,
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def ecg_lead_occlusion_importance(
    model: torch.nn.Module,
    dataset: MDSDataset,
    device: torch.device,
    target_names: list[str],
    baseline_score: float,
    batch_size: int,
    specificity: float,
    metric: str,
) -> pd.DataFrame:
    if not dataset.use_ecg:
        return pd.DataFrame()

    rows = []
    for lead_index in range(min(12, int(dataset[0]["ecg"].shape[0]))):
        occluded = LeadOcclusionDataset(dataset, lead_index)
        score, _ = score_dataset(model, occluded, device, target_names, batch_size, specificity, metric)
        rows.append(
            {
                "lead": ECG_LEADS[lead_index] if lead_index < len(ECG_LEADS) else f"lead_{lead_index}",
                "lead_index": lead_index,
                "baseline_metric": baseline_score,
                "occluded_metric": score,
                "importance": float(baseline_score - score),
                "metric": metric,
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def _plot_importance(df: pd.DataFrame, label_column: str, output_path: Path, title: str) -> None:
    if df.empty:
        return
    plot_df = df.sort_values("importance", ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.32 * len(plot_df))))
    ax.barh(plot_df[label_column], plot_df["importance"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Metric drop after perturbation")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _write_markdown_report(
    output_dir: Path,
    metric: str,
    baseline_score: float,
    tabular: pd.DataFrame,
    leads: pd.DataFrame,
) -> Path:
    report_path = output_dir / "explainability_report.md"
    lines = [
        "# Explainability Report",
        "",
        f"Baseline `{metric}`: `{baseline_score:.4f}`",
        "",
        "## Top Tabular Drivers",
        "",
    ]
    if tabular.empty:
        lines.append("No tabular importance rows were generated.")
    else:
        for _, row in tabular.head(10).iterrows():
            lines.append(f"- `{row['feature']}`: importance `{row['importance']:.4f}`")

    lines.extend(["", "## ECG Lead Occlusion", ""])
    if leads.empty:
        lines.append("ECG lead occlusion was skipped because ECG input is disabled.")
    else:
        for _, row in leads.head(12).iterrows():
            lines.append(f"- `{row['lead']}`: importance `{row['importance']:.4f}`")

    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- Importance is the drop in the selected validation metric after perturbation.",
            "- Negative values mean the perturbation improved the metric on this split.",
            "- Smoke-data explanations validate the pipeline only; real clinical interpretation requires MDS-ED.",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a trained MDS-ED multimodal model.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--metric", default="macro_auroc")
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--max-features", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)
    device = get_device()
    checkpoint = _torch_load(args.checkpoint, device)

    bundle = build_datasets(
        config,
        preprocessor=checkpoint["preprocessor"],
        target_columns=checkpoint["target_columns"],
        fit_preprocessor=False,
    )
    dataset = subset_dataset(getattr(bundle, args.split), args.max_samples, seed)
    target_names = checkpoint.get(
        "target_names",
        label_names_from_columns(bundle.target_columns, config["data"]["target_prefix"]),
    )
    model = create_model(checkpoint["config"], bundle.preprocessor.n_features, len(bundle.target_columns)).to(
        device
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    batch_size = int(config["training"].get("batch_size", 32))
    specificity = float(config["training"].get("threshold_specificity", 0.90))
    baseline_score, baseline_summary = score_dataset(
        model, dataset, device, target_names, batch_size, specificity, args.metric
    )

    output_dir = ensure_dir(
        args.output_dir or Path(config["project"]["output_dir"]) / f"explain_{args.split}"
    )
    tabular = tabular_permutation_importance(
        model=model,
        dataset=dataset,
        device=device,
        target_names=target_names,
        feature_names=bundle.feature_columns,
        baseline_score=baseline_score,
        batch_size=batch_size,
        specificity=specificity,
        metric=args.metric,
        repeats=args.repeats,
        seed=seed,
        max_features=args.max_features,
    )
    leads = ecg_lead_occlusion_importance(
        model=model,
        dataset=dataset,
        device=device,
        target_names=target_names,
        baseline_score=baseline_score,
        batch_size=batch_size,
        specificity=specificity,
        metric=args.metric,
    )

    tabular.to_csv(output_dir / "tabular_permutation_importance.csv", index=False)
    if not leads.empty:
        leads.to_csv(output_dir / "ecg_lead_occlusion_importance.csv", index=False)
    _plot_importance(tabular, "feature", output_dir / "tabular_importance.png", "Tabular Importance")
    _plot_importance(leads, "lead", output_dir / "ecg_lead_importance.png", "ECG Lead Importance")
    report_path = _write_markdown_report(output_dir, args.metric, baseline_score, tabular, leads)
    write_json(
        to_jsonable(
            {
                "split": args.split,
                "metric": args.metric,
                "baseline_score": baseline_score,
                "baseline_summary": baseline_summary,
                "max_samples": args.max_samples,
                "max_features": args.max_features,
                "repeats": args.repeats,
            }
        ),
        output_dir / "explanation_summary.json",
    )

    print(f"baseline_{args.metric}={baseline_score:.4f}")
    print(f"Wrote explainability report to {report_path}")


if __name__ == "__main__":
    main()

