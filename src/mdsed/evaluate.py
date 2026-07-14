from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data import build_datasets, build_loaders
from .labels import label_names_from_columns
from .metrics import bootstrap_macro_ci, evaluate_predictions, subgroup_metrics
from .models import create_model
from .train import collect_predictions
from .utils import ensure_dir, get_device, to_jsonable, write_json


def _torch_load(path: str | Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _prediction_frame(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    target_names: list[str],
) -> pd.DataFrame:
    out = pd.DataFrame({"sample_index": np.arange(len(df))})
    if "general_strat_fold" in df.columns:
        out["general_strat_fold"] = df["general_strat_fold"].to_numpy()
    for idx, name in enumerate(target_names):
        out[f"prob_{name}"] = y_prob[:, idx]
        labels = y_true[:, idx].copy()
        labels[mask[:, idx] < 0.5] = np.nan
        out[f"label_{name}"] = labels
        out[f"mask_{name}"] = mask[:, idx].astype(int)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MDS-ED deterioration model.")
    parser.add_argument("--config", required=True, help="Path to YAML config containing data paths.")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()

    eval_config = load_config(args.config)
    device = get_device()
    checkpoint = _torch_load(args.checkpoint, device)

    bundle = build_datasets(
        eval_config,
        preprocessor=checkpoint["preprocessor"],
        target_columns=checkpoint["target_columns"],
        fit_preprocessor=False,
    )
    loaders = build_loaders(eval_config, bundle)
    target_names = checkpoint.get(
        "target_names",
        label_names_from_columns(bundle.target_columns, eval_config["data"]["target_prefix"]),
    )

    model_config = checkpoint["config"]
    model = create_model(model_config, bundle.preprocessor.n_features, len(bundle.target_columns)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    loader = loaders[args.split]
    dataset = getattr(bundle, args.split)
    y_true, y_prob, mask, loss = collect_predictions(model, loader, device)
    specificity = float(eval_config["training"].get("threshold_specificity", 0.90))
    by_target, summary = evaluate_predictions(y_true, y_prob, mask, target_names, specificity)

    bootstrap = {
        "macro_auroc": bootstrap_macro_ci(
            y_true,
            y_prob,
            mask,
            target_names,
            "auroc",
            specificity=specificity,
            n_iterations=args.bootstrap,
            seed=int(eval_config["project"].get("seed", 42)),
        ),
        "macro_average_precision": bootstrap_macro_ci(
            y_true,
            y_prob,
            mask,
            target_names,
            "average_precision",
            specificity=specificity,
            n_iterations=args.bootstrap,
            seed=int(eval_config["project"].get("seed", 42)) + 1,
        ),
    }

    output_dir = ensure_dir(Path(eval_config["project"]["output_dir"]) / f"evaluation_{args.split}")
    by_target.to_csv(output_dir / "metrics_by_target.csv", index=False)
    _prediction_frame(dataset.df, y_true, y_prob, mask, target_names).to_csv(
        output_dir / "predictions.csv", index=False
    )
    subgroups = subgroup_metrics(dataset.df, y_true, y_prob, mask, target_names, specificity)
    if not subgroups.empty:
        subgroups.to_csv(output_dir / "subgroup_metrics.csv", index=False)

    report = {
        "split": args.split,
        "loss": loss,
        "summary": summary,
        "bootstrap": bootstrap,
        "checkpoint": str(args.checkpoint),
    }
    write_json(to_jsonable(report), output_dir / "metrics_summary.json")

    print(f"{args.split}_loss={loss:.4f}")
    print(f"macro_auroc={summary.get('macro_auroc', np.nan):.4f}")
    print(f"macro_average_precision={summary.get('macro_average_precision', np.nan):.4f}")
    print(f"Wrote evaluation report to {output_dir}")


if __name__ == "__main__":
    main()

