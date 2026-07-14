from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .config import load_config, save_config
from .data import build_datasets, build_loaders
from .labels import label_names_from_columns
from .metrics import evaluate_predictions, sigmoid_np
from .models import MaskedBCEWithLogitsLoss, create_model
from .utils import ensure_dir, get_device, set_seed, to_jsonable, write_json


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items() if key != "index"}


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    criterion = MaskedBCEWithLogitsLoss()
    model.eval()
    logits_all = []
    labels_all = []
    masks_all = []
    losses = []
    weights = []
    for batch in loader:
        batch = _move_batch(batch, device)
        logits = model(batch["tabular"], batch["ecg"])
        loss = criterion(logits, batch["labels"], batch["mask"])
        logits_all.append(logits.detach().cpu().numpy())
        labels_all.append(batch["labels"].detach().cpu().numpy())
        masks_all.append(batch["mask"].detach().cpu().numpy())
        valid_count = float(batch["mask"].sum().item())
        losses.append(float(loss.item()) * valid_count)
        weights.append(valid_count)
    logits_np = np.concatenate(logits_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    masks_np = np.concatenate(masks_all, axis=0)
    mean_loss = float(np.sum(losses) / max(np.sum(weights), 1.0))
    return labels_np, sigmoid_np(logits_np), masks_np, mean_loss


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    weights = []
    for batch in tqdm(loader, desc="train", leave=False):
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["tabular"], batch["ecg"])
        loss = criterion(logits, batch["labels"], batch["mask"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        valid_count = float(batch["mask"].sum().item())
        losses.append(float(loss.item()) * valid_count)
        weights.append(valid_count)
    return float(np.sum(losses) / max(np.sum(weights), 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multimodal MDS-ED deterioration model.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["project"].get("seed", 42)))
    output_dir = ensure_dir(config["project"]["output_dir"])
    save_config(config, output_dir / "config.yaml")

    bundle = build_datasets(config, fit_preprocessor=True)
    loaders = build_loaders(config, bundle)
    target_names = label_names_from_columns(bundle.target_columns, config["data"]["target_prefix"])

    device = get_device()
    model = create_model(config, bundle.preprocessor.n_features, len(bundle.target_columns)).to(device)
    criterion = MaskedBCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )

    history = []
    best_score = -np.inf
    best_summary: dict[str, float] = {}

    epochs = int(config["training"]["epochs"])
    specificity = float(config["training"].get("threshold_specificity", 0.90))
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        y_true, y_prob, mask, val_loss = collect_predictions(model, loaders["val"], device)
        by_target, summary = evaluate_predictions(y_true, y_prob, mask, target_names, specificity)
        score = summary.get("macro_auroc", np.nan)
        if not np.isfinite(score):
            score = -val_loss

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **summary,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_macro_auroc={summary.get('macro_auroc', np.nan):.4f} "
            f"val_macro_ap={summary.get('macro_average_precision', np.nan):.4f}"
        )

        if score > best_score:
            best_score = float(score)
            best_summary = summary
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": config,
                "preprocessor": bundle.preprocessor,
                "target_columns": bundle.target_columns,
                "feature_columns": bundle.feature_columns,
                "target_names": target_names,
                "best_epoch": epoch,
                "best_summary": summary,
            }
            torch.save(checkpoint, output_dir / "best_model.pt")
            by_target.to_csv(output_dir / "val_metrics_by_target.csv", index=False)

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    write_json(
        {
            "best_score": best_score,
            "best_summary": to_jsonable(best_summary),
            "target_columns": bundle.target_columns,
            "feature_columns": bundle.feature_columns,
        },
        output_dir / "training_summary.json",
    )
    print(f"Saved best checkpoint to {Path(output_dir / 'best_model.pt')}")


if __name__ == "__main__":
    main()

