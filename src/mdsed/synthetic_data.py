from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import DETERIORATION_LABELS


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_dataset(
    output: str | Path,
    n_samples: int = 512,
    signal_length: int = 500,
    signal_channels: int = 12,
    seed: int = 42,
) -> Path:
    output = Path(output)
    ecg_dir = output / "ecg"
    ecg_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    folds = np.arange(n_samples) % 20
    rng.shuffle(folds)

    rows = []
    time = np.linspace(0, 8 * np.pi, signal_length, dtype=np.float32)
    for idx in range(n_samples):
        age = rng.normal(62, 16)
        gender = rng.integers(0, 2)
        bmi = rng.normal(28, 6)
        heart_rate = rng.normal(82, 18)
        o2sat = np.clip(rng.normal(96, 4), 70, 100)
        sbp = rng.normal(128, 28)
        lactate = np.clip(rng.lognormal(mean=0.35, sigma=0.55), 0.2, 12)
        creatinine = np.clip(rng.lognormal(mean=0.0, sigma=0.45), 0.2, 8)
        troponin = np.clip(rng.lognormal(mean=-3.5, sigma=1.0), 0.001, 8)

        severity = (
            0.025 * (age - 60)
            + 0.035 * (heart_rate - 80)
            - 0.12 * (o2sat - 95)
            + 0.45 * (lactate - 1.5)
            + 0.22 * (creatinine - 1.0)
            + rng.normal(0, 0.7)
        )

        signal = rng.normal(0, 0.08, size=(signal_length, signal_channels)).astype(np.float32)
        rhythm = np.sin(time * (heart_rate / 80.0)).astype(np.float32)
        for channel in range(signal_channels):
            signal[:, channel] += (0.05 + channel * 0.002) * rhythm
        if severity > 1.0:
            signal[:, 1] += 0.08 * np.sin(time * 2.7)
            signal[:, 6] += 0.06 * np.sign(np.sin(time * 1.8))

        ecg_path = ecg_dir / f"ecg_{idx:05d}.npy"
        np.save(ecg_path, signal)

        base_logits = np.array(
            [
                -1.5 + 0.95 * severity,
                -4.0 + 0.75 * severity,
                -2.1 + 0.95 * severity,
                -2.6 + 0.8 * severity,
                -2.2 + 1.0 * severity,
                -3.0 + 0.9 * severity + 0.4 * troponin,
                -1.9 + 0.85 * severity,
                -1.4 + 0.7 * severity,
                -3.0 + 0.8 * severity,
                -2.4 + 0.75 * severity,
                -2.0 + 0.7 * severity,
                -1.8 + 0.65 * severity,
                -1.6 + 0.6 * severity,
                -1.4 + 0.55 * severity,
                -2.1 + 0.7 * severity,
            ],
            dtype=np.float32,
        )
        probs = _sigmoid(base_logits)
        labels = rng.binomial(1, probs).astype(float)
        missing = rng.random(len(labels)) < 0.03
        labels[missing] = -999.0

        ethnicity = rng.choice(["white", "black/african", "hispanic/latino", "asian", "other"])
        row = {
            "general_strat_fold": int(folds[idx]),
            "ecg_path": str(ecg_path.relative_to(output)),
            "demographics_age": age,
            "demographics_gender": int(gender),
            "demographics_ethnicity_asian": int(ethnicity == "asian"),
            "demographics_ethnicity_black/african": int(ethnicity == "black/african"),
            "demographics_ethnicity_hispanic/latino": int(ethnicity == "hispanic/latino"),
            "demographics_ethnicity_other": int(ethnicity == "other"),
            "demographics_ethnicity_white": int(ethnicity == "white"),
            "biometrics_bmi": bmi,
            "biometrics_weight": bmi * rng.normal(2.7, 0.15),
            "biometrics_height": rng.normal(168, 10),
            "vitals_heartrate_mean": heart_rate,
            "vitals_heartrate_max": heart_rate + abs(rng.normal(12, 6)),
            "vitals_o2sat_min": o2sat - abs(rng.normal(1.5, 1.0)),
            "vitals_sbp_min": sbp - abs(rng.normal(10, 8)),
            "vitals_resprate_mean": rng.normal(18, 4) + max(severity, 0),
            "vitals_acuity": np.clip(np.round(4 - severity + rng.normal(0, 0.4)), 1, 5),
            "labvalues_lactate_mean": lactate,
            "labvalues_creatinine_mean": creatinine,
            "labvalues_troponin_t_mean": troponin,
            "labvalues_white_blood_cells_mean": np.clip(rng.normal(8, 3) + severity, 1, 35),
            "labvalues_hemoglobin_mean": rng.normal(12.5, 1.8),
            "labvalues_potassium_mean": rng.normal(4.1, 0.5),
        }
        for label_name, value in zip(DETERIORATION_LABELS, labels):
            row[f"deterioration_{label_name}"] = value
        rows.append(row)

    df = pd.DataFrame(rows)
    for column in [
        "biometrics_bmi",
        "labvalues_lactate_mean",
        "labvalues_creatinine_mean",
        "vitals_o2sat_min",
    ]:
        missing = rng.random(n_samples) < 0.08
        df.loc[missing, column] = np.nan

    csv_path = output / "mds_ed.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic smoke data for the MDS-ED pipeline.")
    parser.add_argument("--output", default="data/smoke", help="Output directory.")
    parser.add_argument("--n-samples", type=int, default=512)
    parser.add_argument("--signal-length", type=int, default=500)
    parser.add_argument("--signal-channels", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    csv_path = generate_synthetic_dataset(
        output=args.output,
        n_samples=args.n_samples,
        signal_length=args.signal_length,
        signal_channels=args.signal_channels,
        seed=args.seed,
    )
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()

