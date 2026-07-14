# Multimodal ED Deterioration Prediction

Live interactive dashboard: https://mysunatislam.github.io/multimodal-ed-deterioration-intelligence/

Streamlit app entrypoint for deployment: `app/streamlit_app.py`

Portfolio-grade machine learning project for predicting emergency department deterioration from
early clinical data and ECG waveforms. The target real dataset is
[MIMIC-IV-Ext-MDS-ED](https://physionet.org/content/multimodal-emergency-benchmark/1.0.0/),
a PhysioNet benchmark derived from MIMIC-IV, MIMIC-IV-ED, and MIMIC-IV-ECG.

This repository is built to be credible in three ways:

- It can run immediately on synthetic smoke data, so the code path is testable today.
- It is designed around the actual MDS-ED schema, labels, split protocol, and restricted-data rules.
- It includes baseline comparison reports, which keep model claims honest.

## Clinical Task

Predict 15 patient deterioration targets after the first 90 minutes of ED arrival:

- severe hypoxemia
- ECMO
- vasopressors
- inotropes
- mechanical ventilation
- cardiac arrest
- ICU within 24 hours
- ICU during stay
- mortality at 1, 7, 28, 90, 180, and 365 days
- mortality during stay

The model supports tabular clinical features and 12-lead ECG waveforms. Missing or excluded labels
from the benchmark are masked in the loss and metrics.

## Project Design

- Baseline: per-target class-balanced logistic regression on tabular clinical features.
- Advanced model: ECG ResNet encoder plus tabular MLP with gated multimodal fusion.
- Transformer model: feature-tokenized tabular transformer, ECG patch transformer, and modality
  attention fusion.
- Validation: official fold convention, AUROC, AUPRC, Brier score, expected calibration error,
  sensitivity at fixed specificity, bootstrap confidence intervals, and subgroup metrics.
- Demo: Streamlit dashboard that reads a trained checkpoint and prediction report.

## Quick Start

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e .[dev]

python -m mdsed.synthetic_data --output data/smoke --n-samples 512 --signal-length 500
python -m mdsed.preflight --config configs/smoke.yaml
python -m mdsed.train --config configs/smoke.yaml
python -m mdsed.evaluate --config configs/smoke.yaml --checkpoint artifacts/smoke/best_model.pt
python -m mdsed.evaluate --config configs/smoke.yaml --checkpoint artifacts/smoke/best_model.pt --split val
python -m mdsed.baseline --config configs/smoke.yaml
python -m mdsed.explain --config configs/smoke.yaml --checkpoint artifacts/smoke/best_model.pt --max-samples 128 --max-features 40
python -m mdsed.calibration --val-dir artifacts/smoke/evaluation_val --test-dir artifacts/smoke/evaluation_test --output-dir artifacts/smoke/calibration_test
python -m mdsed.decision_curve --predictions artifacts/smoke/calibration_test/test_calibrated_predictions.csv --output-dir artifacts/smoke/decision_curve_test
python -m mdsed.report --advanced-dir artifacts/smoke/evaluation_test --baseline-dir artifacts/smoke/baseline/evaluation_test --output-dir reports/smoke --advanced-name gated_resnet
python -m streamlit run app/streamlit_app.py
pytest
```

To run the more advanced transformer architecture:

```powershell
python -m mdsed.train --config configs/advanced_smoke.yaml
python -m mdsed.evaluate --config configs/advanced_smoke.yaml --checkpoint artifacts/advanced_smoke/best_model.pt
python -m mdsed.evaluate --config configs/advanced_smoke.yaml --checkpoint artifacts/advanced_smoke/best_model.pt --split val
python -m mdsed.calibration --val-dir artifacts/advanced_smoke/evaluation_val --test-dir artifacts/advanced_smoke/evaluation_test --output-dir artifacts/advanced_smoke/calibration_test
python -m mdsed.decision_curve --predictions artifacts/advanced_smoke/calibration_test/test_calibrated_predictions.csv --output-dir artifacts/advanced_smoke/decision_curve_test
python -m mdsed.report --advanced-dir artifacts/advanced_smoke/evaluation_test --baseline-dir artifacts/smoke/baseline/evaluation_test --output-dir reports/advanced_smoke --advanced-name multimodal_transformer
```

The smoke run is not clinically meaningful. It exists to verify the entire pipeline before using
credentialed PhysioNet data.

## Deploy the Dashboard

The public command center is deployed automatically to GitHub Pages:

- Live dashboard: `https://mysunatislam.github.io/multimodal-ed-deterioration-intelligence/`
- Deployment workflow: `.github/workflows/pages.yml`
- Browser dashboard source: `github-pages/`
- Python Streamlit source: `app/streamlit_app.py`

The GitHub Pages dashboard mirrors the local command center and reads the same tracked synthetic
validation outputs from `demo_artifacts/advanced_smoke`. It includes the complete presentation
layer: theme modes, responsive navigation, validation charts, patient-level risk exploration,
calibration, threshold analysis, decision curves, and multimodal explanations. Every push to
`main` rebuilds and deploys it through GitHub Actions.

The Python Streamlit implementation remains available for local execution and can also be deployed
to Streamlit Community Cloud with repository `mysunatislam/multimodal-ed-deterioration-intelligence`,
branch `main`, and main file `app/streamlit_app.py`.

## Real Data Setup

1. Complete PhysioNet credentialing and required CITI training.
2. Request access to MIMIC-IV-Ext-MDS-ED.
3. Place the released benchmark CSV at:

```text
data/raw/mds_ed.csv
```

4. Place ECG arrays in one of these supported formats:

- A path column in the CSV, configured as `data.ecg_path_column`.
- The official memmap format, configured with `data.memmap_path` and `data.memmap_index_column`.

5. Train:

```powershell
python -m mdsed.preflight --config configs/real_mdsed.yaml --strict
python -m mdsed.train --config configs/real_mdsed.yaml
python -m mdsed.evaluate --config configs/real_mdsed.yaml --checkpoint artifacts/real_mdsed/best_model.pt
```

For the transformer version on real data, use `configs/advanced_real_mdsed.yaml`.

Do not commit credentialed data, derived patient-level data, or trained models that may memorize
restricted data.

## Repository Layout

```text
configs/                  Run configurations
docs/                     Dataset, validation, and model-card notes
src/mdsed/                Python package
app/                      Streamlit demo
tests/                    Fast unit tests
data/                     Local-only data folders ignored by Git
artifacts/                Local-only checkpoints ignored by Git
reports/                  Local-only evaluation outputs ignored by Git
```

## Citations

Use the citation guidance from the MDS-ED PhysioNet page and cite its parent projects. At minimum,
cite MDS-ED, MIMIC-IV, MIMIC-IV-ED, MIMIC-IV-ECG, and PhysioNet.
