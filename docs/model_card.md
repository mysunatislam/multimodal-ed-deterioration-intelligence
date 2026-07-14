# Model Card

## Intended Use

Research demonstration of multimodal emergency department deterioration prediction using early
clinical features and ECG signals.

## Not Intended For

- Real clinical decision-making
- Diagnosis or treatment recommendations
- Deployment without institutional review, prospective validation, and safety monitoring

## Inputs

- Demographics and biometrics
- Vital sign summary features from the first 90 minutes
- Laboratory summary features from the first 90 minutes
- Optional 12-lead ECG waveform

## Architectures

- Gated ResNet fusion: ECG ResNet encoder plus tabular MLP.
- Multimodal transformer: scalar clinical features are converted to learnable tokens, ECG is
  converted to temporal patch tokens, and modality embeddings are fused with attention.

## Outputs

Fifteen independent deterioration risk probabilities.

Post-hoc calibration can convert raw probabilities into calibrated risk estimates and validation-set
thresholds for fixed-specificity operating points. Thresholds must be chosen on validation data and
applied unchanged to the test split.

Decision curve analysis estimates whether model-guided action has net benefit over treating all
patients or treating none across clinically plausible risk thresholds.

## Validation

The real-data run should use the official MDS-ED folds. Report AUROC, AUPRC, Brier score,
calibration, sensitivity at fixed specificity, confidence intervals, and subgroup metrics.

## Explainability

The repository includes perturbation-based explainability reports:

- Tabular permutation importance for clinical feature groups.
- ECG lead occlusion importance for 12-lead waveform contribution.

These explanations are model-behavior diagnostics, not causal claims.

## Risks

- Single-health-system bias inherited from MIMIC-derived data
- Label noise from retrospective EHR definitions
- Dataset shift across hospitals and time
- Uncalibrated risk scores if deployed outside the benchmark setting
