# Validation Protocol

The default real-data configuration follows the benchmark fold convention:

- Train: folds 0 through 17
- Validation: fold 18
- Test: fold 19

Run the data preflight command before fitting any model. A valid run should have non-empty train,
validation, and test splits, all 15 deterioration targets, usable tabular features, and either
existing ECG path references or a usable ECG memmap.

Reported metrics:

- Per-target AUROC
- Per-target average precision
- Brier score
- Expected calibration error
- Sensitivity at fixed specificity
- Macro averages across valid targets
- Bootstrap confidence intervals for test metrics
- Subgroup metrics for available sex and race or ethnicity fields
- Calibration reports with Brier score, expected calibration error, reliability curves, and
  validation-selected operating thresholds
- Decision curve analysis with net benefit compared against treating everyone and treating no one

Missing labels are represented as `-999` or `NaN` and are excluded from loss and metric
calculation. Imputation statistics and scaling parameters are fitted on training folds only.

Baseline comparison is required for any serious result. The default comparator is a per-target,
class-balanced logistic regression trained only on tabular clinical features. The multimodal model
should be interpreted against this baseline, not just against random chance.

The advanced transformer configuration should be compared against both the logistic baseline and
the lighter gated ResNet model. This helps separate gains from multimodal data, architecture, and
training budget.

For clinical operating points, calibrate on the validation split only:

```powershell
python -m mdsed.evaluate --config configs/advanced_real_mdsed.yaml --checkpoint artifacts/advanced_real_mdsed/best_model.pt --split val
python -m mdsed.calibration --val-dir artifacts/advanced_real_mdsed/evaluation_val --test-dir artifacts/advanced_real_mdsed/evaluation_test --output-dir artifacts/advanced_real_mdsed/calibration_test
python -m mdsed.decision_curve --predictions artifacts/advanced_real_mdsed/calibration_test/test_calibrated_predictions.csv --output-dir artifacts/advanced_real_mdsed/decision_curve_test
```

Clinical caveat: this project is for research and portfolio demonstration only. It is not a
medical device, clinical recommendation system, or substitute for clinical judgment.
