# References

This project uses synthetic demo artifacts by default. These citations document the real benchmark,
parent datasets, and source platforms the pipeline is designed to support once the user has completed
credentialed PhysioNet access.

## Required Dataset Citations

| Resource | Why it matters | Citation |
| --- | --- | --- |
| MIMIC-IV-Ext-MDS-ED v1.0.0 | Target benchmark for multimodal emergency-department diagnoses and deterioration prediction. | Lopez Alcaraz, J. M., & Strodthoff, N. (2024). [MIMIC-IV-Ext-MDS-ED](https://doi.org/10.13026/p90d-vd84). PhysioNet. RRID:SCR_007345. |
| MDS-ED benchmark paper | Describes the benchmark protocol, 90-minute input window, and deterioration-prediction tasks. | Lopez Alcaraz, J. M., Bouma, H., & Strodthoff, N. (2024). [MDS-ED: Multimodal Decision Support in the Emergency Department](https://arxiv.org/abs/2407.17856). arXiv:2407.17856. |
| MIMIC-IV v3.1 | Parent electronic-health-record dataset. | Johnson, A., Bulgarelli, L., Pollard, T., Gow, B., Moody, B., Horng, S., Celi, L. A., & Mark, R. (2024). [MIMIC-IV](https://doi.org/10.13026/kpb9-mt58). PhysioNet. RRID:SCR_007345. |
| MIMIC-IV-ED v2.2 | Emergency-department module used by the benchmark. | Johnson, A., Bulgarelli, L., Pollard, T., Celi, L. A., Mark, R., & Horng, S. (2023). [MIMIC-IV-ED](https://doi.org/10.13026/5ntk-km72). PhysioNet. RRID:SCR_007345. |
| MIMIC-IV-ECG v1.0 | Matched 12-lead diagnostic ECG waveform source. | Gow, B., Pollard, T., Nathanson, L. A., Johnson, A., Moody, B., Fernandes, C., Greenbaum, N., Waks, J. W., Eslami, P., Carbonati, T., Chaudhari, A., Herbst, E., Moukheiber, D., Berkowitz, S., Mark, R., & Horng, S. (2023). [MIMIC-IV-ECG](https://doi.org/10.13026/4nqg-sb35). PhysioNet. RRID:SCR_007345. |
| MIMIC-IV paper | Peer-reviewed publication for the MIMIC-IV EHR resource. | Johnson, A. E. W., Bulgarelli, L., Shen, L., et al. (2023). [MIMIC-IV, a freely accessible electronic health record dataset](https://doi.org/10.1038/s41597-022-01899-x). Scientific Data, 10, 1. |
| PhysioNet | Standard citation required by PhysioNet-hosted resources. | Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., Mietus, J. E., Moody, G. B., Peng, C. K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation [Online], 101(23), e215-e220. RRID:SCR_007345. |

## BibTeX

Use [`references.bib`](references.bib) for machine-readable entries.

## Data Boundary

The public dashboard reads tracked synthetic smoke-test artifacts from `demo_artifacts/advanced_smoke`.
It does not include real patient records, credentialed PhysioNet data, or trained clinical models.
