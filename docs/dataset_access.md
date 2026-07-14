# Dataset Access

The target dataset is MIMIC-IV-Ext-MDS-ED on PhysioNet. It is restricted-access health data.

Required steps:

1. Create a PhysioNet account.
2. Become a credentialed user.
3. Complete the required CITI "Data or Specimens Only Research" training.
4. Sign the project data use agreement.
5. Download the benchmark files into `data/raw/`.

Never commit raw data, derived patient-level records, downloaded ECG arrays, memmaps, checkpoints,
or prediction files. The `.gitignore` in this repo keeps those folders local by default.

Expected primary file:

```text
data/raw/mds_ed.csv
```

Expected ECG inputs:

- `data.ecg_path_column`: a CSV column containing paths to `.npy` ECG arrays.
- Or `data.memmap_path`: the official memmap created from MIMIC-IV-ECG waveforms.

The pipeline expects deterioration targets to use the `deterioration_` prefix and the official
fold column to be `general_strat_fold`.

Before training, run:

```powershell
python -m mdsed.preflight --config configs/real_mdsed.yaml --strict
```

The preflight report checks file presence, split sizes, target validity, tabular feature missingness,
ECG backing files or memmap availability, and ECG timing windows when timestamp columns are present.

## Citation Requirements

When publishing results from credentialed MDS-ED data, cite the target benchmark plus its parent
resources: MIMIC-IV-Ext-MDS-ED, the MDS-ED benchmark paper, MIMIC-IV, MIMIC-IV-ED, MIMIC-IV-ECG,
the MIMIC-IV Scientific Data paper, and the standard PhysioNet citation.

Readable citations are maintained in [`references.md`](references.md). BibTeX entries are maintained
in [`references.bib`](references.bib).
