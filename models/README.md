# Frozen Model Weights and Contracts

`activity/` holds **DeepCas12i-Activity** and `spectrum/` holds **DeepCas12i-Spectrum**.

## `activity/`

| File | Content |
| --- | --- |
| `GRU/`, `Attention_CNN1D/`, `GRU_Attention/`, `GRU_CNN1D/`, `CNN1D_Attention/` | five frozen neural networks (`model.keras` each) |
| `ENSEMBLE.json` | convex combiner weights averaging the five four-way predictions |
| `preprocessor.json` | full-cohort mean and scale for the 13 continuous biophysical features |
| `FEATURE_CONTRACT.json` | names and partitions of the 20 biophysical features (13 continuous, 7 binary) |
| `SHA256SUMS` | SHA-256 checksums of all files in `activity/` |

## `spectrum/`

| File | Content |
| --- | --- |
| `deletion/model.keras` | frozen 46-bin conditional deletion-length network (`1..45 nt` plus `>=46 nt`) |
| `insertion/model.keras` | frozen 16-bin conditional insertion-length network (`1..15 nt` plus `>=16 nt`) |
| `OUTCOME_LABELS.json` | ordered labels for the 63 edited outcomes and 64 composed outcomes |
| `SEQUENCE2_CONTRACT.json` | 34 nt input window coordinate specification (`5 nt + 3 nt TTN + 20 nt + 6 nt`) |
| `preprocessor.json` | full-cohort mean and scale for the 13 continuous biophysical features |
| `SHA256SUMS` | SHA-256 checksums of all files in `spectrum/` |
