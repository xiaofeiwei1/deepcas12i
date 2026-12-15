# DeepCas12i

Sequence-based prediction of CRISPR-Cas12i (Cas-SF01, engineered Cas12i3) editing efficiency (**DeepCas12i-Activity**) and DNA repair product-size distributions (**DeepCas12i-Spectrum**) from a 34 nt target window.

Companion human GRCh38 web interface: https://guide.deepcas12i.org  
Archived `v1.0.0` release (Zenodo): https://doi.org/10.5281/zenodo.25225771

## Scope and Modeling Boundaries

DeepCas12i takes a 34 nt target window (`5 nt upstream + 3 nt 5'-TTN-3' PAM + 20 nt spacer + 6 nt downstream`), computes 20 crRNA-folding, single-strand self-folding, and guide-target hybridization features with `ViennaRNA` and `primer3-py`, and runs two linked frozen neural predictors on CPU:

- **DeepCas12i-Activity** (five-network ensemble) predicts the four-class aligned-read proportions: **Deletion**, **Insertion**, **Mixed indel** (one contiguous replacement carrying both deleted and inserted sequence), and **Residual** (wild-type reads, single-substitution reads, off-window events outside positions 6–28, and unresolved reads). Predicted editing efficiency equals `1 - Residual`.
- **DeepCas12i-Spectrum** (46-bin conditional deletion-length network and 16-bin conditional insertion-length network) predicts target-specific deletion-size distributions (`1..45 nt` plus `>=46 nt`), the conditional **out-of-frame deletion score** (share of exact `1..45 nt` deletion probability whose length is not divisible by 3, excluding the frame-unresolved `>=46 nt` bin), and the composed 64-outcome distribution across aligned reads.

Both models are trained on a 56,798-pair pooled lentiviral Cas-SF01 benchmark in HEK293T cells and intended for relative guide ranking across canonical `5'-TTN-3'` sites. Absolute editing efficiencies and overall deletion-length modes shift across cell types, chromatin states, and delivery or selection protocols without context-matched calibration.

## Repository Contents

| Path | Description |
| --- | --- |
| `deepcas12i/` | Python 3.11 CPU inference package (20-feature extractor, `DeepCas12i-Activity`, `DeepCas12i-Spectrum`, and CLI) |
| `models/activity/` | 5 frozen `DeepCas12i-Activity` `.keras` models, combiner weights, scaler parameters, feature contract, and `SHA256SUMS` |
| `models/spectrum/` | 2 frozen `DeepCas12i-Spectrum` `.keras` models (`deletion` and `insertion`), outcome labels, scaler parameters, and `SHA256SUMS` |
| `data/` | Processed 56,798-pair benchmark table and human (`HEK293T`, `HCT116`) and maize (`B73 T0`) endogenous validation tables (`CC BY 4.0`, see `data/README.md`) |
| `environment/` | Pinned Python 3.11 CPU dependencies (`requirements.txt` and `environment.yml`) |
| `examples/` | Frozen 16-window system probe, 10-window end-to-end example, and verification script `check_example.py` |

## Installation

Tested on Linux (`x86-64`, CPU) with Python 3.11. Use the pinned `ViennaRNA` (`2.7.0`), `primer3-py` (`2.2.0`), `TensorFlow` (`2.17.0`), and `Keras` (`3.11.2`) versions so computed thermodynamic features and model outputs reproduce the frozen reference probe within `1e-6`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r environment/requirements.txt
python examples/check_example.py
```

Or with Conda:

```bash
conda env create -f environment/environment.yml
conda activate deepcas12i
python examples/check_example.py
```

`python examples/check_example.py` verifies every file in `models/activity/SHA256SUMS` and `models/spectrum/SHA256SUMS`, checks exact parity (`<= 1e-6`) against the 16-window frozen joint probe (`examples/probe_expected.tsv`), and checks end-to-end feature generation plus joint scoring on `examples/example_windows.tsv`, printing `OK` on exit `0`.

## Usage

### Command Line

```bash
python -m deepcas12i score examples/example_windows.tsv -o scores.tsv --verify
```

The input TSV requires a `Sequence2` column of 34 nt windows (`A`, `C`, `G`, `T` on the PAM strand, with `TTN` at 1-based positions 6–8); any additional input columns are preserved. Pass `--keep-features` to include the 20 computed biophysical feature columns in the output, and `--verify` to validate all model SHA-256 checksums before scoring.

### Python API

```python
import pandas as pd
from deepcas12i import score

windows = pd.read_csv("examples/example_windows.tsv", sep="\t")
predictions = score(windows)
print(predictions[["id", "Sequence2", "predicted_efficiency", "predicted_out_of_frame"]])
```

### Input Window (`Sequence2`)

| 1-Based Positions | Length | Element |
| --- | --- | --- |
| `1–5` | 5 nt | 5' upstream flank |
| `6–8` | 3 nt | Canonical `5'-TTN-3'` PAM |
| `9–28` | 20 nt | Target protospacer (crRNA spacer sequence as DNA) |
| `29–34` | 6 nt | 3' downstream flank |

### Output Columns

| Column(s) | Manuscript Term & Definition |
| --- | --- |
| `predicted_efficiency` | Predicted editing efficiency: `activity_del + activity_ins + activity_complex = 1 - activity_residual` |
| `activity_del` | **Deletion** fraction across aligned reads (pure deletion without insertion) |
| `activity_ins` | **Insertion** fraction across aligned reads (pure insertion without deletion) |
| `activity_complex` | **Mixed indel** fraction across aligned reads (contiguous replacement carrying both deleted and inserted sequence; machine column name retained for frozen contract compatibility) |
| `activity_residual` | **Residual** read fraction across aligned reads (`1 - predicted_efficiency`, combining wild-type, single-substitution, off-window, and unresolved reads) |
| `predicted_out_of_frame` | Conditional out-of-frame deletion score: share of exact `1..45 nt` predicted deletion probability whose length is not divisible by 3 (`>=46 nt` bin excluded) |
| `COND_DEL:1` .. `COND_DEL:46` | 46-bin conditional deletion-length distribution given a deletion outcome (`1..45 nt` exact lengths plus `COND_DEL:46` for `>=46 nt`; sums to 1) |
| `NO_TARGET_INDEL`, `DEL:1` .. `DEL:46`, `INS:1` .. `INS:16`, `COMPLEX` | Composed 64-outcome distribution across aligned reads (`NO_TARGET_INDEL` equals `activity_residual`; `COMPLEX` equals `activity_complex`; sums to 1) |

## Citation

See `CITATION.cff` (software and dataset archive DOI: https://doi.org/10.5281/zenodo.25225771):

> Wei X., Chen Q., Gou H., Li J., Zhou M., Liang Y., Liu P., and Zhu J.-K. (2026) High-throughput profiling and predictive modeling of CRISPR-Cas12i editing efficiency and DNA repair outcomes. *Nucleic Acids Research*.

## License

- **Code and frozen model weights** (`deepcas12i/`, `models/`, `examples/`, `environment/`): [MIT License](LICENSE).
- **Processed benchmark and endogenous validation datasets** (`data/`): [CC BY 4.0](data/LICENSE-DATA) (no patent rights granted).
