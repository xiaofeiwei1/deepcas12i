# Examples and Reference Probes

| File | Content |
| --- | --- |
| `probe_input.tsv` | 16 reference 34 nt windows with precomputed biophysical features from the frozen joint-system probe |
| `probe_expected.tsv` | Frozen reference outputs (`DeepCas12i-Activity` + 64-outcome `DeepCas12i-Spectrum`) verified within `1e-6` |
| `example_windows.tsv` | 10 human genomic 34 nt windows for end-to-end feature generation and joint scoring |
| `expected_scores.tsv` | Reference output of `python -m deepcas12i score examples/example_windows.tsv -o scores.tsv` |
| `check_example.py` | Verifies model `SHA256SUMS`, `probe_expected.tsv` parity (`<= 1e-6`), and `expected_scores.tsv` parity (`<= 1e-5`) |
