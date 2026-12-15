"""Verify SHA-256 checksums, frozen joint-system probe parity, and end-to-end example scoring.

    python examples/check_example.py

Exit code 0 when all model checksums match SHA256SUMS, the 16-window frozen probe agrees with
probe_expected.tsv within 1e-6, and the 10-window end-to-end feature+model example agrees with
expected_scores.tsv within 1e-5.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

from deepcas12i import DEFAULT_MODELS, score, verify_all_checksums  # noqa: E402

PROBE_TOLERANCE = 1e-6
EXAMPLE_TOLERANCE = 1e-5

verify_all_checksums(DEFAULT_MODELS)

# 1. Frozen 16-window joint Activity + Spectrum probe check (precomputed features).
probe_in = pd.read_csv(HERE / "probe_input.tsv", sep="\t")
probe_exp = pd.read_csv(HERE / "probe_expected.tsv", sep="\t")
probe_res = score(probe_in, use_existing_features=True)
probe_cols = [c for c in probe_exp.columns if c != "Sequence2"]
if list(probe_res["Sequence2"]) != list(probe_exp["Sequence2"]):
    sys.exit("probe_input.tsv windows differ from probe_expected.tsv")
probe_max_diff = float((probe_res[probe_cols] - probe_exp[probe_cols]).abs().to_numpy().max())
print(f"{len(probe_res)} probe windows, largest difference from probe_expected.tsv: {probe_max_diff:.2e}")
if probe_max_diff > PROBE_TOLERANCE:
    sys.exit(f"probe difference above {PROBE_TOLERANCE:g}")

# 2. End-to-end 10-window feature extraction + joint Activity + Spectrum scoring check.
windows = pd.read_csv(HERE / "example_windows.tsv", sep="\t")
expected = pd.read_csv(HERE / "expected_scores.tsv", sep="\t")
result = score(windows)
if list(result["Sequence2"]) != list(expected["Sequence2"]):
    sys.exit("example_windows.tsv windows differ from expected_scores.tsv")
score_cols = [c for c in expected.columns if c not in ("id", "Sequence2")]
if list(result[score_cols].columns) != score_cols:
    sys.exit("output columns differ from expected_scores.tsv")
largest = float((result[score_cols] - expected[score_cols]).abs().to_numpy().max())
print(f"{len(result)} example windows, largest difference from expected_scores.tsv: {largest:.2e}")
if largest > EXAMPLE_TOLERANCE:
    sys.exit(f"example difference above {EXAMPLE_TOLERANCE:g}")
print("OK")
