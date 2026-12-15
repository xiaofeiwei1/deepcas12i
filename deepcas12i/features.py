"""The 20 biophysical features that go into DeepCas12i-Activity next to the 34 nt window.

A window (``Sequence2``) is 34 nt written on the strand of the guide: 5 nt upstream,
3 nt PAM (TTN), 20 nt spacer and 6 nt downstream. Positions 6 and 7 are therefore always TT.

Two libraries compute the features:

* ViennaRNA folds the crRNA (repeat handle plus spacer): its minimum free energy and which
  spacer bases are paired.
* primer3-py gives hairpin, homodimer and heterodimer free energies of the spacer, of the
  crRNA written as DNA, and of the window.

Both libraries are required. The extractor this code comes from filled the features with
zeros when a library was missing. This version raises an error instead.
"""

from __future__ import annotations

import re
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

# Direct-repeat handle of the crRNA, written 5' to 3' as RNA.
HANDLE_RNA = "GAGAGAAUGUGUGCAUAGUCACAC"
WINDOW_LENGTH = 34

FEATURE_COLUMNS = (
    "crrna_mfe",
    "crrna_spacer_paired_frac",
    "crrna_seed_paired_frac",
    "crrna_distal_paired_frac",
    "crrna_spacer_max_unpaired_run",
    "crrna_spacer_max_paired_run",
    "crrna_dna_hairpin_dG",
    "crrna_dna_hairpin_found",
    "crrna_dna_homodimer_dG",
    "crrna_dna_homodimer_found",
    "crrna_seq2_heterodimer_dG",
    "crrna_seq2_heterodimer_found",
    "spacer_hairpin_dG",
    "spacer_hairpin_found",
    "spacer_homodimer_dG",
    "spacer_homodimer_found",
    "seq2_hairpin_dG",
    "seq2_hairpin_found",
    "seq2_homodimer_dG",
    "seq2_homodimer_found",
)
BINARY_FEATURES = frozenset(name for name in FEATURE_COLUMNS if name.endswith("_found"))


# ----------------------------------------------------------------------------- sequence helpers

def _safe_upper(text) -> str:
    return (text or "").strip().upper()


def _dna_only(text: str) -> str:
    return re.sub(r"[^ACGTN]", "", _safe_upper(text))


def _dna_to_rna(text: str) -> str:
    return _safe_upper(text).replace("T", "U")


def _revcomp(text: str) -> str:
    text = _dna_only(text).replace("N", "A")
    return text.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _normalize_mask20(mask: str) -> str:
    if not mask:
        return "0" * 20
    clean = re.sub(r"[^01]", "", str(mask))
    normalized = clean.zfill(20)[-20:]
    if len(normalized) != 20:
        normalized = normalized.ljust(20, "0")[:20]
    return normalized


def _mask_stats(mask: str) -> Dict[str, float]:
    """Pairing statistics of the 20 spacer bases (1 = paired, 0 = unpaired)."""
    m = _normalize_mask20(mask)
    seed = m[:8]
    distal = m[8:20]

    def max_run(char: str) -> int:
        best = current = 0
        for c in m:
            if c == char:
                current += 1
                best = max(best, current)
            else:
                current = 0
        return best

    return {
        "crrna_spacer_paired_frac": m.count("1") / 20.0,
        "crrna_seed_paired_frac": seed.count("1") / 8.0,
        "crrna_distal_paired_frac": distal.count("1") / 12.0,
        "crrna_spacer_max_unpaired_run": float(max_run("0")),
        "crrna_spacer_max_paired_run": float(max_run("1")),
    }


# ----------------------------------------------------------------------------- ViennaRNA

def _fold_crrna(spacer: str) -> Tuple[str, float]:
    """Fold handle plus spacer; return the spacer pairing mask and the minimum free energy."""
    import RNA

    sequence = HANDLE_RNA + _dna_to_rna(_dna_only(spacer).replace("N", "A"))
    structure, mfe = RNA.fold(sequence)
    start = len(HANDLE_RNA)
    spacer_structure = (structure[start:start + 20] + "." * 20)[:20]
    mask = "".join("1" if ch in "()[]" else "0" for ch in spacer_structure)
    if len(mask) != 20:
        mask = mask.ljust(20, "0")[:20]
    return mask, float(mfe)


def _structural_features(windows: pd.Series) -> pd.DataFrame:
    spacers = windows.str.slice(8, 28)
    masks, mfes = [], []
    for spacer in spacers:
        mask, mfe = _fold_crrna(spacer)
        masks.append(mask)
        mfes.append(mfe)
    frame = pd.DataFrame({"crrna_mfe": mfes})
    stats = pd.DataFrame([_mask_stats(mask) for mask in masks])
    return pd.concat([frame, stats], axis=1)


# ----------------------------------------------------------------------------- primer3

def _primer3_pair(sequence: str, prefix: str) -> Dict[str, float]:
    """Hairpin and homodimer free energy of one sequence (found flag 0 when no structure)."""
    import primer3

    out = {
        f"{prefix}_hairpin_found": 0.0,
        f"{prefix}_hairpin_dG": float("nan"),
        f"{prefix}_homodimer_found": 0.0,
        f"{prefix}_homodimer_dG": float("nan"),
    }
    s = _dna_only(sequence).replace("N", "A")
    if not s:
        return out
    try:
        hairpin = primer3.calc_hairpin(s)
        if hairpin is not None and getattr(hairpin, "structure_found", False):
            out[f"{prefix}_hairpin_found"] = 1.0
            out[f"{prefix}_hairpin_dG"] = float(getattr(hairpin, "dg", float("nan")))
    except Exception:
        pass
    try:
        dimer = primer3.calc_homodimer(s)
        if dimer is not None and getattr(dimer, "structure_found", False):
            out[f"{prefix}_homodimer_found"] = 1.0
            out[f"{prefix}_homodimer_dG"] = float(getattr(dimer, "dg", float("nan")))
    except Exception:
        pass
    return out


def _heterodimer(guide: str, window: str) -> Tuple[float, float]:
    """Free energy of the guide (reverse complement of the spacer) binding the window."""
    import primer3

    g = _dna_only(guide).replace("N", "A")
    w = _dna_only(window).replace("N", "A")
    try:
        result = primer3.calc_heterodimer(g, w)
        if result is not None and getattr(result, "structure_found", False):
            return 1.0, float(getattr(result, "dg", float("nan")))
    except Exception:
        pass
    return 0.0, float("nan")


def _thermodynamic_features(windows: pd.Series) -> pd.DataFrame:
    spacers = windows.str.slice(8, 28)
    handle_dna = HANDLE_RNA.replace("U", "T")
    crrna_dna = [handle_dna + spacer for spacer in spacers]
    frame = pd.concat(
        [
            pd.DataFrame([_primer3_pair(s, "spacer") for s in spacers]),
            pd.DataFrame([_primer3_pair(s, "crrna_dna") for s in crrna_dna]),
            pd.DataFrame([_primer3_pair(s, "seq2") for s in windows]),
        ],
        axis=1,
    )
    hetero = [_heterodimer(_revcomp(s), w) for s, w in zip(spacers, windows)]
    frame["crrna_seq2_heterodimer_found"] = [found for found, _ in hetero]
    frame["crrna_seq2_heterodimer_dG"] = [dg for _, dg in hetero]
    return frame


# ----------------------------------------------------------------------------- public

def check_windows(windows: pd.Series) -> None:
    """Raise ValueError unless every window is 34 nt of A/C/G/T with TT at positions 6-7."""
    bad = []
    for row, window in enumerate(windows):
        if len(window) != WINDOW_LENGTH or not re.fullmatch("[ACGT]+", window) or window[5:7] != "TT":
            bad.append(row)
    if bad:
        raise ValueError(
            f"{len(bad)} window(s) are not 34 nt of A/C/G/T with TT at positions 6-7 "
            f"(first bad rows, 0-based: {bad[:5]})"
        )


def compute_features(sequences: Sequence[str]) -> pd.DataFrame:
    """The 20 features for a list of 34 nt windows, in the order of ``FEATURE_COLUMNS``."""
    try:
        import primer3  # noqa: F401
        import RNA  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"{error}. Feature calculation needs ViennaRNA and primer3-py "
            "(pip install -r environment/requirements.txt)."
        ) from error

    windows = pd.Series(list(sequences), dtype=str).str.upper().reset_index(drop=True)
    check_windows(windows)
    features = pd.concat([_structural_features(windows), _thermodynamic_features(windows)], axis=1)
    features = features.loc[:, list(FEATURE_COLUMNS)].copy()

    for column in FEATURE_COLUMNS:
        values = pd.to_numeric(features[column], errors="raise")
        if values.isna().any():
            if column in BINARY_FEATURES:
                raise ValueError(f"binary feature {column} has missing values")
            found = column.replace("_dG", "_found")
            if found in BINARY_FEATURES and (values.isna() & (features[found] != 0)).any():
                raise ValueError(f"{column} is missing although a structure was found")
            values = values.fillna(0.0)  # no structure found: the free energy is taken as 0
        features[column] = values.astype(float)
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("a feature is not finite")
    return features
