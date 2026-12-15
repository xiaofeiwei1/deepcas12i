"""DeepCas12i: joint prediction of Cas-SF01 (Cas12i3) editing efficiency and repair-outcome
size distributions from a 34 nt target window."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

__version__ = "1.0.0"

DEFAULT_MODELS = Path(__file__).resolve().parent.parent / "models"
DEFAULT_ACTIVITY_MODELS = DEFAULT_MODELS / "activity"
DEFAULT_SPECTRUM_MODELS = DEFAULT_MODELS / "spectrum"


def resolve_model_dirs(models: Optional[Path] = None) -> Tuple[Path, Path]:
    """Return ``(activity_dir, spectrum_dir)`` from a models root directory."""
    root = Path(models).resolve() if models is not None else DEFAULT_MODELS
    activity_dir = root / "activity"
    spectrum_dir = root / "spectrum"
    if not activity_dir.is_dir() or not spectrum_dir.is_dir():
        raise ValueError(f"models folder must contain activity/ and spectrum/: {root}")
    return activity_dir, spectrum_dir


def verify_all_checksums(models: Optional[Path] = None) -> None:
    """Verify SHA-256 checksums for both DeepCas12i-Activity and DeepCas12i-Spectrum."""
    from .activity import verify_checksums

    activity_dir, spectrum_dir = resolve_model_dirs(models)
    verify_checksums(activity_dir)
    verify_checksums(spectrum_dir)


def score(
    table: pd.DataFrame,
    models: Optional[Path] = None,
    *,
    keep_features: bool = False,
    use_existing_features: bool = False,
    batch_size: int = 512,
) -> pd.DataFrame:
    """Score a table containing a ``Sequence2`` column of 34 nt target windows.

    Returns the input columns (plus the 20 biophysical features when ``keep_features=True``)
    followed by:
      * ``predicted_efficiency``, ``activity_del``, ``activity_ins``, ``activity_complex``
        (Mixed indel), ``activity_residual`` (Residual);
      * ``predicted_out_of_frame`` (conditional share of 1..45 nt deletions not divisible by 3);
      * ``COND_DEL:1`` .. ``COND_DEL:46`` (46-bin conditional deletion distribution);
      * the 64 composed outcomes in ``OUTCOME_LABELS.json`` order (``NO_TARGET_INDEL``,
        ``DEL:1..46``, ``INS:1..16``, ``COMPLEX``).
    """
    from .activity import DeepCas12iActivity
    from .features import FEATURE_COLUMNS, compute_features
    from .spectrum import DeepCas12iSpectrum

    if "Sequence2" not in table.columns:
        raise ValueError("the table needs a Sequence2 column")
    activity_dir, spectrum_dir = resolve_model_dirs(models)
    windows = table["Sequence2"].astype(str).str.upper()

    if use_existing_features:
        missing = [name for name in FEATURE_COLUMNS if name not in table.columns]
        if missing:
            raise ValueError(f"use_existing_features=True but features are missing: {missing}")
        features = table.loc[:, list(FEATURE_COLUMNS)].copy()
        base_table = table if keep_features else table.drop(columns=list(FEATURE_COLUMNS))
    else:
        features = compute_features(windows.tolist())
        features.index = table.index
        base_table = table

    model_input = pd.concat([windows.rename("Sequence2"), features], axis=1)
    activity_model = DeepCas12iActivity(activity_dir)
    composition = activity_model.predict_composition(model_input, batch_size=batch_size)
    act_df = pd.DataFrame(
        {
            "predicted_efficiency": composition[:, :3].sum(axis=1),
            "activity_del": composition[:, 0],
            "activity_ins": composition[:, 1],
            "activity_complex": composition[:, 2],
            "activity_residual": composition[:, 3],
        },
        index=table.index,
    )

    spectrum_model = DeepCas12iSpectrum(spectrum_dir)
    spec_df = spectrum_model.predict(model_input, composition, batch_size=batch_size)
    spec_df.index = table.index

    if not np.allclose(
        act_df["predicted_efficiency"].to_numpy(float),
        1.0 - act_df["activity_residual"].to_numpy(float),
        atol=1e-6,
    ) or not np.allclose(
        spec_df["NO_TARGET_INDEL"].to_numpy(float),
        act_df["activity_residual"].to_numpy(float),
        atol=1e-5,
    ):
        raise RuntimeError("bound Activity and Spectrum output identities differ")

    extra_features = [features] if (keep_features and not use_existing_features) else []
    return pd.concat([base_table, *extra_features, act_df, spec_df], axis=1)
