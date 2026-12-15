"""DeepCas12i-Activity: five networks averaged with fixed weights.

Input: the 34 nt window (``Sequence2``) and its 20 biophysical features (see ``features.py``).
Output: the share of aligned reads that are deletions (DEL), insertions (INS), mixed indels
(COMPLEX) or residual reads (RESIDUAL). The four shares add up to 1.

    predicted_efficiency = DEL + INS + COMPLEX = 1 - RESIDUAL
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PACKAGE_ID = "deepcas12i_activity_compositional_r1"
OUTPUT_ORDER = ("DEL", "INS", "COMPLEX", "RESIDUAL")
PANEL = (
    "GRU",
    "Attention_CNN1D",
    "GRU_Attention",
    "GRU_CNN1D",
    "CNN1D_Attention",
)
TOKEN_MAP = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}
SEQ_LEN = 34


def _read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksums(models_dir: Path) -> None:
    """Check every file listed in SHA256SUMS; raise ValueError on the first difference."""
    models_dir = Path(models_dir)
    listing = models_dir / "SHA256SUMS"
    if not listing.is_file():
        raise ValueError(f"missing {listing}")
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(None, 1)
        relative = relative.strip().lstrip("*")
        path = models_dir / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"checksum differs: {relative}")


def _validate_sequences(values: pd.Series) -> Tuple[List[str], np.ndarray]:
    if values.isna().any():
        raise ValueError("Sequence2 contains missing values")
    sequences = values.astype(str).str.upper().tolist()
    for row, sequence in enumerate(sequences):
        if len(sequence) != SEQ_LEN:
            raise ValueError(f"row {row}: Sequence2 must be {SEQ_LEN} nt")
        invalid = sorted(set(sequence) - set(TOKEN_MAP))
        if invalid:
            raise ValueError(f"row {row}: unsupported bases {invalid}")
        if sequence[5:7] != "TT" or sequence[7] not in "ACGT":
            raise ValueError(f"row {row}: Sequence2 positions 6-8 must be TTN")
    tokens = np.asarray(
        [[TOKEN_MAP[base] for base in sequence] for sequence in sequences],
        dtype=np.int32,
    )
    return sequences, tokens


def prepare_inputs(
    table: pd.DataFrame,
    feature_contract: Dict[str, Any],
    preprocessor: Dict[str, Any],
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Check the table and return sequences, integer tokens and the scaled feature matrix."""
    if "Sequence2" not in table:
        raise ValueError("input table lacks Sequence2")
    sequences, tokens = _validate_sequences(table["Sequence2"])
    features = feature_contract.get("biophysical_features")
    continuous = feature_contract.get("continuous_features")
    binary = feature_contract.get("binary_features")
    if (
        not isinstance(features, list)
        or len(features) != 20
        or not isinstance(continuous, list)
        or len(continuous) != 13
        or not isinstance(binary, list)
        or len(binary) != 7
        or set(continuous) | set(binary) != set(features)
        or set(continuous) & set(binary)
    ):
        raise ValueError("feature contract partitions differ")
    missing = [name for name in features if name not in table]
    if missing:
        raise ValueError(f"input table lacks biophysical features: {missing}")
    wide = (
        table.loc[:, features]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(dtype=np.float32)
    )
    if not np.isfinite(wide).all():
        raise ValueError("biophysical features must be finite")
    continuous_idx = [features.index(name) for name in continuous]
    binary_idx = [features.index(name) for name in binary]
    if binary_idx and not np.isin(wide[:, binary_idx], [0.0, 1.0]).all():
        raise ValueError("binary biophysical features must be 0/1")
    if (
        preprocessor.get("package_id") != PACKAGE_ID
        or preprocessor.get("feature_order") != features
        or preprocessor.get("continuous_features") != continuous
        or preprocessor.get("binary_features") != binary
    ):
        raise ValueError("preprocessor and feature contract differ")
    mean = np.asarray(preprocessor.get("continuous_mean"), dtype=np.float32)
    scale = np.asarray(preprocessor.get("continuous_scale"), dtype=np.float32)
    if (
        mean.shape != (13,)
        or scale.shape != (13,)
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0.0)
    ):
        raise ValueError("preprocessor values differ")
    scaled = wide.copy()
    binary_before = scaled[:, binary_idx].copy()
    scaled[:, continuous_idx] = (scaled[:, continuous_idx] - mean) / scale
    if not np.array_equal(scaled[:, binary_idx], binary_before):
        raise RuntimeError("scaling changed binary features")
    if not np.isfinite(scaled).all():
        raise ValueError("scaled features are not finite")
    return sequences, tokens, scaled


@functools.lru_cache(maxsize=None)
def _tensorflow_runtime():
    """Import TensorFlow once and define the three custom layers the saved models contain."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    try:
        # The networks are small. CPU gives the same numbers on every machine and needs no CUDA libraries.
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass  # TensorFlow was already initialized by the caller

    @keras.utils.register_keras_serializable(package="DeepCas12iStage9")
    class PositionConcat(layers.Layer):
        def __init__(self, seq_len: int = SEQ_LEN, pos_dim: int = 8, **kwargs: Any):
            super().__init__(**kwargs)
            self.seq_len = int(seq_len)
            self.pos_dim = int(pos_dim)

        def build(self, input_shape):
            self.pos_embed = self.add_weight(
                name="pos_embed",
                shape=(self.seq_len, self.pos_dim),
                initializer="glorot_uniform",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, inputs):
            batch = tf.shape(inputs)[0]
            positions = tf.tile(tf.expand_dims(self.pos_embed, 0), [batch, 1, 1])
            return tf.concat([inputs, positions], axis=-1)

        def get_config(self):
            config = super().get_config()
            config.update({"seq_len": self.seq_len, "pos_dim": self.pos_dim})
            return config

    @keras.utils.register_keras_serializable(package="DeepCas12iStage9")
    class WeightedSum(layers.Layer):
        def call(self, inputs):
            features, weights = inputs
            return tf.reduce_sum(features * weights, axis=1)

    @keras.utils.register_keras_serializable(package="DeepCas12iStage9")
    class LastTimestep(layers.Layer):
        def call(self, inputs):
            return inputs[:, -1, :]

    custom_objects = {
        name: layer
        for layer, names in (
            (PositionConcat, ("PositionConcat", "DeepCas12iStage9>PositionConcat")),
            (WeightedSum, ("WeightedSum", "DeepCas12iStage9>WeightedSum")),
            (LastTimestep, ("LastTimestep", "DeepCas12iStage9>LastTimestep")),
        )
        for name in names
    }
    return keras, custom_objects


class DeepCas12iActivity:
    """Five-network predictor returning the four-way outcome shares and the efficiency."""

    def __init__(self, models_dir: Path):
        self.root = Path(models_dir).resolve()
        self.feature_contract = _read_json(self.root / "FEATURE_CONTRACT.json")
        self.preprocessor = _read_json(self.root / "preprocessor.json")
        self.ensemble = _read_json(self.root / "ENSEMBLE.json")
        if (
            self.feature_contract.get("package_id") != PACKAGE_ID
            or self.ensemble.get("package_id") != PACKAGE_ID
            or tuple(self.ensemble.get("component_order", [])) != PANEL
            or tuple(self.ensemble.get("output_order", [])) != OUTPUT_ORDER
        ):
            raise ValueError("model folder is not the expected Activity package")
        weights = np.asarray(self.ensemble.get("weights"), dtype=np.float64)
        if (
            weights.shape != (len(PANEL),)
            or not np.isfinite(weights).all()
            or np.any(weights < 0.0)
            or not np.isclose(weights.sum(), 1.0, atol=1e-9)
        ):
            raise ValueError("ensemble weights are not convex")
        self.weights = weights
        self._models: Dict[str, Any] = {}

    def _load_model(self, name: str):
        if name not in self._models:
            keras, custom_objects = _tensorflow_runtime()
            self._models[name] = keras.models.load_model(
                self.root / name / "model.keras",
                custom_objects=custom_objects,
                compile=False,
                safe_mode=True,
            )
        return self._models[name]

    def predict_composition(self, table: pd.DataFrame, *, batch_size: int = 512) -> np.ndarray:
        """Rows of [DEL, INS, COMPLEX, RESIDUAL] shares, one row per table row."""
        _sequences, tokens, wide = prepare_inputs(table, self.feature_contract, self.preprocessor)
        components = []
        for name in PANEL:
            prediction = np.asarray(
                self._load_model(name).predict(
                    {"seq_tokens": tokens, "wide_feats": wide},
                    batch_size=int(batch_size),
                    verbose=0,
                ),
                dtype=np.float64,
            )
            if prediction.shape != (len(table), len(OUTPUT_ORDER)):
                raise ValueError(f"{name}: prediction shape differs")
            if (
                not np.isfinite(prediction).all()
                or np.any(prediction < 0.0)
                or not np.allclose(prediction.sum(axis=1), 1.0, atol=1e-5)
            ):
                raise ValueError(f"{name}: prediction is not a set of shares that add up to 1")
            components.append(prediction)
        composition = np.tensordot(np.stack(components, axis=1), self.weights, axes=((1,), (0,)))
        if (
            composition.shape != (len(table), len(OUTPUT_ORDER))
            or not np.isfinite(composition).all()
            or np.any(composition < 0.0)
            or not np.allclose(composition.sum(axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError("ensemble prediction is not a set of shares that add up to 1")
        return composition

    def predict(self, table: pd.DataFrame, *, batch_size: int = 512) -> pd.DataFrame:
        sequences = table["Sequence2"].astype(str).str.upper().tolist()
        composition = self.predict_composition(table, batch_size=batch_size)
        return pd.DataFrame(
            {
                "Sequence2": sequences,
                "predicted_efficiency": composition[:, :3].sum(axis=1),
                "activity_del": composition[:, 0],
                "activity_ins": composition[:, 1],
                "activity_complex": composition[:, 2],
                "activity_residual": composition[:, 3],
            }
        )
