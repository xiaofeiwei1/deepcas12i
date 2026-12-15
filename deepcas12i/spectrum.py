"""DeepCas12i-Spectrum: deletion-length (46-bin) and insertion-length (16-bin) networks,
composed directly with DeepCas12i-Activity's four-way outcome proportions.

Conditional deletion bins: ``COND_DEL:1`` .. ``COND_DEL:45`` (exact 1..45 nt deletions) and
``COND_DEL:46`` (>=46 nt deletions), summing to 1.
Composed 64-outcome distribution: ``NO_TARGET_INDEL`` (Residual), ``DEL:1`` .. ``DEL:46``,
``INS:1`` .. ``INS:16``, and ``COMPLEX`` (Mixed indel), summing to 1.
Out-of-frame deletion score: share of exact 1..45 nt deletion probability whose length is not
divisible by 3, excluding the >=46 nt overflow bin (``DEL:46``).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .activity import SEQ_LEN, TOKEN_MAP, _read_json, _validate_sequences

N_DEL_BINS = 46
N_INS_BINS = 16
MAX_EXACT_DEL_BP = 45
MAX_EXACT_INS_BP = 15
MAX_MICROHOMOLOGY = 8
COND_DEL_COLUMNS: Tuple[str, ...] = tuple(f"COND_DEL:{n}" for n in range(1, N_DEL_BINS + 1))
OOF_EXACT_MASK = np.asarray([(n % 3 != 0) for n in range(1, MAX_EXACT_DEL_BP + 1)], dtype=bool)


def out_of_frame_from_del_pmf(del_pmf: np.ndarray) -> np.ndarray:
    """Conditional share of exact 1..45 nt deletion probability not divisible by 3."""
    exact = np.asarray(del_pmf[:, :MAX_EXACT_DEL_BP], dtype=np.float64)
    known = exact.sum(axis=1)
    if np.any(known <= 0.0):
        raise ValueError("no deletion probability on exact 1..45 nt lengths")
    return exact[:, OOF_EXACT_MASK].sum(axis=1) / known


def _portable_deletion_candidates(
    sequence_length: int = SEQ_LEN,
    max_exact_length: int = MAX_EXACT_DEL_BP,
) -> np.ndarray:
    max_length = min(int(sequence_length), int(max_exact_length))
    return np.asarray(
        [
            (start, start + length, length)
            for length in range(1, max_length + 1)
            for start in range(0, int(sequence_length) - length + 1)
        ],
        dtype=np.int32,
    )


def _candidate_membership_matrix(candidates: np.ndarray, sequence_length: int = SEQ_LEN) -> np.ndarray:
    positions = np.arange(int(sequence_length), dtype=np.int32)[None, :]
    start = candidates[:, 0, None]
    end = candidates[:, 1, None]
    return ((positions >= start) & (positions < end)).astype(np.float32)


def _candidate_alignment_indices(candidates: np.ndarray, mode: str = "aligned", *, insertion: bool = False) -> np.ndarray:
    indices = np.arange(len(candidates), dtype=np.int32)
    if mode == "aligned":
        return indices
    if mode == "reverse_within_length":
        for length in np.unique(candidates[:, 2]):
            local = np.flatnonzero(candidates[:, 2] == length)
            indices[local] = local[::-1]
        return indices
    if mode == "permuted_candidates":
        if insertion:
            rng = np.random.default_rng(20260819)
            for length in np.unique(candidates[:, 2]):
                local = np.flatnonzero(candidates[:, 2] == length)
                indices[local] = rng.permutation(local)
            return indices
        return np.random.default_rng(20260811).permutation(len(candidates)).astype(np.int32)
    raise ValueError(f"unknown candidate alignment mode: {mode}")


def _deletion_static_features(
    candidates: np.ndarray,
    sequence_length: int = SEQ_LEN,
    max_exact_length: int = MAX_EXACT_DEL_BP,
) -> np.ndarray:
    start = candidates[:, 0].astype(np.float32)
    end = candidates[:, 1].astype(np.float32)
    length = candidates[:, 2].astype(np.float32)
    midpoint = (start + end) / 2.0
    scale = float(sequence_length)
    columns: List[np.ndarray] = [
        start / scale,
        end / scale,
        length / float(max_exact_length),
        midpoint / scale,
        (start > 0).astype(np.float32),
        (end < sequence_length).astype(np.float32),
        ((start > 0) & (end < sequence_length)).astype(np.float32),
        (candidates[:, 2] % 3 == 0).astype(np.float32),
        (candidates[:, 2] % 3 == 1).astype(np.float32),
        (candidates[:, 2] % 3 == 2).astype(np.float32),
    ]
    for frequency in (1.0, 2.0):
        for coordinate in (start, end, midpoint):
            phase = 2.0 * np.pi * frequency * coordinate / scale
            columns.extend([np.sin(phase).astype(np.float32), np.cos(phase).astype(np.float32)])
    return np.stack(columns, axis=1).astype(np.float32)


def _portable_insertion_candidates(
    sequence_length: int = SEQ_LEN,
    max_exact_length: int = MAX_EXACT_INS_BP,
) -> np.ndarray:
    return np.asarray(
        [
            (left, left + 1, length)
            for length in range(1, int(max_exact_length) + 1)
            for left in range(int(sequence_length) - 1)
        ],
        dtype=np.int32,
    )


def _insertion_static_features(
    candidates: np.ndarray,
    sequence_length: int = SEQ_LEN,
    max_exact_length: int = MAX_EXACT_INS_BP,
) -> np.ndarray:
    left = candidates[:, 0].astype(np.float32)
    right = candidates[:, 1].astype(np.float32)
    length = candidates[:, 2].astype(np.float32)
    midpoint = (left + right) / 2.0
    scale = float(sequence_length)
    columns: List[np.ndarray] = [
        left / scale,
        right / scale,
        length / float(max_exact_length),
        midpoint / scale,
        (left >= 0).astype(np.float32),
        (right < sequence_length).astype(np.float32),
        ((left >= 0) & (right < sequence_length)).astype(np.float32),
        (candidates[:, 2] % 3 == 0).astype(np.float32),
        (candidates[:, 2] % 3 == 1).astype(np.float32),
        (candidates[:, 2] % 3 == 2).astype(np.float32),
    ]
    for frequency in (1.0, 2.0):
        for coordinate in (left, right, midpoint):
            phase = 2.0 * np.pi * frequency * coordinate / scale
            columns.extend([np.sin(phase).astype(np.float32), np.cos(phase).astype(np.float32)])
    return np.stack(columns, axis=1).astype(np.float32)


@functools.lru_cache(maxsize=None)
def _spectrum_runtime():
    """Import TensorFlow/Keras on CPU and register the Spectrum custom layers."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass

    @keras.utils.register_keras_serializable(package="cas12i_repair")
    class AttentionPooling(layers.Layer):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.score = layers.Dense(1)
            self.supports_masking = True

        def build(self, input_shape) -> None:
            self.score.build(input_shape)
            super().build(input_shape)

        def call(self, inputs, mask=None):
            logits = self.score(inputs)
            if mask is not None:
                logits = tf.where(
                    tf.cast(mask[..., None], tf.bool),
                    logits,
                    tf.cast(-1e9, logits.dtype),
                )
            weights = tf.nn.softmax(logits, axis=1)
            return tf.reduce_sum(inputs * weights, axis=1)

        def compute_mask(self, inputs, mask=None):
            del inputs, mask
            return None

    @keras.utils.register_keras_serializable(package="cas12i_repair")
    class ExpectedLengthFromPMF(layers.Layer):
        def __init__(self, lengths, scale: float, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._lengths = [float(v) for v in lengths]
            self._scale = float(scale)
            self.supports_masking = True
            self.lengths = tf.constant(self._lengths, dtype=tf.float32)
            self.scale = tf.constant(self._scale, dtype=tf.float32)

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({"lengths": self._lengths, "scale": self._scale})
            return config

        def call(self, pmf, mask=None):
            del mask
            expected = tf.reduce_sum(pmf * self.lengths[None, :], axis=1, keepdims=True)
            return expected / self.scale

        def compute_mask(self, inputs, mask=None):
            del inputs, mask
            return None

    @keras.utils.register_keras_serializable(package="cas12i_repair")
    class BoundedResidual(layers.Layer):
        def __init__(self, limit: float = 3.0, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.limit = float(limit)

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update({"limit": self.limit})
            return config

        def call(self, inputs):
            limit = tf.cast(self.limit, inputs.dtype)
            return limit * tf.math.tanh(inputs / limit)

    @keras.utils.register_keras_serializable(package="cas12i_repair")
    class PortableDeletionEventEvidence(layers.Layer):
        def __init__(
            self,
            *,
            n_bins: int = N_DEL_BINS,
            sequence_length: int = SEQ_LEN,
            max_exact_length: int = MAX_EXACT_DEL_BP,
            max_microhomology: int = MAX_MICROHOMOLOGY,
            candidate_alignment: str = "aligned",
            candidate_hidden_dim: int = 64,
            aggregation_hidden_dim: int = 16,
            dropout: float = 0.2,
            residual_limit: float = 3.0,
            return_candidate_scores: bool = False,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self.n_bins = int(n_bins)
            self.sequence_length = int(sequence_length)
            self.max_exact_length = int(max_exact_length)
            self.max_microhomology = int(max_microhomology)
            self.candidate_alignment = str(candidate_alignment)
            self.candidate_hidden_dim = int(candidate_hidden_dim)
            self.aggregation_hidden_dim = int(aggregation_hidden_dim)
            self.dropout_rate = float(dropout)
            self.residual_limit = float(residual_limit)
            self.return_candidate_scores = bool(return_candidate_scores)
            self.supports_masking = True

            candidates = _portable_deletion_candidates(self.sequence_length, self.max_exact_length)
            alignment = _candidate_alignment_indices(candidates, self.candidate_alignment, insertion=False)
            source_candidates = candidates[alignment]
            self._candidates_array = candidates
            self.candidates = tf.constant(candidates, dtype=tf.int32)
            self.source_candidates = tf.constant(source_candidates, dtype=tf.int32)
            self.static_features = tf.constant(
                _deletion_static_features(candidates, self.sequence_length, self.max_exact_length),
                dtype=tf.float32,
            )
            self.source_membership = tf.constant(
                _candidate_membership_matrix(source_candidates, self.sequence_length),
                dtype=tf.float32,
            )
            self.candidate_dense = layers.Dense(self.candidate_hidden_dim, activation="relu", name="candidate_dense")
            self.candidate_dropout = layers.Dropout(self.dropout_rate, name="candidate_dropout")
            self.candidate_dense_2 = layers.Dense(
                max(self.candidate_hidden_dim // 2, 8), activation="relu", name="candidate_dense_2"
            )
            self.candidate_score = layers.Dense(1, name="candidate_score")
            self.aggregate_dense = layers.Dense(self.aggregation_hidden_dim, activation="relu", name="aggregate_dense")
            self.aggregate_score = layers.Dense(1, name="aggregate_score")
            self.guide_gate = layers.Dense(
                1,
                activation="sigmoid",
                kernel_initializer="zeros",
                bias_initializer=keras.initializers.Constant(-1.0),
                name="guide_gate",
            )

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update(
                {
                    "n_bins": self.n_bins,
                    "sequence_length": self.sequence_length,
                    "max_exact_length": self.max_exact_length,
                    "max_microhomology": self.max_microhomology,
                    "candidate_alignment": self.candidate_alignment,
                    "candidate_hidden_dim": self.candidate_hidden_dim,
                    "aggregation_hidden_dim": self.aggregation_hidden_dim,
                    "dropout": self.dropout_rate,
                    "residual_limit": self.residual_limit,
                    "return_candidate_scores": self.return_candidate_scores,
                }
            )
            return config

        def build(self, input_shape) -> None:
            position_dim = int(input_shape[1][-1])
            guide_dim = int(input_shape[2][-1])
            candidate_width = guide_dim + 3 * position_dim + 22 + 30
            n_cand = len(self._candidates_array)
            self.candidate_dense.build(tf.TensorShape([None, n_cand, candidate_width]))
            hidden_shape = tf.TensorShape([None, n_cand, self.candidate_hidden_dim])
            self.candidate_dropout.build(hidden_shape)
            self.candidate_dense_2.build(hidden_shape)
            self.candidate_score.build(tf.TensorShape([None, n_cand, max(self.candidate_hidden_dim // 2, 8)]))
            self.aggregate_dense.build(tf.TensorShape([None, self.n_bins, 6]))
            self.aggregate_score.build(tf.TensorShape([None, self.n_bins, self.aggregation_hidden_dim]))
            self.guide_gate.build(tf.TensorShape([None, guide_dim]))
            super().build(input_shape)

        @staticmethod
        def _safe_one_hot(tokens):
            return tf.one_hot(tf.cast(tokens, tf.int32) - 1, depth=4, dtype=tf.float32)

        def _microhomology_summary(self, tokens, *, right_aligned: bool):
            start = self.source_candidates[:, 0]
            end = self.source_candidates[:, 1]
            offset = tf.range(self.max_microhomology, dtype=tf.int32)[None, :]
            if right_aligned:
                left_index = start[:, None] + offset
                right_index = end[:, None] + offset
            else:
                left_index = start[:, None] - 1 - offset
                right_index = end[:, None] - 1 - offset
            valid = (
                (left_index >= 0)
                & (right_index >= 0)
                & (left_index < self.sequence_length)
                & (right_index < self.sequence_length)
            )
            left_token = tf.gather(tokens, tf.clip_by_value(left_index, 0, self.sequence_length - 1), axis=1)
            right_token = tf.gather(tokens, tf.clip_by_value(right_index, 0, self.sequence_length - 1), axis=1)
            match = valid[None, :, :] & (left_token > 0) & (right_token > 0) & tf.equal(left_token, right_token)
            contiguous = tf.math.cumprod(tf.cast(match, tf.float32), axis=2)
            length = tf.reduce_sum(contiguous, axis=2)
            composition = tf.reduce_sum(self._safe_one_hot(left_token) * contiguous[..., None], axis=2)
            composition = tf.math.divide_no_nan(composition, length[..., None])
            gc = composition[..., 1] + composition[..., 2]
            return length, gc, composition

        def _sequence_features(self, tokens):
            start = self.source_candidates[:, 0]
            end = self.source_candidates[:, 1]
            deleted_left = self._safe_one_hot(tf.gather(tokens, start, axis=1))
            deleted_right = self._safe_one_hot(tf.gather(tokens, end - 1, axis=1))
            left_available = start > 0
            right_available = end < self.sequence_length
            junction_left = self._safe_one_hot(tf.gather(tokens, tf.maximum(start - 1, 0), axis=1)) * tf.cast(
                left_available[None, :, None], tf.float32
            )
            junction_right = self._safe_one_hot(
                tf.gather(tokens, tf.minimum(end, self.sequence_length - 1), axis=1)
            ) * tf.cast(right_available[None, :, None], tf.float32)
            left_length, left_gc, left_composition = self._microhomology_summary(tokens, right_aligned=False)
            right_length, right_gc, right_composition = self._microhomology_summary(tokens, right_aligned=True)
            maximum = tf.maximum(left_length, right_length)
            scalar = tf.stack(
                [
                    left_length / float(self.max_microhomology),
                    right_length / float(self.max_microhomology),
                    maximum / float(self.max_microhomology),
                    (1.0 + maximum) / float(1 + self.max_microhomology),
                    left_gc,
                    right_gc,
                ],
                axis=2,
            )
            features = tf.concat(
                [deleted_left, deleted_right, junction_left, junction_right, scalar, left_composition, right_composition],
                axis=2,
            )
            valid_position = tf.cast(tokens > 0, tf.float32)
            valid_in_tract = tf.einsum("bl,cl->bc", valid_position, self.source_membership)
            source_length = tf.cast(self.source_candidates[:, 2], tf.float32)
            observable = valid_in_tract >= source_length[None, :]
            return features, observable

        def call(self, inputs, training=None):
            tokens, position_states, guide_state = inputs
            tokens = tf.cast(tokens, tf.int32)
            start = self.source_candidates[:, 0]
            end = self.source_candidates[:, 1]
            left_state = tf.gather(position_states, start, axis=1)
            right_state = tf.gather(position_states, end - 1, axis=1)
            tract_state = tf.einsum("bld,cl->bcd", position_states, self.source_membership)
            source_length = tf.cast(self.source_candidates[:, 2], tract_state.dtype)
            tract_state = tf.math.divide_no_nan(tract_state, source_length[None, :, None])
            n_candidates = tf.shape(self.candidates)[0]
            guide_tile = tf.tile(guide_state[:, None, :], [1, n_candidates, 1])
            static_tile = tf.tile(self.static_features[None, :, :], [tf.shape(tokens)[0], 1, 1])
            sequence_features, observable = self._sequence_features(tokens)
            paired = tf.concat([guide_tile, left_state, right_state, tract_state, static_tile, sequence_features], axis=2)
            hidden = self.candidate_dense(paired)
            hidden = self.candidate_dropout(hidden, training=training)
            hidden = self.candidate_dense_2(hidden)
            score = tf.squeeze(self.candidate_score(hidden), axis=2)

            aggregate_rows = []
            availability_rows = []
            target_lengths = self._candidates_array[:, 2]
            for bin_index in range(self.n_bins):
                length = bin_index + 1
                candidate_rows = np.flatnonzero(target_lengths == length).astype(np.int32)
                if len(candidate_rows) == 0:
                    zeros = tf.zeros(tf.shape(tokens)[0], dtype=tf.float32)
                    aggregate_rows.append(tf.stack([zeros] * 6, axis=1))
                    availability_rows.append(zeros)
                    continue
                row_index = tf.constant(candidate_rows, dtype=tf.int32)
                local_score = tf.gather(score, row_index, axis=1)
                local_observable = tf.gather(observable, row_index, axis=1)
                local_weight = tf.cast(local_observable, tf.float32)
                count = tf.reduce_sum(local_weight, axis=1)
                available = count > 0
                masked_score = tf.where(local_observable, local_score, tf.cast(-1e9, local_score.dtype))
                log_mean_exp = tf.reduce_logsumexp(masked_score, axis=1) - tf.math.log(tf.maximum(count, 1.0))
                maximum = tf.reduce_max(masked_score, axis=1)
                mean = tf.math.divide_no_nan(tf.reduce_sum(local_score * local_weight, axis=1), count)
                support = tf.math.divide_no_nan(tf.reduce_sum(tf.math.sigmoid(local_score) * local_weight, axis=1), count)
                log_mean_exp = tf.where(available, log_mean_exp, 0.0)
                maximum = tf.where(available, maximum, 0.0)
                aggregate_rows.append(
                    tf.stack(
                        [
                            log_mean_exp,
                            maximum,
                            mean,
                            support,
                            tf.fill(tf.shape(count), tf.cast(length / float(self.max_exact_length + 1), tf.float32)),
                            tf.math.log1p(count) / tf.math.log1p(tf.cast(self.sequence_length, tf.float32)),
                        ],
                        axis=1,
                    )
                )
                availability_rows.append(tf.cast(available, tf.float32))
            aggregate = tf.stack(aggregate_rows, axis=1)
            availability = tf.stack(availability_rows, axis=1)
            raw_residual = tf.squeeze(self.aggregate_score(self.aggregate_dense(aggregate)), axis=2)
            bounded_residual = self.residual_limit * tf.math.tanh(raw_residual)
            gate = self.guide_gate(guide_state)
            residual = bounded_residual * availability * gate
            if self.return_candidate_scores:
                return residual, score
            return residual

        def compute_output_shape(self, input_shape):
            residual_shape = tf.TensorShape([input_shape[0][0], self.n_bins])
            if self.return_candidate_scores:
                return residual_shape, tf.TensorShape([input_shape[0][0], len(self._candidates_array)])
            return residual_shape

        def compute_mask(self, inputs, mask=None):
            del inputs, mask
            return None

    @keras.utils.register_keras_serializable(package="cas12i_repair")
    class PortableInsertionEventEvidence(layers.Layer):
        def __init__(
            self,
            *,
            n_bins: int = N_INS_BINS,
            sequence_length: int = SEQ_LEN,
            max_exact_length: int = MAX_EXACT_INS_BP,
            candidate_alignment: str = "aligned",
            candidate_hidden_dim: int = 64,
            aggregation_hidden_dim: int = 16,
            dropout: float = 0.2,
            residual_limit: float = 3.0,
            return_candidate_scores: bool = False,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self.n_bins = int(n_bins)
            self.sequence_length = int(sequence_length)
            self.max_exact_length = int(max_exact_length)
            self.candidate_alignment = str(candidate_alignment)
            self.candidate_hidden_dim = int(candidate_hidden_dim)
            self.aggregation_hidden_dim = int(aggregation_hidden_dim)
            self.dropout_rate = float(dropout)
            self.residual_limit = float(residual_limit)
            self.return_candidate_scores = bool(return_candidate_scores)
            self.supports_masking = True

            candidates = _portable_insertion_candidates(self.sequence_length, self.max_exact_length)
            alignment = _candidate_alignment_indices(candidates, self.candidate_alignment, insertion=True)
            source_candidates = candidates[alignment]
            self._candidates_array = candidates
            self.candidates = tf.constant(candidates, dtype=tf.int32)
            self.source_candidates = tf.constant(source_candidates, dtype=tf.int32)
            self.static_features = tf.constant(
                _insertion_static_features(candidates, self.sequence_length, self.max_exact_length),
                dtype=tf.float32,
            )
            self.candidate_dense = layers.Dense(self.candidate_hidden_dim, activation="relu", name="candidate_dense")
            self.candidate_dropout = layers.Dropout(self.dropout_rate, name="candidate_dropout")
            self.candidate_dense_2 = layers.Dense(
                max(self.candidate_hidden_dim // 2, 8), activation="relu", name="candidate_dense_2"
            )
            self.candidate_score = layers.Dense(1, name="candidate_score")
            self.aggregate_dense = layers.Dense(self.aggregation_hidden_dim, activation="relu", name="aggregate_dense")
            self.aggregate_score = layers.Dense(1, name="aggregate_score")
            self.guide_gate = layers.Dense(
                1,
                activation="sigmoid",
                kernel_initializer="zeros",
                bias_initializer=keras.initializers.Constant(-1.0),
                name="guide_gate",
            )

        def get_config(self) -> Dict[str, Any]:
            config = super().get_config()
            config.update(
                {
                    "n_bins": self.n_bins,
                    "sequence_length": self.sequence_length,
                    "max_exact_length": self.max_exact_length,
                    "candidate_alignment": self.candidate_alignment,
                    "candidate_hidden_dim": self.candidate_hidden_dim,
                    "aggregation_hidden_dim": self.aggregation_hidden_dim,
                    "dropout": self.dropout_rate,
                    "residual_limit": self.residual_limit,
                    "return_candidate_scores": self.return_candidate_scores,
                }
            )
            return config

        def build(self, input_shape) -> None:
            position_dim = int(input_shape[1][-1])
            guide_dim = int(input_shape[2][-1])
            candidate_width = guide_dim + 3 * position_dim + 22 + 30
            n_cand = len(self._candidates_array)
            self.candidate_dense.build(tf.TensorShape([None, n_cand, candidate_width]))
            hidden_shape = tf.TensorShape([None, n_cand, self.candidate_hidden_dim])
            self.candidate_dropout.build(hidden_shape)
            self.candidate_dense_2.build(hidden_shape)
            self.candidate_score.build(tf.TensorShape([None, n_cand, max(self.candidate_hidden_dim // 2, 8)]))
            self.aggregate_dense.build(tf.TensorShape([None, self.n_bins, 6]))
            self.aggregate_score.build(tf.TensorShape([None, self.n_bins, self.aggregation_hidden_dim]))
            self.guide_gate.build(tf.TensorShape([None, guide_dim]))
            super().build(input_shape)

        @staticmethod
        def _safe_one_hot(tokens):
            return tf.one_hot(tf.cast(tokens, tf.int32) - 1, depth=4, dtype=tf.float32)

        def _sequence_features(self, tokens):
            left = self.source_candidates[:, 0]
            right = self.source_candidates[:, 1]
            length = self.source_candidates[:, 2]
            outer_left_available = left > 0
            outer_right_available = right + 1 < self.sequence_length

            left_token = tf.gather(tokens, left, axis=1)
            right_token = tf.gather(tokens, right, axis=1)
            outer_left_token = tf.where(
                outer_left_available[None, :],
                tf.gather(tokens, tf.maximum(left - 1, 0), axis=1),
                0,
            )
            outer_right_token = tf.where(
                outer_right_available[None, :],
                tf.gather(tokens, tf.minimum(right + 1, self.sequence_length - 1), axis=1),
                0,
            )

            offset = tf.range(self.max_exact_length, dtype=tf.int32)[None, :]
            template_mask = offset < length[:, None]
            left_template_index = right[:, None] - 1 - offset
            right_template_index = right[:, None] + offset
            left_template_observable = right - length >= 0
            right_template_observable = right + length <= self.sequence_length
            left_template_token = tf.gather(
                tokens, tf.clip_by_value(left_template_index, 0, self.sequence_length - 1), axis=1
            )
            right_template_token = tf.gather(
                tokens, tf.clip_by_value(right_template_index, 0, self.sequence_length - 1), axis=1
            )
            left_template_mask = template_mask[None, :, :] & left_template_observable[None, :, None] & (left_template_token > 0)
            right_template_mask = (
                template_mask[None, :, :] & right_template_observable[None, :, None] & (right_template_token > 0)
            )
            left_template_edge = tf.where(
                left_template_observable[None, :],
                tf.gather(tokens, tf.maximum(right - length, 0), axis=1),
                0,
            )
            right_template_edge = tf.where(
                right_template_observable[None, :],
                tf.gather(tokens, tf.minimum(right + length - 1, self.sequence_length - 1), axis=1),
                0,
            )

            left_onehot = self._safe_one_hot(left_token)
            right_onehot = self._safe_one_hot(right_token)
            outer_left_onehot = self._safe_one_hot(outer_left_token)
            outer_right_onehot = self._safe_one_hot(outer_right_token)
            left_template_edge_onehot = self._safe_one_hot(left_template_edge)
            right_template_edge_onehot = self._safe_one_hot(right_template_edge)
            flank_match = tf.cast((left_token > 0) & (right_token > 0) & tf.equal(left_token, right_token), tf.float32)[..., None]
            flank_count = tf.cast(left_token > 0, tf.float32) + tf.cast(right_token > 0, tf.float32)
            gc_count = left_onehot[..., 1] + left_onehot[..., 2] + right_onehot[..., 1] + right_onehot[..., 2]
            flank_gc = tf.math.divide_no_nan(gc_count, flank_count)[..., None]
            left_template_gc = tf.math.divide_no_nan(
                tf.reduce_sum(
                    (self._safe_one_hot(left_template_token)[..., 1] + self._safe_one_hot(left_template_token)[..., 2])
                    * tf.cast(left_template_mask, tf.float32),
                    axis=2,
                ),
                tf.cast(length[None, :], tf.float32),
            )[..., None]
            right_template_gc = tf.math.divide_no_nan(
                tf.reduce_sum(
                    (self._safe_one_hot(right_template_token)[..., 1] + self._safe_one_hot(right_template_token)[..., 2])
                    * tf.cast(right_template_mask, tf.float32),
                    axis=2,
                ),
                tf.cast(length[None, :], tf.float32),
            )[..., None]
            batch_size = tf.shape(tokens)[0]
            left_observable_tile = tf.tile(tf.cast(left_template_observable[None, :, None], tf.float32), [batch_size, 1, 1])
            right_observable_tile = tf.tile(tf.cast(right_template_observable[None, :, None], tf.float32), [batch_size, 1, 1])
            features = tf.concat(
                [
                    left_onehot,
                    right_onehot,
                    outer_left_onehot,
                    outer_right_onehot,
                    left_template_edge_onehot,
                    right_template_edge_onehot,
                    flank_match,
                    flank_gc,
                    left_observable_tile,
                    right_observable_tile,
                    left_template_gc,
                    right_template_gc,
                ],
                axis=2,
            )
            observable = (left_token > 0) & (right_token > 0)
            return features, observable

        def call(self, inputs, training=None):
            tokens, position_states, guide_state = inputs
            tokens = tf.cast(tokens, tf.int32)
            left = self.source_candidates[:, 0]
            right = self.source_candidates[:, 1]
            left_state = tf.gather(position_states, left, axis=1)
            right_state = tf.gather(position_states, right, axis=1)
            local_offsets = tf.constant([-1, 0, 1, 2], dtype=tf.int32)[None, :]
            local_index = left[:, None] + local_offsets
            local_valid = (local_index >= 0) & (local_index < self.sequence_length)
            local_states = tf.gather(
                position_states, tf.clip_by_value(local_index, 0, self.sequence_length - 1), axis=1
            )
            local_state = tf.math.divide_no_nan(
                tf.reduce_sum(local_states * tf.cast(local_valid[None, :, :, None], local_states.dtype), axis=2),
                tf.reduce_sum(tf.cast(local_valid, local_states.dtype), axis=1)[None, :, None],
            )
            n_candidates = tf.shape(self.candidates)[0]
            guide_tile = tf.tile(guide_state[:, None, :], [1, n_candidates, 1])
            static_tile = tf.tile(self.static_features[None, :, :], [tf.shape(tokens)[0], 1, 1])
            sequence_features, observable = self._sequence_features(tokens)
            paired = tf.concat([guide_tile, left_state, right_state, local_state, static_tile, sequence_features], axis=2)
            hidden = self.candidate_dense(paired)
            hidden = self.candidate_dropout(hidden, training=training)
            hidden = self.candidate_dense_2(hidden)
            score = tf.squeeze(self.candidate_score(hidden), axis=2)

            aggregate_rows = []
            availability_rows = []
            target_lengths = self._candidates_array[:, 2]
            for bin_index in range(self.n_bins):
                length = bin_index + 1
                candidate_rows = np.flatnonzero(target_lengths == length).astype(np.int32)
                if len(candidate_rows) == 0:
                    zeros = tf.zeros(tf.shape(tokens)[0], dtype=tf.float32)
                    aggregate_rows.append(tf.stack([zeros] * 6, axis=1))
                    availability_rows.append(zeros)
                    continue
                row_index = tf.constant(candidate_rows, dtype=tf.int32)
                local_score = tf.gather(score, row_index, axis=1)
                local_observable = tf.gather(observable, row_index, axis=1)
                local_weight = tf.cast(local_observable, tf.float32)
                count = tf.reduce_sum(local_weight, axis=1)
                available = count > 0
                masked_score = tf.where(local_observable, local_score, tf.cast(-1e9, local_score.dtype))
                log_mean_exp = tf.reduce_logsumexp(masked_score, axis=1) - tf.math.log(tf.maximum(count, 1.0))
                maximum = tf.reduce_max(masked_score, axis=1)
                mean = tf.math.divide_no_nan(tf.reduce_sum(local_score * local_weight, axis=1), count)
                support = tf.math.divide_no_nan(tf.reduce_sum(tf.math.sigmoid(local_score) * local_weight, axis=1), count)
                log_mean_exp = tf.where(available, log_mean_exp, 0.0)
                maximum = tf.where(available, maximum, 0.0)
                aggregate_rows.append(
                    tf.stack(
                        [
                            log_mean_exp,
                            maximum,
                            mean,
                            support,
                            tf.fill(tf.shape(count), tf.cast(length / float(self.max_exact_length), tf.float32)),
                            tf.math.log1p(count) / tf.math.log1p(tf.cast(self.sequence_length - 1, tf.float32)),
                        ],
                        axis=1,
                    )
                )
                availability_rows.append(tf.cast(available, tf.float32))
            aggregate = tf.stack(aggregate_rows, axis=1)
            availability = tf.stack(availability_rows, axis=1)
            raw_residual = tf.squeeze(self.aggregate_score(self.aggregate_dense(aggregate)), axis=2)
            bounded_residual = self.residual_limit * tf.math.tanh(raw_residual)
            gate = self.guide_gate(guide_state)
            residual = bounded_residual * availability * gate
            if self.return_candidate_scores:
                return residual, score
            return residual

        def compute_output_shape(self, input_shape):
            residual_shape = tf.TensorShape([input_shape[0][0], self.n_bins])
            if self.return_candidate_scores:
                return residual_shape, tf.TensorShape([input_shape[0][0], len(self._candidates_array)])
            return residual_shape

        def compute_mask(self, inputs, mask=None):
            del inputs, mask
            return None

    custom_objects = {
        name: layer
        for layer, names in (
            (AttentionPooling, ("AttentionPooling", "cas12i_repair>AttentionPooling")),
            (ExpectedLengthFromPMF, ("ExpectedLengthFromPMF", "cas12i_repair>ExpectedLengthFromPMF")),
            (BoundedResidual, ("BoundedResidual", "cas12i_repair>BoundedResidual")),
            (
                PortableDeletionEventEvidence,
                ("PortableDeletionEventEvidence", "cas12i_repair>PortableDeletionEventEvidence"),
            ),
            (
                PortableInsertionEventEvidence,
                ("PortableInsertionEventEvidence", "cas12i_repair>PortableInsertionEventEvidence"),
            ),
        )
        for name in names
    }
    return keras, custom_objects


def _extract_length_pmf(raw: Any, *, n: int, width: int, name: str) -> np.ndarray:
    if isinstance(raw, dict):
        raw = raw["length_pmf"]
    elif isinstance(raw, (list, tuple)):
        raw = raw[0]
    values = np.asarray(raw, dtype=np.float32)
    if values.shape != (n, width):
        raise ValueError(f"{name} output shape {values.shape} != {(n, width)}")
    if not np.isfinite(values).all() or np.any(values < 0.0) or not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError(f"{name} output is not a simplex")
    return values


class DeepCas12iSpectrum:
    """Deletion-length and insertion-length networks composed with Activity four-way proportions."""

    def __init__(self, models_dir: Path):
        self.root = Path(models_dir).resolve()
        self.preprocessor = _read_json(self.root / "preprocessor.json")
        self.outcome_labels = _read_json(self.root / "OUTCOME_LABELS.json")
        self.seq_contract = _read_json(self.root / "SEQUENCE2_CONTRACT.json")
        unconditional = self.outcome_labels.get("unconditional_64")
        if not isinstance(unconditional, list) or len(unconditional) != 64:
            raise ValueError("OUTCOME_LABELS.json unconditional_64 must list 64 labels")
        self.unconditional_labels: List[str] = [str(v) for v in unconditional]
        features = self.preprocessor.get("biophysical_features")
        if not isinstance(features, list) or len(features) != 20:
            raise ValueError("Spectrum preprocessor lacks 20 biophysical features")
        self.features: List[str] = [str(v) for v in features]
        self._models: Dict[str, Any] = {}

    def _load_model(self, name: str):
        if name not in self._models:
            keras, custom_objects = _spectrum_runtime()
            self._models[name] = keras.models.load_model(
                self.root / name / "model.keras",
                custom_objects=custom_objects,
                compile=False,
                safe_mode=True,
            )
        return self._models[name]

    def _prepare_inputs(self, table: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if "Sequence2" not in table:
            raise ValueError("input table lacks Sequence2")
        _sequences, tokens = _validate_sequences(table["Sequence2"])
        missing = [name for name in self.features if name not in table]
        if missing:
            raise ValueError(f"input table lacks biophysical features: {missing}")
        raw = table.loc[:, self.features].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("biophysical features must be finite")
        scale_meta = self.preprocessor["scale_meta"]
        continuous_idx = np.asarray(scale_meta["continuous_idx"], dtype=np.int64)
        mean = np.asarray(scale_meta["scaler_mean"], dtype=np.float32)
        scale = np.asarray(scale_meta["scaler_scale"], dtype=np.float32)
        scaled = raw.copy()
        scaled[:, continuous_idx] = (scaled[:, continuous_idx] - mean[None, :]) / scale[None, :]
        active = set(scale_meta.get("active_features", self.features))
        for idx, feat in enumerate(self.features):
            if feat not in active:
                scaled[:, idx] = 0.0
        if not np.isfinite(scaled).all():
            raise ValueError("scaled biophysical features are not finite")
        return tokens, scaled

    def predict(
        self,
        table: pd.DataFrame,
        activity_composition: np.ndarray,
        *,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Predict out-of-frame score, 46-bin conditional deletion PMF, and 64-way composed PMF."""
        tokens, bio = self._prepare_inputs(table)
        n = len(tokens)
        comp32 = np.asarray(activity_composition, dtype=np.float32)
        if comp32.shape != (n, 4) or not np.isfinite(comp32).all() or np.any(comp32 < 0.0):
            raise ValueError("activity_composition must have shape (n, 4) and be nonnegative")
        if not np.allclose(comp32.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("activity_composition rows must sum to 1")

        inputs = {"sequence": tokens, "biophysical": bio}
        del_pmf = _extract_length_pmf(
            self._load_model("deletion").predict(inputs, batch_size=int(batch_size), verbose=0),
            n=n,
            width=N_DEL_BINS,
            name="deletion",
        )
        ins_pmf = _extract_length_pmf(
            self._load_model("insertion").predict(inputs, batch_size=int(batch_size), verbose=0),
            n=n,
            width=N_INS_BINS,
            name="insertion",
        )

        p_edit = comp32[:, :3].sum(axis=1)
        class_pmf = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
        positive = p_edit > 0.0
        class_pmf[positive] = comp32[positive, :3] / p_edit[positive, None]

        cond_63 = np.concatenate(
            [
                class_pmf[:, 0:1] * del_pmf,
                class_pmf[:, 1:2] * ins_pmf,
                class_pmf[:, 2:3],
            ],
            axis=1,
        ).astype(np.float32)
        uncond_64 = np.concatenate(
            [
                (1.0 - p_edit)[:, None],
                p_edit[:, None] * cond_63,
            ],
            axis=1,
        ).astype(np.float32)

        if not np.allclose(uncond_64.sum(axis=1), 1.0, atol=1e-5) or not np.allclose(
            uncond_64[:, 0], comp32[:, 3], atol=1e-5
        ):
            raise RuntimeError("composed 64-outcome distribution violates simplex or residual identity")

        oof = out_of_frame_from_del_pmf(del_pmf)
        out = pd.DataFrame({"predicted_out_of_frame": oof})
        cond_df = pd.DataFrame(del_pmf.astype(np.float64), columns=list(COND_DEL_COLUMNS))
        uncond_df = pd.DataFrame(uncond_64.astype(np.float64), columns=self.unconditional_labels)
        return pd.concat([out, cond_df, uncond_df], axis=1)
