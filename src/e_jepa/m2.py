"""M2 resistance learning from cross-probe action/force/motion traces.

Object identity and physical properties are evaluation-only metadata. The
training API receives contact-track identifiers, which encode continuity of
one uninterrupted contact episode, never simulator object IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _matrix(value: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2:
        raise ValueError(f"{name} must have shape (T, D), T >= 2")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _summary(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.concatenate([
        values.mean(axis=0),
        np.sqrt(np.mean(values**2, axis=0)),
        np.max(np.abs(values), axis=0),
    ])


@dataclass(frozen=True)
class ProbeTrace:
    """One bounded action probe and its measured contact response.

    force is the three-axis quasi-static tactile-pad reaction-force estimate.
    motion contains local tactile-skin deflection and its per-step change; it
    is not silently treated as whole-object displacement. Evaluation metadata is excluded
    from every feature and training function.
    """
    action: NDArray[np.float64]
    force: NDArray[np.float64]
    motion: NDArray[np.float64]
    contact_track_id: int
    probe_id: int
    evaluation_object_id: int | None = None
    evaluation_properties: dict[str, float] | None = None
    nuisance: dict[str, float | str] | None = None

    def __post_init__(self) -> None:
        action = _matrix(self.action, "action")
        force = _matrix(self.force, "force")
        motion = _matrix(self.motion, "motion")
        if not (len(action) == len(force) == len(motion)):
            raise ValueError("action, force and motion must have equal time lengths")
        if self.contact_track_id < 0 or self.probe_id < 0:
            raise ValueError("contact_track_id and probe_id must be non-negative")

    @property
    def support_features(self) -> NDArray[np.float64]:
        return np.concatenate([
            _summary(self.action), _summary(self.force), _summary(self.motion)
        ])

    @property
    def query_action_features(self) -> NDArray[np.float64]:
        return _summary(self.action)

    @property
    def response_features(self) -> NDArray[np.float64]:
        return np.concatenate([_summary(self.force), _summary(self.motion)])


@dataclass(frozen=True)
class CrossProbePairs:
    """Training pairs contain sensor/action features, never object IDs."""
    support: NDArray[np.float64]
    query: NDArray[np.float64]
    query_action: NDArray[np.float64]
    query_response: NDArray[np.float64]
    same_track: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.support.shape[0])


def build_cross_probe_pairs(
    traces: Iterable[ProbeTrace], *, negatives_per_anchor: int = 1,
    seed: int = 0,
) -> CrossProbePairs:
    """Build positives from continuous contact and negatives from other tracks."""
    items = list(traces)
    if negatives_per_anchor < 0:
        raise ValueError("negatives_per_anchor must be non-negative")
    groups: dict[int, list[ProbeTrace]] = {}
    for trace in items:
        groups.setdefault(trace.contact_track_id, []).append(trace)
    eligible = {key: value for key, value in groups.items() if len(value) >= 2}
    if len(eligible) < 2:
        raise ValueError("need at least two contact tracks with two or more probes each")

    rng = np.random.default_rng(seed)
    support, query, query_action, response, labels = [], [], [], [], []
    track_ids = sorted(eligible)
    for track_id in track_ids:
        group = sorted(eligible[track_id], key=lambda item: item.probe_id)
        other_tracks = [key for key in track_ids if key != track_id]
        for anchor_index, anchor in enumerate(group):
            for query_index, target in enumerate(group):
                if anchor_index == query_index:
                    continue
                support.append(anchor.support_features)
                query.append(target.support_features)
                query_action.append(target.query_action_features)
                response.append(target.response_features)
                labels.append(1.0)
            for _ in range(negatives_per_anchor):
                negative_track = int(rng.choice(other_tracks))
                target = eligible[negative_track][
                    int(rng.integers(0, len(eligible[negative_track])))
                ]
                support.append(anchor.support_features)
                query.append(target.support_features)
                query_action.append(target.query_action_features)
                response.append(target.response_features)
                labels.append(0.0)

    return CrossProbePairs(
        support=np.stack(support), query=np.stack(query),
        query_action=np.stack(query_action), query_response=np.stack(response),
        same_track=np.asarray(labels, dtype=np.float64),
    )


class ResistanceEncoder:
    """Learn r with cross-probe response prediction and a contrastive objective.

    The conditional decoder predicts the response of a different probe from
    the support resistance latent and the query action. fit() has no parameter
    or object-identity arguments.
    """
    def __init__(
        self, *, latent_dim: int = 8, learning_rate: float = 0.01,
        epochs: int = 600, contrastive_weight: float = 0.2,
        margin: float = 1.0, ridge: float = 1e-3, seed: int = 0,
    ) -> None:
        if latent_dim < 1 or learning_rate <= 0 or epochs < 1:
            raise ValueError("latent_dim, learning_rate and epochs must be positive")
        if contrastive_weight < 0 or margin <= 0 or ridge < 0:
            raise ValueError("invalid loss or regularisation parameter")
        self.latent_dim = int(latent_dim)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.contrastive_weight = float(contrastive_weight)
        self.margin = float(margin)
        self.ridge = float(ridge)
        self.seed = int(seed)
        self.fitted = False
        self.history: list[float] = []

    @staticmethod
    def _scale_fit(values: NDArray[np.float64]):
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale[scale < 1e-8] = 1.0
        return mean, scale

    @staticmethod
    def _adam_step(params, grads, first, second, step, learning_rate):
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (param, grad) in enumerate(zip(params, grads)):
            first[i] = beta1 * first[i] + (1.0 - beta1) * grad
            second[i] = beta2 * second[i] + (1.0 - beta2) * (grad * grad)
            mhat = first[i] / (1.0 - beta1**step)
            vhat = second[i] / (1.0 - beta2**step)
            param -= learning_rate * mhat / (np.sqrt(vhat) + eps)

    def fit(self, pairs: CrossProbePairs) -> "ResistanceEncoder":
        if len(pairs) < 2 or not np.isfinite(pairs.support).all():
            raise ValueError("pairs must contain finite training data")
        arrays = [pairs.query, pairs.query_action, pairs.query_response]
        if any(len(value) != len(pairs) for value in arrays):
            raise ValueError("pair arrays must have matching rows")
        if not np.isin(pairs.same_track, [0.0, 1.0]).all():
            raise ValueError("same_track must contain binary labels")
        positive = pairs.same_track > 0.5
        if positive.sum() < 2 or (~positive).sum() < 1:
            raise ValueError("training needs at least two positive and one negative pair")

        self.x_mean, self.x_scale = self._scale_fit(
            np.concatenate([pairs.support, pairs.query], axis=0)
        )
        self.q_mean, self.q_scale = self._scale_fit(pairs.query_action)
        self.y_mean, self.y_scale = self._scale_fit(pairs.query_response[positive])
        x1 = (pairs.support - self.x_mean) / self.x_scale
        x2 = (pairs.query - self.x_mean) / self.x_scale
        q = (pairs.query_action - self.q_mean) / self.q_scale
        y = (pairs.query_response - self.y_mean) / self.y_scale

        rng = np.random.default_rng(self.seed)
        input_dim, action_dim = x1.shape[1], q.shape[1]
        response_dim = y.shape[1]
        self.W = rng.normal(0.0, np.sqrt(2.0 / (input_dim + self.latent_dim)),
                            size=(input_dim, self.latent_dim))
        self.b = np.zeros(self.latent_dim)
        self.V = rng.normal(0.0, 0.03,
                            size=(self.latent_dim + action_dim, response_dim))
        self.c = np.zeros(response_dim)
        params = [self.W, self.b, self.V, self.c]
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        n_positive = int(positive.sum())
        n_negative = int((~positive).sum())

        for epoch in range(1, self.epochs + 1):
            z1 = np.tanh(x1 @ self.W + self.b)
            z2 = np.tanh(x2 @ self.W + self.b)
            decoder_input = np.concatenate([z1, q], axis=1)
            prediction = decoder_input @ self.V + self.c
            error = prediction[positive] - y[positive]
            prediction_loss = float(np.mean(error**2))
            grad_prediction = np.zeros_like(prediction)
            grad_prediction[positive] = 2.0 * error / (n_positive * response_dim)
            grad_V = decoder_input.T @ grad_prediction + self.ridge * self.V
            grad_c = grad_prediction.sum(axis=0)
            grad_z1 = grad_prediction @ self.V[:self.latent_dim].T

            difference = z1 - z2
            distance = np.sqrt(np.sum(difference**2, axis=1) + 1e-12)
            positive_loss = float(np.mean(distance[positive]**2))
            negative_gap = np.maximum(self.margin - distance[~positive], 0.0)
            negative_loss = float(np.mean(negative_gap**2))
            contrastive_loss = positive_loss + negative_loss
            grad_distance = np.zeros(len(pairs))
            grad_distance[positive] = 2.0 * distance[positive] / n_positive
            active_negative = (~positive) & (distance < self.margin)
            grad_distance[active_negative] = (
                -2.0 * (self.margin - distance[active_negative]) / n_negative
            )
            grad_difference = (
                grad_distance[:, None] * difference
                / np.maximum(distance[:, None], 1e-8)
            )
            grad_z1 += self.contrastive_weight * grad_difference
            grad_z2 = -self.contrastive_weight * grad_difference
            dz1 = grad_z1 * (1.0 - z1**2)
            dz2 = grad_z2 * (1.0 - z2**2)
            grad_W = x1.T @ dz1 + x2.T @ dz2
            grad_b = dz1.sum(axis=0) + dz2.sum(axis=0)
            total_loss = prediction_loss + self.contrastive_weight * contrastive_loss
            self.history.append(total_loss)
            self._adam_step(params, [grad_W, grad_b, grad_V, grad_c],
                            first, second, epoch, self.learning_rate)

        q_pos, y_pos = q[positive], y[positive]
        design = np.concatenate([q_pos, np.ones((len(q_pos), 1))], axis=1)
        penalty = np.eye(design.shape[1]) * self.ridge
        penalty[-1, -1] = 0.0
        self.query_only_weights = np.linalg.solve(
            design.T @ design + penalty, design.T @ y_pos
        )
        self.input_dim, self.action_dim, self.response_dim = (
            input_dim, action_dim, response_dim
        )
        self.fitted = True
        return self

    def _encode_features(self, features: ArrayLike) -> NDArray[np.float64]:
        if not self.fitted:
            raise RuntimeError("fit the encoder before use")
        values = np.asarray(features, dtype=np.float64)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.input_dim:
            raise ValueError("support features have the wrong shape")
        if not np.isfinite(values).all():
            raise ValueError("support features must be finite")
        return np.tanh(((values - self.x_mean) / self.x_scale) @ self.W + self.b)

    def encode(self, trace: ProbeTrace) -> NDArray[np.float64]:
        return self._encode_features(trace.support_features)[0]

    def predict_response(self, support: ProbeTrace, query: ProbeTrace) -> NDArray[np.float64]:
        z = self._encode_features(support.support_features)
        q = (query.query_action_features[None, :] - self.q_mean) / self.q_scale
        prediction = np.concatenate([z, q], axis=1) @ self.V + self.c
        return prediction[0] * self.y_scale + self.y_mean

    def predict_query_only(self, query: ProbeTrace) -> NDArray[np.float64]:
        if not self.fitted:
            raise RuntimeError("fit the encoder before use")
        q = (query.query_action_features - self.q_mean) / self.q_scale
        design = np.concatenate([q, [1.0]])
        return design @ self.query_only_weights * self.y_scale + self.y_mean


def evaluate_cross_probe(
    model: ResistanceEncoder, pairs: Iterable[tuple[ProbeTrace, ProbeTrace]],
) -> dict[str, float | int]:
    pair_list = list(pairs)
    if not pair_list:
        raise ValueError("at least one held-out pair is required")
    errors, baseline_errors = [], []
    for support, query in pair_list:
        target = query.response_features
        errors.append(model.predict_response(support, query) - target)
        baseline_errors.append(model.predict_query_only(query) - target)
    error, baseline = np.concatenate(errors), np.concatenate(baseline_errors)
    rmse = float(np.sqrt(np.mean(error**2)))
    baseline_rmse = float(np.sqrt(np.mean(baseline**2)))
    return {
        "pairs": len(pair_list),
        "cross_probe_rmse": rmse,
        "query_only_rmse": baseline_rmse,
        "relative_improvement": (
            float(1.0 - rmse / baseline_rmse) if baseline_rmse > 0 else 0.0
        ),
    }


def evaluate_reidentification(
    model: ResistanceEncoder, references: Iterable[ProbeTrace],
    queries: Iterable[ProbeTrace],
) -> dict[str, float | int]:
    """Top-1 retrieval across a gap; object IDs are read only by this evaluator."""
    refs, tests = list(references), list(queries)
    if not refs or not tests:
        raise ValueError("references and queries must be non-empty")
    if any(item.evaluation_object_id is None for item in refs + tests):
        raise ValueError("evaluation_object_id is required for re-identification")
    ref_ids = sorted({int(item.evaluation_object_id) for item in refs})
    if len(ref_ids) < 2:
        raise ValueError("re-identification requires at least two candidate objects")
    ref_embeddings = []
    for object_id in ref_ids:
        selected = [model.encode(item) for item in refs
                    if item.evaluation_object_id == object_id]
        vector = np.mean(selected, axis=0)
        ref_embeddings.append(vector / max(np.linalg.norm(vector), 1e-8))
    reference_matrix = np.stack(ref_embeddings)
    correct = 0
    for query in tests:
        embedding = model.encode(query)
        embedding = embedding / max(np.linalg.norm(embedding), 1e-8)
        predicted_id = ref_ids[int(np.argmax(reference_matrix @ embedding))]
        correct += int(predicted_id == query.evaluation_object_id)
    return {
        "queries": len(tests), "candidates": len(ref_ids),
        "top1_accuracy": float(correct / len(tests)),
    }


def evaluate_property_sensitivity(
    model: ResistanceEncoder, traces: Iterable[ProbeTrace],
    property_names: tuple[str, ...] = ("mass", "friction", "stiffness", "damping"),
) -> dict[str, float | int]:
    """Evaluation-only relation between latent distance and physical differences."""
    items = [item for item in traces if item.evaluation_properties is not None]
    if len(items) < 3:
        raise ValueError("at least three traces with evaluation properties are required")
    distances, differences = [], []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            distances.append(float(np.linalg.norm(model.encode(items[i]) - model.encode(items[j]))))
            common = [name for name in property_names
                      if name in items[i].evaluation_properties
                      and name in items[j].evaluation_properties]
            if common:
                differences.append(float(np.mean([
                    abs(np.log(max(items[i].evaluation_properties[name], 1e-8))
                        - np.log(max(items[j].evaluation_properties[name], 1e-8)))
                    for name in common
                ])))
            else:
                differences.append(0.0)
    if np.std(distances) < 1e-12 or np.std(differences) < 1e-12:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(distances, differences)[0, 1])
    return {
        "pairs": len(distances),
        "latent_physics_distance_correlation": correlation,
    }


def evaluate_nuisance_invariance(
    model: ResistanceEncoder, traces: Iterable[ProbeTrace], nuisance_key: str,
) -> dict[str, float | int | str]:
    """Measure same-object latent stability across a named nuisance variable.

    Object IDs and nuisance metadata are evaluation-only. Lower cross-condition
    distance relative to between-object distance is desirable.
    """
    items = [
        item for item in traces
        if item.evaluation_object_id is not None
        and item.nuisance is not None
        and nuisance_key in item.nuisance
    ]
    if len(items) < 3:
        raise ValueError("at least three labelled evaluation traces are required")
    embeddings = [model.encode(item) for item in items]
    cross_condition_distances, same_condition_distances, between_object_distances = [], [], []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            distance = float(np.linalg.norm(embeddings[i] - embeddings[j]))
            same_object = items[i].evaluation_object_id == items[j].evaluation_object_id
            same_nuisance = items[i].nuisance[nuisance_key] == items[j].nuisance[nuisance_key]
            if same_object and same_nuisance:
                same_condition_distances.append(distance)
            elif same_object:
                cross_condition_distances.append(distance)
            else:
                between_object_distances.append(distance)
    if not cross_condition_distances or not between_object_distances:
        raise ValueError("evaluation data needs same-object condition changes and different objects")
    cross_mean = float(np.mean(cross_condition_distances))
    between_mean = float(np.mean(between_object_distances))
    same_mean = (
        float(np.mean(same_condition_distances)) if same_condition_distances else 0.0
    )
    return {
        "nuisance_key": nuisance_key,
        "cross_condition_pairs": len(cross_condition_distances),
        "same_condition_pairs": len(same_condition_distances),
        "between_object_pairs": len(between_object_distances),
        "same_object_cross_condition_distance": cross_mean,
        "same_object_same_condition_distance": same_mean,
        "between_object_distance": between_mean,
        "cross_condition_to_between_object_ratio": (
            float(cross_mean / between_mean) if between_mean > 0 else 0.0
        ),
    }


def _binary_auc(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError("contact evaluation needs positive and negative examples")
    comparisons = (positive[:, None] > negative[None, :]).astype(float)
    ties = (positive[:, None] == negative[None, :]).astype(float)
    return float(np.mean(comparisons + 0.5 * ties))


def evaluate_contact_detection(
    labels: ArrayLike, prediction_residual: ArrayLike, touch_force: ArrayLike,
) -> dict[str, float | int]:
    """Compare M1 residual score with raw tactile-force magnitude on held-out labels."""
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    residual = np.asarray(prediction_residual, dtype=np.float64)
    force = np.asarray(touch_force, dtype=np.float64)
    if residual.shape[0] != len(target) or force.shape[0] != len(target):
        raise ValueError("labels, residuals and touch force must have matching rows")
    if not np.isin(target, [0, 1]).all():
        raise ValueError("labels must be binary")
    if not np.isfinite(residual).all() or not np.isfinite(force).all():
        raise ValueError("scores must be finite")
    residual_score = np.linalg.norm(residual.reshape(len(target), -1), axis=1)
    force_score = np.linalg.norm(force.reshape(len(target), -1), axis=1)
    return {
        "examples": len(target),
        "positive_fraction": float(target.mean()),
        "residual_roc_auc": _binary_auc(target, residual_score),
        "raw_touch_roc_auc": _binary_auc(target, force_score),
    }


__all__ = [
    "ProbeTrace", "CrossProbePairs", "build_cross_probe_pairs",
    "ResistanceEncoder", "evaluate_cross_probe",
    "evaluate_reidentification", "evaluate_property_sensitivity",
    "evaluate_nuisance_invariance", "evaluate_contact_detection",
]
