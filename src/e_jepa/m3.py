"""M3 interoceptive viability dynamics and functional valence.

All inputs are agent-side signals supplied by the caller. This module does not
read simulator ground truth and does not model subjective experience.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InteroceptiveState:
    """Bounded internal energy and structural-integrity variables."""

    energy: float = 1.0
    integrity: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (("energy", self.energy), ("integrity", self.integrity)):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")


@dataclass(frozen=True)
class ViabilityConfig:
    """Rates for normalized effort, impact and nutrient-contact inputs."""

    energy_drain_rate: float = 0.04
    energy_refill_rate: float = 0.20
    impact_threshold: float = 0.5
    integrity_damage_rate: float = 0.10
    energy_weight: float = 0.5
    integrity_weight: float = 0.5

    def __post_init__(self) -> None:
        values = (
            self.energy_drain_rate, self.energy_refill_rate,
            self.impact_threshold, self.integrity_damage_rate,
            self.energy_weight, self.integrity_weight,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("configuration values must be finite and non-negative")
        if self.energy_weight + self.integrity_weight <= 0.0:
            raise ValueError("at least one viability weight must be positive")


def update_interoception(
    state: InteroceptiveState,
    *,
    effort: float,
    impact: float,
    nutrient_contact: bool,
    dt: float,
    config: ViabilityConfig = ViabilityConfig(),
) -> InteroceptiveState:
    """Advance internal state from normalized, policy-visible event signals.

    effort and impact are non-negative scalars derived from agent-side
    actuator/tactile/IMU signals. nutrient_contact must come from an
    observable site/contact event, not hidden object identity or coordinates.
    """
    if not math.isfinite(effort) or effort < 0.0:
        raise ValueError("effort must be finite and non-negative")
    if not math.isfinite(impact) or impact < 0.0:
        raise ValueError("impact must be finite and non-negative")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not isinstance(nutrient_contact, bool):
        raise ValueError("nutrient_contact must be a bool")

    energy_delta = -config.energy_drain_rate * effort * dt
    if nutrient_contact:
        energy_delta += config.energy_refill_rate * dt
    damage = config.integrity_damage_rate * max(
        impact - config.impact_threshold, 0.0
    ) * dt
    return InteroceptiveState(
        energy=min(1.0, max(0.0, state.energy + energy_delta)),
        integrity=min(1.0, max(0.0, state.integrity - damage)),
    )


def viability_score(
    state: InteroceptiveState,
    config: ViabilityConfig = ViabilityConfig(),
) -> float:
    """Weighted normalized viability; weights are normalized internally."""
    total = config.energy_weight + config.integrity_weight
    return (
        config.energy_weight * state.energy
        + config.integrity_weight * state.integrity
    ) / total


def viability_valence(
    before: InteroceptiveState,
    after: InteroceptiveState,
    config: ViabilityConfig = ViabilityConfig(),
) -> float:
    """Primitive valence: change in weighted viability, not a feeling claim."""
    return viability_score(after, config) - viability_score(before, config)


def combine_intrinsic_reward(
    valence: float, curiosity: float, *, curiosity_weight: float = 1.0,
) -> float:
    """Combine viability change with a non-negative curiosity bonus."""
    if not math.isfinite(valence):
        raise ValueError("valence must be finite")
    if not math.isfinite(curiosity) or curiosity < 0.0:
        raise ValueError("curiosity must be finite and non-negative")
    if not math.isfinite(curiosity_weight) or curiosity_weight < 0.0:
        raise ValueError("curiosity_weight must be finite and non-negative")
    return valence + curiosity_weight * curiosity


__all__ = [
    "InteroceptiveState", "ViabilityConfig", "update_interoception",
    "viability_score", "viability_valence", "combine_intrinsic_reward",
]
