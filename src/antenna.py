"""Uniform linear array model and evaluation metrics.

The model in this module is an analytical narrowband far-field array-factor
simulation. It intentionally does not claim full-wave electromagnetic fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


EPS = 1e-12


@dataclass(frozen=True)
class ArrayConfig:
    """Configuration for a uniform linear array."""

    num_elements: int = 16
    spacing_wavelengths: float = 0.5
    exclusion_deg: float = 10.0
    angle_min_deg: float = -90.0
    angle_max_deg: float = 90.0
    angle_step_deg: float = 1.0

    @property
    def angle_grid_deg(self) -> np.ndarray:
        return np.arange(
            self.angle_min_deg,
            self.angle_max_deg + self.angle_step_deg,
            self.angle_step_deg,
        )


def quantized_phase_states(num_bits: int) -> np.ndarray:
    """Return uniformly spaced phase states in radians for a bit depth."""

    if num_bits < 1:
        raise ValueError("num_bits must be positive")
    return np.linspace(0.0, 2.0 * np.pi, 2**num_bits, endpoint=False)


def steering_phases(target_angle_deg: float, config: ArrayConfig) -> np.ndarray:
    """Continuous phase steering law for the target angle."""

    n = np.arange(config.num_elements)
    kd = 2.0 * np.pi * config.spacing_wavelengths
    target_rad = np.deg2rad(target_angle_deg)
    phases = -n * kd * np.sin(target_rad)
    return np.mod(phases, 2.0 * np.pi)


def quantize_phases(phases_rad: np.ndarray, num_bits: int) -> np.ndarray:
    """Quantize phases to the nearest available phase state."""

    states = quantized_phase_states(num_bits)
    phase = np.mod(phases_rad, 2.0 * np.pi)
    distances = np.abs(np.angle(np.exp(1j * (phase[:, None] - states[None, :]))))
    indices = np.argmin(distances, axis=1)
    return states[indices]


def phases_from_indices(indices: np.ndarray, num_bits: int) -> np.ndarray:
    """Decode integer phase-state indices into radians."""

    states = quantized_phase_states(num_bits)
    return states[np.asarray(indices, dtype=int) % len(states)]


def array_factor(
    phases_rad: np.ndarray,
    angles_deg: np.ndarray,
    config: ArrayConfig,
    amplitudes: np.ndarray | None = None,
) -> np.ndarray:
    """Compute normalized magnitude array factor over an angle grid.

    Parameters
    ----------
    phases_rad:
        Element phase excitations in radians.
    angles_deg:
        Observation angles in degrees.
    config:
        Uniform linear array configuration.
    amplitudes:
        Optional real-valued element amplitudes. Failed elements can be modeled
        by setting selected entries to zero.
    """

    phases_rad = np.asarray(phases_rad, dtype=float)
    if amplitudes is None:
        amplitudes = np.ones(config.num_elements)
    amplitudes = np.asarray(amplitudes, dtype=float)

    n = np.arange(config.num_elements)
    kd = 2.0 * np.pi * config.spacing_wavelengths
    angles_rad = np.deg2rad(angles_deg)
    spatial_phase = np.outer(np.sin(angles_rad), n) * kd
    weights = amplitudes * np.exp(1j * phases_rad)
    af = np.abs(np.exp(1j * spatial_phase) @ weights)
    normalizer = np.sum(np.abs(amplitudes)) + EPS
    return af / normalizer


def evaluate_phases(
    phases_rad: np.ndarray,
    target_angle_deg: float,
    config: ArrayConfig,
    amplitudes: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate target gain and sidelobe level for a phase vector."""

    angles = config.angle_grid_deg
    af = array_factor(phases_rad, angles, config, amplitudes=amplitudes)
    target_af = float(
        array_factor(phases_rad, np.array([target_angle_deg]), config, amplitudes=amplitudes)[0]
    )
    exclusion = np.abs(angles - target_angle_deg) <= config.exclusion_deg
    sidelobe_peak = float(np.max(af[~exclusion]))

    target_gain_db = 20.0 * np.log10(target_af + EPS)
    sidelobe_level_db = 20.0 * np.log10((sidelobe_peak + EPS) / (target_af + EPS))
    peak_gain_db = 20.0 * np.log10(float(np.max(af)) + EPS)

    return {
        "target_gain_db": target_gain_db,
        "sidelobe_level_db": sidelobe_level_db,
        "peak_gain_db": peak_gain_db,
        "target_af": target_af,
        "sidelobe_peak_af": sidelobe_peak,
    }


def objective(
    phases_rad: np.ndarray,
    target_angle_deg: float,
    config: ArrayConfig,
    amplitudes: np.ndarray | None = None,
) -> float:
    """Optimization objective.

    The score rewards high normalized gain at the target angle and penalizes
    sidelobes outside the main-beam exclusion region. Larger is better.
    """

    metrics = evaluate_phases(phases_rad, target_angle_deg, config, amplitudes=amplitudes)
    return metrics["target_gain_db"] - metrics["sidelobe_level_db"]


def noisy_phases(
    phases_rad: np.ndarray,
    phase_noise_std_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply independent Gaussian phase noise to each element."""

    noise = rng.normal(0.0, np.deg2rad(phase_noise_std_deg), size=len(phases_rad))
    return np.mod(phases_rad + noise, 2.0 * np.pi)


def failure_amplitudes(
    num_elements: int,
    failure_probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw independent random element failures as zero-amplitude elements."""

    amplitudes = np.ones(num_elements)
    failed = rng.random(num_elements) < failure_probability
    amplitudes[failed] = 0.0
    if np.all(amplitudes == 0.0):
        amplitudes[rng.integers(0, num_elements)] = 1.0
    return amplitudes
