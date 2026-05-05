"""Classical and quantum-inspired optimizers for phase-only array design."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import differential_evolution

from .antenna import (
    ArrayConfig,
    objective,
    phases_from_indices,
    quantize_phases,
    steering_phases,
)


@dataclass
class OptimizationResult:
    """Container for optimizer output."""

    method: str
    phases_rad: np.ndarray
    best_score: float
    history: list[float]


def uniform_phase_steering(
    target_angle_deg: float,
    config: ArrayConfig,
    num_bits: int | None = None,
) -> OptimizationResult:
    """Closed-form steering-vector baseline."""

    phases = steering_phases(target_angle_deg, config)
    method = "uniform_continuous" if num_bits is None else f"uniform_{num_bits}bit"
    if num_bits is not None:
        phases = quantize_phases(phases, num_bits)
    score = objective(phases, target_angle_deg, config)
    return OptimizationResult(method=method, phases_rad=phases, best_score=score, history=[score])


def random_search(
    target_angle_deg: float,
    config: ArrayConfig,
    num_bits: int,
    seed: int,
    iterations: int = 45,
    population_size: int = 16,
) -> OptimizationResult:
    """Randomly sample quantized phase states."""

    rng = np.random.default_rng(seed)
    num_states = 2**num_bits
    best_score = -np.inf
    best_indices = np.zeros(config.num_elements, dtype=int)
    history: list[float] = []

    for _ in range(iterations):
        candidates = rng.integers(0, num_states, size=(population_size, config.num_elements))
        for indices in candidates:
            phases = phases_from_indices(indices, num_bits)
            score = objective(phases, target_angle_deg, config)
            if score > best_score:
                best_score = score
                best_indices = indices.copy()
        history.append(float(best_score))

    return OptimizationResult(
        method=f"random_{num_bits}bit",
        phases_rad=phases_from_indices(best_indices, num_bits),
        best_score=float(best_score),
        history=history,
    )


def particle_swarm_optimization(
    target_angle_deg: float,
    config: ArrayConfig,
    num_bits: int,
    seed: int,
    iterations: int = 45,
    swarm_size: int = 18,
    inertia: float = 0.70,
    cognitive: float = 1.45,
    social: float = 1.45,
) -> OptimizationResult:
    """Discrete phase-state PSO using rounded continuous particle positions."""

    rng = np.random.default_rng(seed)
    num_states = 2**num_bits
    upper = num_states - 1
    positions = rng.uniform(0.0, upper, size=(swarm_size, config.num_elements))
    velocities = rng.normal(0.0, 0.5, size=positions.shape)

    def decode(pos: np.ndarray) -> np.ndarray:
        return np.rint(np.clip(pos, 0.0, upper)).astype(int)

    personal_best = positions.copy()
    personal_scores = np.full(swarm_size, -np.inf)
    global_best = positions[0].copy()
    global_score = -np.inf
    history: list[float] = []

    for _ in range(iterations):
        for i in range(swarm_size):
            phases = phases_from_indices(decode(positions[i]), num_bits)
            score = objective(phases, target_angle_deg, config)
            if score > personal_scores[i]:
                personal_scores[i] = score
                personal_best[i] = positions[i].copy()
            if score > global_score:
                global_score = score
                global_best = positions[i].copy()

        r1 = rng.random(size=positions.shape)
        r2 = rng.random(size=positions.shape)
        velocities = (
            inertia * velocities
            + cognitive * r1 * (personal_best - positions)
            + social * r2 * (global_best - positions)
        )
        positions = np.clip(positions + velocities, 0.0, upper)
        history.append(float(global_score))

    return OptimizationResult(
        method=f"pso_{num_bits}bit",
        phases_rad=phases_from_indices(decode(global_best), num_bits),
        best_score=float(global_score),
        history=history,
    )


def quantum_inspired_binary_optimizer(
    target_angle_deg: float,
    config: ArrayConfig,
    num_bits: int,
    seed: int,
    iterations: int = 45,
    population_size: int = 20,
    elite_fraction: float = 0.20,
    learning_rate: float = 0.08,
    mutation_strength: float = 0.02,
) -> OptimizationResult:
    """Quantum-inspired binary optimizer with probabilistic bit amplitudes.

    Each candidate is a binary string representing quantized element phase
    states. The probability of observing bit value one acts like a compact
    probability-amplitude model. After each generation, the distribution is
    nudged toward elite sampled strings and lightly mutated.
    """

    rng = np.random.default_rng(seed)
    bit_count = config.num_elements * num_bits
    probabilities = np.full(bit_count, 0.5)
    elite_count = max(1, int(population_size * elite_fraction))
    best_score = -np.inf
    best_bits = np.zeros(bit_count, dtype=int)
    history: list[float] = []

    def bits_to_indices(bits: np.ndarray) -> np.ndarray:
        reshaped = bits.reshape(config.num_elements, num_bits)
        weights = 2 ** np.arange(num_bits - 1, -1, -1)
        return reshaped @ weights

    for _ in range(iterations):
        sampled = rng.random((population_size, bit_count)) < probabilities
        scores = np.empty(population_size)

        for i, bits in enumerate(sampled.astype(int)):
            indices = bits_to_indices(bits)
            phases = phases_from_indices(indices, num_bits)
            scores[i] = objective(phases, target_angle_deg, config)
            if scores[i] > best_score:
                best_score = float(scores[i])
                best_bits = bits.copy()

        elite_indices = np.argsort(scores)[-elite_count:]
        elite_mean = sampled[elite_indices].mean(axis=0)
        probabilities = (1.0 - learning_rate) * probabilities + learning_rate * elite_mean
        probabilities = (1.0 - mutation_strength) * probabilities + 0.5 * mutation_strength
        probabilities = np.clip(probabilities, 0.02, 0.98)
        history.append(float(best_score))

    return OptimizationResult(
        method=f"qibo_{num_bits}bit",
        phases_rad=phases_from_indices(bits_to_indices(best_bits), num_bits),
        best_score=float(best_score),
        history=history,
    )


def continuous_reference(
    target_angle_deg: float,
    config: ArrayConfig,
    seed: int,
    iterations: int = 6,
    population_multiplier: int = 2,
) -> OptimizationResult:
    """Continuous phase reference solved with scipy differential evolution."""

    history: list[float] = []

    def loss(x: np.ndarray) -> float:
        return -objective(np.mod(x, 2.0 * np.pi), target_angle_deg, config)

    def callback(xk: np.ndarray, convergence: float) -> bool:
        history.append(float(-loss(xk)))
        return False

    result = differential_evolution(
        loss,
        bounds=[(0.0, 2.0 * np.pi)] * config.num_elements,
        seed=seed,
        maxiter=iterations,
        popsize=population_multiplier,
        polish=False,
        updating="immediate",
        workers=1,
        callback=callback,
        tol=0.0,
    )
    phases = np.mod(result.x, 2.0 * np.pi)
    score = float(-result.fun)
    if not history:
        history = [score]
    return OptimizationResult(
        method="continuous_reference",
        phases_rad=phases,
        best_score=score,
        history=history,
    )
