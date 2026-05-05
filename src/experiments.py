"""Experiment runner and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .antenna import (
    ArrayConfig,
    array_factor,
    evaluate_phases,
    failure_amplitudes,
    noisy_phases,
)
from .optimizers import (
    OptimizationResult,
    continuous_reference,
    particle_swarm_optimization,
    quantum_inspired_binary_optimizer,
    random_search,
    uniform_phase_steering,
)


TARGET_ANGLES = [-30, -15, 0, 15, 30]
SEEDS = list(range(30))
QUANTIZATION_BITS = [2, 3]
PHASE_NOISE_STD_DEG = [2, 5, 10]
FAILURE_PROBABILITIES = [0.0, 0.05, 0.10]


def method_suite() -> list[tuple[str, int | None, Callable[..., OptimizationResult]]]:
    """Return the methods evaluated in the main study."""

    return [
        ("uniform", 2, uniform_phase_steering),
        ("uniform", 3, uniform_phase_steering),
        ("uniform", None, uniform_phase_steering),
        ("random", 2, random_search),
        ("random", 3, random_search),
        ("pso", 2, particle_swarm_optimization),
        ("pso", 3, particle_swarm_optimization),
        ("qibo", 2, quantum_inspired_binary_optimizer),
        ("qibo", 3, quantum_inspired_binary_optimizer),
        ("continuous", None, continuous_reference),
    ]


def _run_method(
    method_name: str,
    num_bits: int | None,
    target_angle: int,
    seed: int,
    config: ArrayConfig,
) -> OptimizationResult:
    """Dispatch an optimizer with a consistent interface."""

    if method_name == "uniform":
        return uniform_phase_steering(target_angle, config, num_bits=num_bits)
    if method_name == "random":
        return random_search(target_angle, config, num_bits=num_bits or 2, seed=seed)
    if method_name == "pso":
        return particle_swarm_optimization(target_angle, config, num_bits=num_bits or 2, seed=seed)
    if method_name == "qibo":
        return quantum_inspired_binary_optimizer(target_angle, config, num_bits=num_bits or 2, seed=seed)
    if method_name == "continuous":
        return continuous_reference(target_angle, config, seed=seed)
    raise ValueError(f"Unknown method: {method_name}")


def run_all_experiments(base_dir: Path) -> None:
    """Run the full deterministic experiment suite and save CSVs/figures."""

    config = ArrayConfig()
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, float | int | str]] = []
    history_rows: list[dict[str, float | int | str]] = []
    best_by_method_target: dict[tuple[str, int], OptimizationResult] = {}
    best_score_by_method_target: dict[tuple[str, int], float] = {}

    for target_angle in TARGET_ANGLES:
        for method_name, num_bits, _ in method_suite():
            for seed in SEEDS:
                run_seed = 10_000 * (TARGET_ANGLES.index(target_angle) + 1) + 101 * seed
                if num_bits is not None:
                    run_seed += num_bits
                result = _run_method(method_name, num_bits, target_angle, run_seed, config)
                metrics = evaluate_phases(result.phases_rad, target_angle, config)
                label = result.method

                row = {
                    "target_angle_deg": target_angle,
                    "method": label,
                    "base_method": method_name,
                    "quantization_bits": "continuous" if num_bits is None else num_bits,
                    "seed": seed,
                    "objective_score": result.best_score,
                    **metrics,
                }
                all_rows.append(row)

                for iteration, score in enumerate(result.history):
                    history_rows.append(
                        {
                            "target_angle_deg": target_angle,
                            "method": label,
                            "quantization_bits": "continuous" if num_bits is None else num_bits,
                            "seed": seed,
                            "iteration": iteration,
                            "best_objective_score": score,
                        }
                    )

                key = (label, target_angle)
                if result.best_score > best_score_by_method_target.get(key, -np.inf):
                    best_score_by_method_target[key] = result.best_score
                    best_by_method_target[key] = result

    all_runs = pd.DataFrame(all_rows)
    histories = pd.DataFrame(history_rows)
    summary = (
        all_runs.groupby(["target_angle_deg", "method", "quantization_bits"], as_index=False)
        .agg(
            mean_sidelobe_level_db=("sidelobe_level_db", "mean"),
            std_sidelobe_level_db=("sidelobe_level_db", "std"),
            best_sidelobe_level_db=("sidelobe_level_db", "min"),
            worst_sidelobe_level_db=("sidelobe_level_db", "max"),
            mean_target_gain_db=("target_gain_db", "mean"),
            std_target_gain_db=("target_gain_db", "std"),
            best_target_gain_db=("target_gain_db", "max"),
            worst_target_gain_db=("target_gain_db", "min"),
            mean_objective_score=("objective_score", "mean"),
            std_objective_score=("objective_score", "std"),
        )
        .sort_values(["target_angle_deg", "method"])
    )

    all_runs.to_csv(results_dir / "all_runs.csv", index=False)
    histories.to_csv(results_dir / "convergence_history.csv", index=False)
    summary.to_csv(results_dir / "results_summary.csv", index=False)

    robustness = run_robustness(best_by_method_target, config)
    robustness.to_csv(results_dir / "robustness_results.csv", index=False)

    plot_radiation_patterns(best_by_method_target, config, figures_dir)
    plot_convergence(histories, figures_dir)
    plot_robustness(robustness, figures_dir)


def run_robustness(
    best_by_method_target: dict[tuple[str, int], OptimizationResult],
    config: ArrayConfig,
    trials: int = 50,
) -> pd.DataFrame:
    """Evaluate phase-noise and random-element-failure robustness."""

    rows: list[dict[str, float | int | str]] = []
    for (method, target_angle), result in best_by_method_target.items():
        for phase_noise in PHASE_NOISE_STD_DEG:
            for failure_probability in FAILURE_PROBABILITIES:
                for trial in range(trials):
                    seed = 70_000 + 17 * trial + 101 * target_angle + len(method)
                    rng = np.random.default_rng(seed)
                    perturbed = noisy_phases(result.phases_rad, phase_noise, rng)
                    amplitudes = failure_amplitudes(
                        config.num_elements,
                        failure_probability,
                        rng,
                    )
                    metrics = evaluate_phases(
                        perturbed,
                        target_angle,
                        config,
                        amplitudes=amplitudes,
                    )
                    rows.append(
                        {
                            "target_angle_deg": target_angle,
                            "method": method,
                            "phase_noise_std_deg": phase_noise,
                            "element_failure_probability": failure_probability,
                            "trial": trial,
                            **metrics,
                        }
                    )
    return pd.DataFrame(rows)


def plot_radiation_patterns(
    best_by_method_target: dict[tuple[str, int], OptimizationResult],
    config: ArrayConfig,
    figures_dir: Path,
) -> None:
    """Save radiation pattern figures for each method and target angle."""

    angles = config.angle_grid_deg
    for (method, target_angle), result in best_by_method_target.items():
        af = array_factor(result.phases_rad, angles, config)
        af_db = 20.0 * np.log10(np.maximum(af, 1e-12))

        plt.figure(figsize=(7.0, 4.5))
        plt.plot(angles, af_db, linewidth=2.0)
        plt.axvline(target_angle, color="tab:red", linestyle="--", linewidth=1.2, label="Target")
        plt.axvspan(
            target_angle - config.exclusion_deg,
            target_angle + config.exclusion_deg,
            color="tab:red",
            alpha=0.08,
            label="Main-beam exclusion",
        )
        plt.ylim(-60, 1)
        plt.xlim(config.angle_min_deg, config.angle_max_deg)
        plt.grid(True, alpha=0.3)
        plt.xlabel("Angle (deg)")
        plt.ylabel("Normalized array factor (dB)")
        plt.title(f"Radiation Pattern: {method}, target {target_angle} deg")
        plt.legend(loc="lower right")
        plt.tight_layout()
        filename = f"pattern_{method}_target_{target_angle:+d}deg.png".replace("+", "p").replace("-", "m")
        plt.savefig(figures_dir / filename, dpi=300)
        plt.close()


def plot_convergence(histories: pd.DataFrame, figures_dir: Path) -> None:
    """Save mean convergence plot over all target angles and seeds."""

    optimizers = histories[~histories["method"].str.startswith("uniform")].copy()
    grouped = (
        optimizers.groupby(["method", "iteration"], as_index=False)["best_objective_score"]
        .mean()
        .sort_values(["method", "iteration"])
    )

    plt.figure(figsize=(7.5, 4.8))
    for method, frame in grouped.groupby("method"):
        plt.plot(frame["iteration"], frame["best_objective_score"], label=method, linewidth=1.8)
    plt.grid(True, alpha=0.3)
    plt.xlabel("Iteration")
    plt.ylabel("Mean best objective score")
    plt.title("Optimizer Convergence Across Targets and Seeds")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "convergence_plot.png", dpi=300)
    plt.close()


def plot_robustness(robustness: pd.DataFrame, figures_dir: Path) -> None:
    """Save robustness plot for phase noise and element failures."""

    summary = (
        robustness.groupby(
            ["method", "phase_noise_std_deg", "element_failure_probability"],
            as_index=False,
        )["sidelobe_level_db"]
        .mean()
    )

    plt.figure(figsize=(8.0, 5.2))
    for failure_probability, frame in summary.groupby("element_failure_probability"):
        qibo = frame[frame["method"].str.startswith("qibo")]
        if qibo.empty:
            continue
        by_noise = qibo.groupby("phase_noise_std_deg", as_index=False)["sidelobe_level_db"].mean()
        plt.plot(
            by_noise["phase_noise_std_deg"],
            by_noise["sidelobe_level_db"],
            marker="o",
            linewidth=2.0,
            label=f"QIBO mean, failure={failure_probability:.0%}",
        )

    pso = summary[summary["method"].str.startswith("pso")]
    if not pso.empty:
        by_noise = pso.groupby("phase_noise_std_deg", as_index=False)["sidelobe_level_db"].mean()
        plt.plot(
            by_noise["phase_noise_std_deg"],
            by_noise["sidelobe_level_db"],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            label="PSO mean across failures",
        )

    plt.grid(True, alpha=0.3)
    plt.xlabel("Phase noise standard deviation (deg)")
    plt.ylabel("Mean sidelobe level (dB, lower is better)")
    plt.title("Robustness Under Phase Noise and Element Failure")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "robustness_plot.png", dpi=300)
    plt.close()

