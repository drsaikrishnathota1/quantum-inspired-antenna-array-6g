# Quantum-Inspired Machine Learning for Reconfigurable Antenna Array Design in 6G Space-Air-Ground Networks

This repository contains a complete reproducible Python codebase for an IEEE AWPL-style analytical study of phase-only reconfigurable uniform linear antenna array design.

The study compares a quantum-inspired binary optimizer against classical baselines for steering a 16-element half-wavelength uniform linear array toward selected target angles in a narrowband far-field array-factor model.

## Important Scope Statement

This is an analytical array-factor simulation. It is not a CST, HFSS, FEKO, or measured full-wave electromagnetic validation. The model is intended for reproducible optimization comparison and paper-style numerical analysis, not final hardware signoff.

## Features

- Python 3.10+ implementation
- Standard scientific libraries only: `numpy`, `scipy`, `pandas`, `matplotlib`
- Uniform linear array with `N = 16` elements
- Half-wavelength spacing
- Narrowband far-field array factor
- Pattern evaluation on a deterministic `-90 deg` to `90 deg` grid with `1 deg` spacing
- Target steering angles: `-30`, `-15`, `0`, `15`, and `30` degrees
- Objective function rewarding target-angle gain and penalizing sidelobe level outside the main-beam exclusion region
- Baselines:
  - Uniform phase steering
  - Random search
  - Particle swarm optimization
  - Continuous differential-evolution reference
- Quantum-inspired binary optimizer using probabilistic bit amplitudes for quantized phase states
- Phase quantization:
  - 2-bit phase states
  - 3-bit phase states
  - Continuous reference
- At least 30 deterministic independent seeds per method and target angle
- Robustness experiments:
  - Phase noise standard deviations of `2`, `5`, and `10` degrees
  - Random element failure probabilities of `0%`, `5%`, and `10%`

## Repository Layout

```text
.
├── run_experiments.py
├── requirements.txt
├── limitations.md
├── src/
│   ├── antenna.py
│   ├── experiments.py
│   └── optimizers.py
├── results/
└── figures/
```

## How to Run

```bash
pip install -r requirements.txt
python run_experiments.py
```

The run is deterministic. All random number generators are seeded from fixed integer seeds.

## Outputs

CSV files are written to `results/`:

- `results_summary.csv`: mean, standard deviation, best, and worst sidelobe level and target gain by method and target angle
- `all_runs.csv`: every seed-level result
- `convergence_history.csv`: optimizer convergence histories
- `robustness_results.csv`: phase-noise and element-failure robustness trials

Figures are written to `figures/` at 300 dpi:

- Radiation pattern figures for each method and target angle
- `convergence_plot.png`
- `robustness_plot.png`

## Model

The array factor for a phase-only uniform linear array is evaluated as

```text
AF(theta) = |sum_n a_n exp(j (n k d sin(theta) + phi_n))| / sum_n |a_n|
```

where:

- `N = 16`
- `d = lambda / 2`
- `phi_n` is the optimized phase excitation of element `n`
- `a_n` is the element amplitude, used for element-failure robustness experiments

The target gain is the normalized array-factor magnitude at the steering angle. Sidelobe level is computed as the maximum response outside a `±10 deg` exclusion region around the target angle, reported relative to the target-angle response in dB.

## Optimizers

The quantum-inspired binary optimizer represents each element phase as a bit string. A probability vector over bit values is sampled to produce candidate phase-state assignments. After each generation, the probability vector is moved toward elite samples and lightly mutated to preserve exploration.

This is a compact quantum-inspired population search model based on probabilistic bit amplitudes. It is not a quantum hardware simulation and does not require a quantum computing framework.

## Reproducibility

The default experiment evaluates:

- 5 target angles
- 10 method/quantization configurations
- 30 seeds per configuration
- 50 robustness trials for each best method-target solution under every phase-noise and element-failure setting

The stochastic optimizers and continuous reference use deliberately modest deterministic iteration budgets so the complete study is reproducible on a laptop. Increase the iteration counts in `src/optimizers.py` for a heavier offline sweep.

No nonstandard dependencies, proprietary solvers, or external datasets are required.
