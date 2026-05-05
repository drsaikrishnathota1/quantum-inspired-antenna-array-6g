"""Run the complete reproducible antenna-array optimization study."""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    """Entry point for the IEEE AWPL-style numerical study."""

    base_dir = Path(__file__).resolve().parent
    os.environ.setdefault("MPLCONFIGDIR", str(base_dir / ".matplotlib_cache"))

    from src.experiments import run_all_experiments

    run_all_experiments(base_dir)
    print("Experiment complete.")
    print(f"Results written to: {base_dir / 'results'}")
    print(f"Figures written to: {base_dir / 'figures'}")


if __name__ == "__main__":
    main()
