"""Run selected stages of the MIMIC-III PPG analysis and reuse saved outputs."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from pipeline import (
    benchmark, config, data_loader, feature_extraction, machine_learning,
    preprocessing, statistical_analysis, visualization,
)

STAGE_ORDER = (
    "cohort", "preprocess", "features", "visualization",
    "statistics", "machine_learning", "benchmark",
)
ALIASES = {
    "prep": "preprocess",
    "viz": "visualization",
    "stat": "statistics",
    "ml": "machine_learning",
}


def _parse_list(value: str):
    return [
        ALIASES.get(part.strip().lower(), part.strip().lower())
        for part in value.split(",") if part.strip()
    ]


def _load_features(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Feature cache not found: {path}. "
            "Run: python main.py --stages preprocess,features"
        )
    return pd.read_csv(path)


def run(stages, archive_dir, output_dir, force_stages=(),
        ml_models=("random_forest",)):
    unknown = set(stages) - set(STAGE_ORDER)
    if unknown:
        raise ValueError(f"Unknown stages: {sorted(unknown)}. Choose from {STAGE_ORDER}.")
    force = set(force_stages)
    if set(force) - set(STAGE_ORDER):
        raise ValueError(f"Unknown force stages: {sorted(set(force)-set(STAGE_ORDER))}")

    for stage in STAGE_ORDER:
        if stage not in stages:
            continue
        print(f"\n=== Stage: {stage} ===")
        if stage == "cohort":
            records = data_loader.discover_records(archive_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            data_loader.cohort_frame(records).to_csv(
                output_dir / config.COHORT_CACHE.name, index=False
            )
            print(f"Saved cohort summary for {len(records)} records.")
        elif stage == "preprocess":
            preprocessing.run(
                archive_dir, output_dir, force=("preprocess" in force)
            )
        elif stage == "features":
            feature_extraction.run(
                output_dir / config.SIGNAL_CACHE.name,
                output_dir / config.SIGNAL_METADATA.name,
                output_dir, force=("features" in force),
            )
        elif stage == "visualization":
            visualization.run(
                output_dir / config.SIGNAL_CACHE.name,
                output_dir / config.SIGNAL_METADATA.name,
                output_dir / config.FEATURE_CACHE.name,
                output_dir,
            )
        elif stage == "statistics":
            statistical_analysis.run(
                output_dir / config.FEATURE_CACHE.name, output_dir
            )
        elif stage == "machine_learning":
            frame = _load_features(output_dir / config.FEATURE_CACHE.name)
            machine_learning.run(frame, output_dir, tuple(ml_models))
        elif stage == "benchmark":
            frame = _load_features(output_dir / config.FEATURE_CACHE.name)
            benchmark.run(
                frame, output_dir, output_dir / config.SIGNAL_METADATA.name
            )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(
        description="Run independent, cacheable stages of the MIMIC-III PPG workflow."
    )
    parser.add_argument(
        "--stages", default="all",
        help="Comma-separated stage names, or all. Examples: preprocess,features; ml; statistics",
    )
    parser.add_argument("--archive-dir", type=Path, default=config.ARCHIVE_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument(
        "--force-stages", default="",
        help="Rebuild cached preprocess/features outputs, for example preprocess,features",
    )
    parser.add_argument(
        "--ml-models", default="random_forest",
        help="Comma-separated models: logistic_regression,random_forest,svm; or all",
    )
    args = parser.parse_args()
    requested = args.stages.strip().lower()
    stages = list(STAGE_ORDER) if requested == "all" else _parse_list(requested)
    models = (
        machine_learning.AVAILABLE_MODELS
        if args.ml_models.strip().lower() == "all"
        else tuple(_parse_list(args.ml_models))
    )
    if set(models) - set(machine_learning.AVAILABLE_MODELS):
        parser.error(
            f"--ml-models must use: {', '.join(machine_learning.AVAILABLE_MODELS)}, or all"
        )
    run(
        stages, args.archive_dir.resolve(), args.output_dir.resolve(),
        _parse_list(args.force_stages), models,
    )


if __name__ == "__main__":
    main()

