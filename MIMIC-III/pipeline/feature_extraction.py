"""Extract the complete PPG feature vector from the saved signal cache."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert, welch
from scipy.spatial import cKDTree

from pipeline.config import (
    ARCHIVE_DIR, EPOCH_SECONDS, FEATURE_CACHE, FEATURE_GROUPS, FEATURES,
    MIN_PEAK_DISTANCE_SECONDS, OUTPUT_DIR, PEAK_PROMINENCE_STD_FRACTION,
    SAMPLE_ENTROPY_ORDER, SAMPLE_ENTROPY_TOLERANCE_FRACTION, SIGNAL_CACHE,
    SIGNAL_METADATA,
)


def sample_entropy(x: np.ndarray) -> float:
    scale = float(np.std(x))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        return np.nan
    radius = SAMPLE_ENTROPY_TOLERANCE_FRACTION * scale

    def matching_pairs(order: int) -> float:
        embedded = np.lib.stride_tricks.sliding_window_view(x, order)
        tree = cKDTree(embedded)
        ordered_with_self = tree.count_neighbors(tree, radius, p=np.inf)
        return max((float(ordered_with_self) - len(embedded)) / 2, 0.0)

    base = matching_pairs(SAMPLE_ENTROPY_ORDER)
    extended = matching_pairs(SAMPLE_ENTROPY_ORDER + 1)
    return float(-np.log(extended / base)) if base > 0 and extended > 0 else np.nan


def ar_coefficients(x: np.ndarray, order: int = 4) -> np.ndarray:
    values = x - np.mean(x)
    size = len(values)
    autocov = np.array([
        np.dot(values[:size - lag], values[lag:]) / size
        for lag in range(order + 1)
    ])
    if not np.isfinite(autocov[0]) or autocov[0] <= np.finfo(float).eps:
        return np.full(order, np.nan)
    matrix = np.array([
        [autocov[abs(row - column)] for column in range(order)]
        for row in range(order)
    ])
    try:
        ridge = np.eye(order) * max(autocov[0], 1.0) * 1e-10
        return np.linalg.solve(matrix + ridge, autocov[1:order + 1])
    except np.linalg.LinAlgError:
        return np.full(order, np.nan)


def detect_peaks(x: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    distance = max(1, round(MIN_PEAK_DISTANCE_SECONDS * sampling_rate_hz))
    prominence = max(PEAK_PROMINENCE_STD_FRACTION * float(np.std(x)), 1e-12)
    peaks, _ = find_peaks(x, distance=distance, prominence=prominence)
    return peaks


def extract_epoch_features(x: np.ndarray, sampling_rate_hz: float) -> dict:
    result = {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(np.sqrt(np.mean(x ** 2))),
    }
    peaks = detect_peaks(x, sampling_rate_hz)
    intervals = np.diff(peaks) / sampling_rate_hz
    result.update({
        "pp_peaks_count": float(len(peaks)),
        "pp_interval_mean_s": float(np.mean(intervals)) if len(intervals) else np.nan,
        "pp_interval_std_s": float(np.std(intervals)) if len(intervals) else np.nan,
        "sample_entropy": sample_entropy(x),
    })
    for index, value in enumerate(ar_coefficients(x), start=1):
        result[f"ar_{index}"] = float(value)

    analytic = hilbert(x)
    envelope = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic))
    instantaneous_frequency = np.diff(phase) * sampling_rate_hz / (2 * np.pi)
    result.update({
        "env_mean": float(np.mean(envelope)),
        "env_std": float(np.std(envelope)),
        "phase_sin_mean": float(np.mean(np.sin(phase))),
        "phase_cos_mean": float(np.mean(np.cos(phase))),
        "inst_freq_mean_hz": float(np.mean(instantaneous_frequency)),
        "inst_freq_std_hz": float(np.std(instantaneous_frequency)),
    })

    frequencies, psd = welch(
        x, fs=sampling_rate_hz, nperseg=min(len(x), 1024), scaling="density"
    )
    normalized = psd / psd.sum() if psd.sum() > 0 else np.zeros_like(psd)
    result.update({
        "peak_frequency_hz": float(frequencies[int(np.argmax(psd))]),
        "total_power": float(np.trapezoid(psd, frequencies)),
        "spectral_entropy": float(-np.sum(normalized * np.log2(normalized + 1e-12))),
    })
    return result


def run(signal_cache: Path = SIGNAL_CACHE, metadata_path: Path = SIGNAL_METADATA,
        output_dir: Path = OUTPUT_DIR, force: bool = False) -> pd.DataFrame:
    feature_path = output_dir / FEATURE_CACHE.name
    if feature_path.exists() and not force:
        print(f"Using cached features: {feature_path}")
        return pd.read_csv(feature_path)
    if not signal_cache.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Preprocessed cache is missing. Run: python main.py --stages preprocess"
        )

    with np.load(signal_cache) as cached:
        signals = cached["signals"]
    metadata = pd.read_csv(metadata_path)
    if len(signals) != len(metadata):
        raise ValueError("Signal cache and metadata row counts do not match.")

    rows = []
    for index, row in metadata.iterrows():
        tic = time.perf_counter()
        features = extract_epoch_features(
            signals[index, 2, :], float(row["sampling_rate_hz"])
        )
        features["feature_extraction_ms"] = (time.perf_counter() - tic) * 1000
        rows.append(features)
        if (index + 1) % 200 == 0:
            print(f"Extracted {index + 1}/{len(metadata)} epochs")

    frame = pd.concat(
        [metadata.reset_index(drop=True), pd.DataFrame(rows)], axis=1
    )
    frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(feature_path, index=False)
    manifest = {
        "source_cache": signal_cache.name,
        "epochs": len(frame),
        "feature_count": len(FEATURES),
        "features": [{"name": name, "group": FEATURE_GROUPS[name]} for name in FEATURES],
        "epoch_seconds": EPOCH_SECONDS,
    }
    (output_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(frame)} feature rows to {feature_path}")
    return frame

