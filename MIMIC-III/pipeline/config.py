"""Shared project paths and analysis settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = PROJECT_ROOT / "archive"
OUTPUT_DIR = ARCHIVE_DIR / "analysis_results"

FS_HZ = 125.0
EPOCH_SECONDS = 30
FILTER_LOW_HZ = 0.5
FILTER_HIGH_HZ = 8.0
FILTER_ORDER = 4
MIN_PEAK_DISTANCE_SECONDS = 0.30
PEAK_PROMINENCE_STD_FRACTION = 0.15
SAMPLE_ENTROPY_ORDER = 2
SAMPLE_ENTROPY_TOLERANCE_FRACTION = 0.20
CV_SPLITS = 5
RANDOM_SEED = 42

RAW_INDEX = 0
FILTERED_INDEX = 1
DETREND_INDEX = 2

FEATURE_GROUPS = {
    "mean": "Statistical", "std": "Statistical", "rms": "Statistical",
    "pp_peaks_count": "Pulse timing", "pp_interval_mean_s": "Pulse timing",
    "pp_interval_std_s": "Pulse timing", "sample_entropy": "Nonlinear",
    "ar_1": "Autoregressive", "ar_2": "Autoregressive",
    "ar_3": "Autoregressive", "ar_4": "Autoregressive",
    "env_mean": "Hilbert", "env_std": "Hilbert",
    "phase_sin_mean": "Hilbert", "phase_cos_mean": "Hilbert",
    "inst_freq_mean_hz": "Hilbert", "inst_freq_std_hz": "Hilbert",
    "peak_frequency_hz": "Frequency domain", "total_power": "Frequency domain",
    "spectral_entropy": "Frequency domain",
}
FEATURES = list(FEATURE_GROUPS)

SIGNAL_CACHE = OUTPUT_DIR / "preprocessed_signals.npz"
SIGNAL_METADATA = OUTPUT_DIR / "preprocessed_metadata.csv"
FEATURE_CACHE = OUTPUT_DIR / "epoch_features.csv"
COHORT_CACHE = OUTPUT_DIR / "cohort_records_and_patients.csv"

