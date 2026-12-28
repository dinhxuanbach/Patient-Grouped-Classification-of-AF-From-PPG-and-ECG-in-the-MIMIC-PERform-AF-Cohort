"""Create English EDA and signal figures from cached stage outputs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import hilbert, welch

from pipeline.config import (
    DETREND_INDEX, FEATURE_CACHE, OUTPUT_DIR, SIGNAL_CACHE, SIGNAL_METADATA,
)
from pipeline.feature_extraction import detect_peaks


def _save(fig, output_dir: Path, name: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(signal_cache: Path = SIGNAL_CACHE, metadata_path: Path = SIGNAL_METADATA,
        feature_path: Path = OUTPUT_DIR / FEATURE_CACHE.name,
        output_dir: Path = OUTPUT_DIR):
    for path in (signal_cache, metadata_path, feature_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required cached result is missing: {path}. "
                "Run the corresponding earlier stage once."
            )
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 10, "savefig.dpi": 300,
    })
    sns.set_theme(style="whitegrid", font="Arial")

    metadata = pd.read_csv(metadata_path)
    features = pd.read_csv(feature_path)
    records = metadata[["record_id", "target"]].drop_duplicates()
    counts = pd.Series({
        "Non-AF": int((records.target == 0).sum()),
        "AF": int((records.target == 1).sum()),
    })
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(
        x=counts.index, y=counts.values, hue=counts.index, legend=False,
        palette="viridis", ax=ax,
    )
    ax.set(title="Record-Level Class Distribution",
           xlabel="Source record class", ylabel="Number of records")
    for index, value in enumerate(counts.values):
        ax.text(index, value, str(value), ha="center", va="bottom")
    _save(fig, output_dir, "fig_02_record_class_distribution")

    with np.load(signal_cache) as cached:
        signals = cached["signals"]
    examples = {}
    for target in (0, 1):
        matches = np.flatnonzero(metadata.target.to_numpy() == target)
        if not len(matches):
            raise ValueError(f"Missing target class {target} in signal cache.")
        examples[target] = (int(matches[0]), signals[int(matches[0])])

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, target, label in ((axes[0], 0, "Non-AF"), (axes[1], 1, "AF")):
        index, signal = examples[target]
        fs = float(metadata.iloc[index].sampling_rate_hz)
        t = np.arange(signal.shape[1]) / fs
        ax.plot(t, signal[0], label="Raw PPG", alpha=.5, lw=.8)
        ax.plot(t, signal[1], label="Bandpass filtered", lw=1)
        ax.plot(t, signal[2], label="Detrended PPG", lw=1)
        ax.set(title=f"{label} PPG preprocessing ({metadata.iloc[index].record_id})",
               ylabel="Amplitude (a.u.)")
        ax.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    _save(fig, output_dir, "fig_03_ppg_preprocessing")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, target, label in ((axes[0], 0, "Non-AF"), (axes[1], 1, "AF")):
        index, signal = examples[target]
        fs = float(metadata.iloc[index].sampling_rate_hz)
        peaks = detect_peaks(signal[DETREND_INDEX], fs)
        if len(peaks) >= 2:
            ax.plot((peaks[1:] + peaks[:-1]) / (2 * fs),
                    np.diff(peaks) / fs, "o-", color="teal", ms=3)
        ax.set(title=f"{label} PP-interval tachogram", xlabel="Time (s)")
    axes[0].set_ylabel("PP interval (s)")
    fig.tight_layout()
    _save(fig, output_dir, "fig_04_pp_interval_tachograms")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, target, label in ((axes[0], 0, "Non-AF"), (axes[1], 1, "AF")):
        index, signal = examples[target]
        fs = float(metadata.iloc[index].sampling_rate_hz)
        frequency, psd = welch(signal[DETREND_INDEX], fs=fs, nperseg=1024)
        ax.semilogy(frequency, psd, color="darkorange")
        ax.set(xlim=(0, 15), title=f"{label} PPG power spectrum",
               xlabel="Frequency (Hz)")
    axes[0].set_ylabel("Power spectral density (a.u.^2/Hz)")
    fig.tight_layout()
    _save(fig, output_dir, "fig_06_ppg_power_spectra")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, title, ylabel in (
        (axes[0], "pp_interval_std_s", "PP-interval variability by class",
         "PP-interval standard deviation (s)"),
        (axes[1], "sample_entropy", "Sample entropy by class", "Sample entropy"),
    ):
        sns.boxplot(
            data=features, x="target", y=column, hue="target",
            legend=False, palette="Set2", ax=ax,
        )
        ax.set(title=title, xlabel="Target class (0: Non-AF, 1: AF)", ylabel=ylabel)
    fig.tight_layout()
    _save(fig, output_dir, "fig_07_feature_distributions")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, target, label in ((axes[0], 0, "Non-AF"), (axes[1], 1, "AF")):
        index, signal = examples[target]
        fs = float(metadata.iloc[index].sampling_rate_hz)
        clean = signal[DETREND_INDEX]
        envelope = np.abs(hilbert(clean))
        t = np.arange(len(clean)) / fs
        ax.plot(t, clean, label="Detrended PPG", alpha=.6, lw=.8)
        ax.plot(t, envelope, label="Hilbert amplitude envelope", color="red", lw=1)
        ax.set(title=f"{label} PPG Hilbert envelope", ylabel="Amplitude (a.u.)")
        ax.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    _save(fig, output_dir, "fig_09_ppg_hilbert_envelope")

