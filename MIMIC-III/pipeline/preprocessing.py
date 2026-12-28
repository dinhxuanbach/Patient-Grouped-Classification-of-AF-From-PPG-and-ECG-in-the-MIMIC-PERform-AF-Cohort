"""Clean PPG epochs, filter, detrend, and persist reusable signal arrays."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, sosfiltfilt

from pipeline.config import (
    ARCHIVE_DIR, DETREND_INDEX, EPOCH_SECONDS, FILTER_HIGH_HZ, FILTER_LOW_HZ,
    FILTER_ORDER, FS_HZ, OUTPUT_DIR, RAW_INDEX, SIGNAL_CACHE, SIGNAL_METADATA,
)
from pipeline.data_loader import discover_records, read_ppg


def preprocess_epoch(raw: np.ndarray, sampling_rate_hz: float):
    if FILTER_HIGH_HZ >= sampling_rate_hz / 2:
        raise ValueError("Filter high cutoff must be below the Nyquist frequency.")
    sos = butter(
        FILTER_ORDER, [FILTER_LOW_HZ, FILTER_HIGH_HZ],
        btype="bandpass", fs=sampling_rate_hz, output="sos",
    )
    filtered = sosfiltfilt(sos, raw)
    cleaned = detrend(filtered, type="linear")
    return filtered, cleaned


def run(archive_dir: Path = ARCHIVE_DIR, output_dir: Path = OUTPUT_DIR,
        force: bool = False):
    cache_path = output_dir / SIGNAL_CACHE.name
    metadata_path = output_dir / SIGNAL_METADATA.name
    if cache_path.exists() and metadata_path.exists() and not force:
        print(f"Using cached preprocessed signals: {cache_path}")
        return cache_path, metadata_path

    output_dir.mkdir(parents=True, exist_ok=True)
    signal_epochs, metadata = [], []
    records = discover_records(archive_dir)
    for number, record in enumerate(records, 1):
        print(f"[{number}/{len(records)}] Cleaning {record.record_id}")
        ppg = read_ppg(record.data_path)
        epoch_size = int(round(EPOCH_SECONDS * record.sampling_rate_hz))
        epoch_count = ppg.size // epoch_size
        for index in range(epoch_count):
            start = index * epoch_size
            raw = ppg[start:start + epoch_size]
            tic = time.perf_counter()
            filtered, cleaned = preprocess_epoch(raw, record.sampling_rate_hz)
            elapsed_ms = (time.perf_counter() - tic) * 1000
            signal_epochs.append(np.stack([raw, filtered, cleaned]).astype(np.float32))
            metadata.append({
                "patient_id": record.patient_id,
                "record_id": record.record_id,
                "target": record.target,
                "window_index": index,
                "window_start_s": start / record.sampling_rate_hz,
                "sampling_rate_hz": record.sampling_rate_hz,
                "preprocessing_ms": elapsed_ms,
            })
    if not signal_epochs:
        raise ValueError("No complete 30-second PPG epochs were found.")
    np.savez_compressed(cache_path, signals=np.stack(signal_epochs))
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)
    manifest = {
        "epoch_seconds": EPOCH_SECONDS,
        "sampling_rate_hz": FS_HZ,
        "filter": {"type": "Butterworth bandpass", "order": FILTER_ORDER,
                   "low_hz": FILTER_LOW_HZ, "high_hz": FILTER_HIGH_HZ},
        "epochs": len(signal_epochs),
        "records": len(records),
    }
    (output_dir / "preprocessing_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(signal_epochs)} epochs to the reusable signal cache.")
    return cache_path, metadata_path

