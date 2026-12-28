"""Benchmark model inference and cached signal-processing time."""
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pipeline.config import (
    FEATURE_CACHE, FEATURES, OUTPUT_DIR, SIGNAL_METADATA,
)
from pipeline.machine_learning import make_model


def run(frame: pd.DataFrame, output_dir: Path = OUTPUT_DIR,
        preprocessing_metadata: Path = SIGNAL_METADATA,
        inference_repeats: int = 200):
    if not preprocessing_metadata.exists():
        raise FileNotFoundError(
            "Preprocessing timing cache is missing. Run: python main.py --stages preprocess"
        )
    meta = pd.read_csv(preprocessing_metadata)
    keys = ["patient_id", "record_id", "target", "window_index"]
    if "preprocessing_ms" not in frame:
        frame = frame.merge(
            meta[keys + ["preprocessing_ms"]], on=keys, how="left", validate="one_to_one"
        )
    X = frame[FEATURES].astype(float)
    y = frame.target.to_numpy(dtype=int)
    estimator = make_model("random_forest").fit(X, y)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "random_forest_model.joblib"
    joblib.dump(estimator, model_path, compress=3)

    inference_ms = []
    for index in range(min(inference_repeats, len(X))):
        tic = time.perf_counter()
        estimator.predict_proba(X.iloc[index:index + 1])
        inference_ms.append((time.perf_counter() - tic) * 1000)
    preprocess = frame.preprocessing_ms.to_numpy(dtype=float)
    extract = frame.feature_extraction_ms.to_numpy(dtype=float)
    rows = [
        ("preprocessing_filter_detrend", preprocess),
        ("feature_extraction", extract),
        ("preprocessing_plus_features", preprocess + extract),
        ("random_forest_inference", np.asarray(inference_ms)),
    ]
    result = []
    for name, values in rows:
        result.append({
            "measurement": name, "mean_ms": float(np.mean(values)),
            "std_ms": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        })
    total = preprocess[:len(inference_ms)] + extract[:len(inference_ms)] + inference_ms
    result.append({
        "measurement": "signal_processing_plus_inference",
        "mean_ms": float(np.mean(total)),
        "std_ms": float(np.std(total, ddof=1)) if len(total) > 1 else 0.0,
    })
    table = pd.DataFrame(result)
    table["model_size_kb"] = model_path.stat().st_size / 1024
    table["hardware_id"] = platform.processor() or platform.uname().processor or platform.machine()
    table["platform"] = platform.platform()
    table["python_version"] = platform.python_version()
    table.to_csv(output_dir / "cpu_model_benchmark.csv", index=False)
    print(f"Saved CPU timing and model size: {output_dir / 'cpu_model_benchmark.csv'}")
    print("MCU performance is not measured by this CPU benchmark.")
    return table

