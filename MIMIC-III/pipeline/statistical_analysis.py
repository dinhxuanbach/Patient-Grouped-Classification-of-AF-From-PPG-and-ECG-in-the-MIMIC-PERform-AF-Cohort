"""Run univariate statistical comparisons as an independent analysis stage."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kruskal, mannwhitneyu, ttest_ind

from pipeline.config import FEATURE_CACHE, FEATURE_GROUPS, FEATURES, OUTPUT_DIR


def run(feature_path: Path = OUTPUT_DIR / FEATURE_CACHE.name,
        output_dir: Path = OUTPUT_DIR):
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature cache not found: {feature_path}. "
            "Run: python main.py --stages features"
        )
    frame = pd.read_csv(feature_path)
    results, table_ii = [], []
    tests = {
        "Mann-Whitney U": lambda af, non: mannwhitneyu(af, non, alternative="two-sided"),
        "Welch t-test": lambda af, non: ttest_ind(af, non, equal_var=False),
        "Kruskal-Wallis": lambda af, non: kruskal(af, non),
        "One-way ANOVA": lambda af, non: f_oneway(af, non),
    }
    for name in FEATURES:
        af = frame.loc[frame.target == 1, name].dropna().to_numpy()
        non = frame.loc[frame.target == 0, name].dropna().to_numpy()
        for method, test in tests.items():
            if len(af) and len(non):
                outcome = test(af, non)
                statistic, p_value = float(outcome.statistic), float(outcome.pvalue)
            else:
                statistic, p_value = np.nan, np.nan
            row = {
                "feature": name, "group": FEATURE_GROUPS[name], "method": method,
                "statistic": statistic, "p_value": p_value,
                "significant_at_0_05": bool(p_value < .05) if np.isfinite(p_value) else False,
            }
            results.append(row)
            if method == "Mann-Whitney U":
                table_ii.append({
                    **row,
                    "median_non_af": float(np.median(non)) if len(non) else np.nan,
                    "median_af": float(np.median(af)) if len(af) else np.nan,
                })
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir / "statistical_test_results.csv", index=False)
    pd.DataFrame(table_ii).to_csv(output_dir / "table_ii_feature_statistics.csv", index=False)
    print(f"Saved four statistical tests for {len(FEATURES)} features.")

