
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

OUTPUT_DIR = ROOT / "outputs" / "eval" / "controlled"


def main():

    print("=" * 65)
    print("EXTENDED SEVEN-MODEL COMPARISON")
    print("=" * 65)

    original = pd.read_csv(
        OUTPUT_DIR / "controlled_model_comparison.csv"
    )

    glm = pd.read_csv(
        OUTPUT_DIR / "glm" / "glm_metrics.csv"
    )

    stacking = pd.read_csv(
        OUTPUT_DIR / "stacking" / "stacking_metrics.csv"
    )

    comparison = pd.concat(
        [original, glm, stacking],
        ignore_index=True
    )

    assert len(comparison) == 7
    assert comparison["model"].nunique() == 7

    expected = {
        "test_rows": 121270,
        "test_positives": 401,
        "test_insiders": 29
    }

    for column, value in expected.items():

        assert comparison[column].eq(value).all(), (
            f"Inconsistent evaluation population: {column}"
        )

    assert comparison["pr_auc"].between(0, 1).all()

    comparison = comparison.sort_values(
        "pr_auc",
        ascending=False
    ).reset_index(drop=True)

    comparison.insert(
        0, "rank",
        range(1, len(comparison) + 1)
    )

    comparison["baseline_lift"] = (
        comparison["pr_auc"] /
        comparison["random_baseline"]
    )

    for k in [10, 50, 100]:

        comparison[f"detected_days_at_{k}"] = np.rint(
            comparison[f"recall_at_{k}"] *
            comparison["test_positives"]
        ).astype(int)

        comparison[f"missed_days_at_{k}"] = (
            comparison["test_positives"] -
            comparison[f"detected_days_at_{k}"]
        )

    path = OUTPUT_DIR / "extended_model_comparison.csv"

    comparison.to_csv(path, index=False)

    columns = [
        "rank",
        "model",
        "pr_auc",
        "precision_at_10",
        "recall_at_10",
        "recall_at_50",
        "recall_at_100",
        "insiders_at_10"
    ]

    print("\nFINAL SEVEN-MODEL RESULTS\n")

    print(
        comparison[columns].to_string(index=False)
    )

    print("\nBest model by Average Precision:")
    print(comparison.iloc[0]["model"])

    print("\nResults saved to:", path)
    print("Comparison completed successfully!")


if __name__ == "__main__":
    main()
