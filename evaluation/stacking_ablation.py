
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from config import RANDOM_SEED, TEST_DATE
from evaluation.controlled_model_comparison import evaluate


STACKING_DIR = (
    ROOT / "outputs" / "eval" /
    "controlled" / "stacking"
)

OUTPUT_DIR = STACKING_DIR / "ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "glm_score",
    "random_forest_score",
    "xgboost_score",
    "ebm_score"
]

EXPERIMENTS = {
    "Full Stacking": FEATURES,

    "Without GLM": [
        "random_forest_score",
        "xgboost_score",
        "ebm_score"
    ],

    "Without Random Forest": [
        "glm_score",
        "xgboost_score",
        "ebm_score"
    ],

    "Without XGBoost": [
        "glm_score",
        "random_forest_score",
        "ebm_score"
    ],

    "Without EBM": [
        "glm_score",
        "random_forest_score",
        "xgboost_score"
    ]
}


def main():

    print("=" * 65)
    print("STACKING ABLATION STUDY")
    print("=" * 65)

    oof = pd.read_csv(
        STACKING_DIR / "stacking_oof_predictions.csv",
        parse_dates=["day"]
    )

    test = pd.read_csv(
        STACKING_DIR / "stacking_test_meta_features.csv",
        parse_dates=["day"]
    )

    assert len(oof) == 82290
    assert oof["label"].sum() == 526

    assert len(test) == 121270
    assert test["label"].sum() == 401

    assert oof["day"].max() < TEST_DATE
    assert test["day"].min() >= TEST_DATE

    assert not oof.duplicated(
        ["user", "day"]
    ).any()

    assert not test.duplicated(
        ["user", "day"]
    ).any()

    assert np.isfinite(
        oof[FEATURES].to_numpy()
    ).all()

    assert np.isfinite(
        test[FEATURES].to_numpy()
    ).all()

    results = []

    for name, features in EXPERIMENTS.items():

        print("\n" + "-" * 60)
        print("EXPERIMENT:", name)
        print("Meta-features:", features)

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("meta", LogisticRegression(
                C=1.0,
                class_weight=None,
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_SEED
            ))
        ])

        model.fit(
            oof[features],
            oof["label"]
        )

        scores = model.predict_proba(
            test[features]
        )[:, 1]

        metrics, predictions = evaluate(
            name,
            test,
            scores
        )

        metrics["base_model_count"] = len(features)
        results.append(metrics)

        filename = name.lower().replace(" ", "_")

        predictions.to_csv(
            OUTPUT_DIR / f"predictions_{filename}.csv",
            index=False
        )

        print("Test PR-AUC:", metrics["pr_auc"])
        print("Recall@10:", metrics["recall_at_10"])

    summary = pd.DataFrame(results)

    full_ap = summary.loc[
        summary["model"] == "Full Stacking",
        "pr_auc"
    ].iloc[0]

    saved_ap = pd.read_csv(
        STACKING_DIR / "stacking_metrics.csv"
    )["pr_auc"].iloc[0]

    difference = abs(full_ap - saved_ap)

    print("\nFull ensemble AP difference:", difference)

    if difference > 1e-5:
        raise ValueError(
            "Full ensemble reproduction mismatch."
        )

    summary["ap_change_vs_full"] = (
        summary["pr_auc"] - full_ap
    )

    summary["ap_drop_after_removal"] = (
        full_ap - summary["pr_auc"]
    )

    summary.to_csv(
        OUTPUT_DIR / "stacking_ablation_results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL ABLATION RESULTS")
    print("=" * 65)

    print(summary[[
        "model",
        "base_model_count",
        "pr_auc",
        "recall_at_10",
        "ap_change_vs_full",
        "ap_drop_after_removal"
    ]].to_string(index=False))

    print("\nResults saved to:", OUTPUT_DIR)
    print("Ablation study completed successfully!")


if __name__ == "__main__":
    main()
