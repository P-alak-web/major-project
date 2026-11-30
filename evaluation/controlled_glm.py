
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from config import FEATURE_COLUMNS, RANDOM_SEED

from evaluation.prepare_controlled_data import prepare_data
from evaluation.controlled_model_comparison import evaluate


# Separate directory to preserve existing experiments
OUTPUT_DIR = ROOT / "outputs" / "eval" / "controlled" / "glm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "GLM"

# Regularization and class-weight candidates
PARAMETER_GRID = [
    {"C": c, "class_weight": weight}
    for c in [0.01, 0.1, 1.0, 10.0]
    for weight in [None, "balanced"]
]


def fit_glm(data, params):

    X = data[FEATURE_COLUMNS]
    y = data["label"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("glm", LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_SEED
        ))
    ])

    model.fit(X, y)

    return model


def predict_scores(model, data):

    scores = model.predict_proba(
        data[FEATURE_COLUMNS]
    )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError("Invalid GLM prediction scores.")

    return scores


def select_parameters(train, validation):

    best_ap = -np.inf
    best_params = None
    records = []

    for number, params in enumerate(
        PARAMETER_GRID, start=1
    ):

        print(
            f"\nCandidate {number}: {params}",
            flush=True
        )

        model = fit_glm(train, params)

        scores = predict_scores(model, validation)

        ap = average_precision_score(
            validation["label"],
            scores
        )

        records.append({
            "model": MODEL_NAME,
            "parameters": json.dumps(params),
            "validation_pr_auc": ap
        })

        print(
            "Validation PR-AUC:",
            round(ap, 6)
        )

        if ap > best_ap:
            best_ap = ap
            best_params = params.copy()

        del model

    return best_params, best_ap, records


def save_explanations(model):

    glm = model.named_steps["glm"]

    coefficients = glm.coef_[0]

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": coefficients,
        "absolute_coefficient": np.abs(coefficients),
        "odds_ratio_per_std": np.exp(coefficients)
    })

    importance["direction"] = np.where(
        coefficients > 0,
        "Positive",
        np.where(
            coefficients < 0,
            "Negative",
            "Neutral"
        )
    )

    importance = importance.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / "glm_feature_importance.csv",
        index=False
    )

    print("\nTOP GLM COEFFICIENTS")
    print(
        importance.head(10).to_string(index=False)
    )

    return importance


def main():

    print("=" * 65)
    print("CONTROLLED GLM EXPERIMENT")
    print("=" * 65)

    train, validation, test = prepare_data()

    print("\nSelecting GLM parameters...")

    best_params, best_ap, records = select_parameters(
        train,
        validation
    )

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "glm_validation_results.csv",
        index=False
    )

    selection = {
        "model": MODEL_NAME,
        "parameters": best_params,
        "validation_pr_auc": float(best_ap)
    }

    with open(
        OUTPUT_DIR / "glm_selected_parameters.json",
        "w"
    ) as file:

        json.dump(selection, file, indent=4)

    print("\nBest parameters:", best_params)
    print("Best validation PR-AUC:", round(best_ap, 6))

    final_train = pd.concat(
        [train, validation],
        ignore_index=True
    )

    print("\nFinal training rows:", len(final_train))
    print("Testing rows:", len(test))

    model = fit_glm(final_train, best_params)

    scores = predict_scores(model, test)

    metrics, predictions = evaluate(
        MODEL_NAME,
        test,
        scores
    )

    metrics["validation_pr_auc"] = best_ap

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "glm_metrics.csv",
        index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "predictions_glm.csv",
        index=False
    )

    joblib.dump(
        model,
        OUTPUT_DIR / "glm.pkl",
        compress=3
    )

    save_explanations(model)

    print("\n" + "=" * 65)
    print("FINAL GLM RESULTS")
    print("=" * 65)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults saved to:", OUTPUT_DIR)
    print("\nGLM experiment completed successfully!")


if __name__ == "__main__":
    main()
