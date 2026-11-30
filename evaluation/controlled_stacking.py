
import sys
import json
import gc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier
from interpret.glassbox import ExplainableBoostingClassifier

from config import FEATURE_COLUMNS, RANDOM_SEED, TEST_DATE

from evaluation.prepare_controlled_data import prepare_data
from evaluation.controlled_model_comparison import evaluate
from evaluation.controlled_glm import fit_glm


CONTROLLED_DIR = ROOT / "outputs" / "eval" / "controlled"

OUTPUT_DIR = CONTROLLED_DIR / "stacking"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = CONTROLLED_DIR / "models"

MODEL_NAME = "Stacking Meta-Learner"

BASE_MODELS = [
    "GLM",
    "Random Forest",
    "XGBoost",
    "EBM"
]

SCORE_COLUMNS = [
    "glm_score",
    "random_forest_score",
    "xgboost_score",
    "ebm_score"
]

MODEL_PATHS = {
    "GLM": CONTROLLED_DIR / "glm" / "glm.pkl",
    "Random Forest": MODEL_DIR / "random_forest.pkl",
    "XGBoost": MODEL_DIR / "xgboost.pkl",
    "EBM": MODEL_DIR / "ebm.pkl"
}

FOLDS = [
    ("2010-07-01", "2010-08-01"),
    ("2010-08-01", "2010-09-01"),
    ("2010-09-01", "2010-11-01")
]

N_JOBS = 4


def load_parameters():

    with open(
        CONTROLLED_DIR / "selected_parameters.json"
    ) as file:
        selections = json.load(file)

    with open(
        CONTROLLED_DIR / "glm" /
        "glm_selected_parameters.json"
    ) as file:
        glm_selection = json.load(file)

    params = {
        name: selections[name]["parameters"]
        for name in BASE_MODELS
        if name != "GLM"
    }

    params["GLM"] = glm_selection["parameters"]

    return params


def fit_base_model(name, data, params):

    X = data[FEATURE_COLUMNS]
    y = data["label"]

    if y.nunique() != 2:
        raise ValueError(
            "Both classes required in fold training."
        )

    if name == "GLM":
        return fit_glm(data, params)

    elif name == "Random Forest":

        model = RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=N_JOBS
        )

    elif name == "XGBoost":

        weight = (y == 0).sum() / (y == 1).sum()

        model = XGBClassifier(
            **params,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=RANDOM_SEED,
            n_jobs=N_JOBS
        )

    elif name == "EBM":

        model = ExplainableBoostingClassifier(
            **params,
            learning_rate=0.05,
            max_bins=128,
            outer_bags=4,
            random_state=RANDOM_SEED,
            n_jobs=2
        )

    else:
        raise ValueError(f"Unknown model: {name}")

    model.fit(X, y)

    return model


def predict_base_scores(model, data):

    scores = model.predict_proba(
        data[FEATURE_COLUMNS]
    )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError("Invalid base model scores.")

    return scores


def generate_oof_predictions(data, params):

    fold_predictions = []
    fold_records = []

    for fold_id, dates in enumerate(FOLDS, start=1):

        start = pd.Timestamp(dates[0])
        end = pd.Timestamp(dates[1])

        fold_train = data[data["day"] < start]

        fold_holdout = data[
            (data["day"] >= start) &
            (data["day"] < end)
        ]

        assert not fold_train.empty
        assert not fold_holdout.empty
        assert fold_train["day"].max() < start
        assert end <= TEST_DATE

        print("\n" + "=" * 65)
        print(f"TEMPORAL FOLD {fold_id}")
        print("=" * 65)

        print("Training rows:", len(fold_train))
        print("Training positives:",
              int(fold_train["label"].sum()))

        print("OOF rows:", len(fold_holdout))
        print("OOF positives:",
              int(fold_holdout["label"].sum()))

        frame = fold_holdout[
            ["user", "day", "label"]
        ].copy()

        frame["fold"] = fold_id

        for name, column in zip(
            BASE_MODELS, SCORE_COLUMNS
        ):

            print(
                f"\nTraining fold {fold_id}: {name}",
                flush=True
            )

            model = fit_base_model(
                name,
                fold_train,
                params[name]
            )

            scores = predict_base_scores(
                model,
                fold_holdout
            )

            frame[column] = scores

            ap = (
                average_precision_score(
                    fold_holdout["label"], scores
                )
                if fold_holdout["label"].nunique() == 2
                else np.nan
            )

            print("OOF Average Precision:", ap)

            fold_records.append({
                "fold": fold_id,
                "model": name,
                "training_rows": len(fold_train),
                "training_positives":
                    int(fold_train["label"].sum()),
                "oof_rows": len(fold_holdout),
                "oof_positives":
                    int(fold_holdout["label"].sum()),
                "oof_start": str(start.date()),
                "oof_end_exclusive": str(end.date()),
                "oof_pr_auc": ap
            })

            del model
            gc.collect()

        fold_predictions.append(frame)

    oof = pd.concat(
        fold_predictions,
        ignore_index=True
    )

    assert not oof.duplicated(
        ["user", "day"]
    ).any()

    assert oof["day"].max() < TEST_DATE

    assert np.isfinite(
        oof[SCORE_COLUMNS].to_numpy()
    ).all()

    oof.to_csv(
        OUTPUT_DIR / "stacking_oof_predictions.csv",
        index=False
    )

    pd.DataFrame(fold_records).to_csv(
        OUTPUT_DIR / "stacking_fold_results.csv",
        index=False
    )

    return oof


def fit_meta_learner(oof):

    print("\nTraining Logistic Meta-Learner...")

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
        oof[SCORE_COLUMNS],
        oof["label"]
    )

    return model


def generate_test_meta_features(test):

    frame = test[
        ["user", "day", "label"]
    ].copy()

    for name, column in zip(
        BASE_MODELS, SCORE_COLUMNS
    ):

        print(
            f"Loading saved final model: {name}",
            flush=True
        )

        model = joblib.load(MODEL_PATHS[name])

        frame[column] = predict_base_scores(
            model,
            test
        )

        del model
        gc.collect()

    return frame


def save_explanations(meta_model):

    coefficients = (
        meta_model.named_steps["meta"].coef_[0]
    )

    importance = pd.DataFrame({
        "base_model": BASE_MODELS,
        "meta_feature": SCORE_COLUMNS,
        "coefficient": coefficients,
        "absolute_coefficient": np.abs(coefficients),
        "odds_ratio_per_std": np.exp(coefficients)
    })

    importance = importance.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / "stacking_model_importance.csv",
        index=False
    )

    print("\nMETA-LEARNER COEFFICIENTS")
    print(importance.to_string(index=False))


def main():

    print("=" * 65)
    print("CONTROLLED TEMPORAL STACKING EXPERIMENT")
    print("=" * 65)

    train, validation, test = prepare_data()

    development = pd.concat(
        [train, validation],
        ignore_index=True
    )

    params = load_parameters()

    for path in MODEL_PATHS.values():
        if not path.exists():
            raise FileNotFoundError(path)

    oof = generate_oof_predictions(
        development,
        params
    )

    print("\nOOF training rows:", len(oof))
    print("OOF positives:", int(oof["label"].sum()))

    meta_model = fit_meta_learner(oof)

    test_meta = generate_test_meta_features(test)

    scores = meta_model.predict_proba(
        test_meta[SCORE_COLUMNS]
    )[:, 1]

    if not np.isfinite(scores).all():
        raise ValueError("Invalid ensemble scores.")

    metrics, predictions = evaluate(
        MODEL_NAME,
        test,
        scores
    )

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "stacking_metrics.csv",
        index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "predictions_stacking.csv",
        index=False
    )

    test_meta["stacking_score"] = scores

    test_meta.to_csv(
        OUTPUT_DIR / "stacking_test_meta_features.csv",
        index=False
    )

    joblib.dump(
        meta_model,
        OUTPUT_DIR / "stacking_meta_learner.pkl",
        compress=3
    )

    save_explanations(meta_model)

    metadata = {
        "base_models": BASE_MODELS,
        "score_columns": SCORE_COLUMNS,
        "base_parameters": params,
        "folds": FOLDS,
        "random_seed": RANDOM_SEED,
        "meta_parameters": {
            "C": 1.0,
            "class_weight": None
        },
        "oof_rows": len(oof),
        "oof_positives": int(oof["label"].sum()),
        "base_model_paths": {
            name: str(path.relative_to(ROOT))
            for name, path in MODEL_PATHS.items()
        }
    }

    with open(
        OUTPUT_DIR / "stacking_config.json", "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL STACKING RESULTS")
    print("=" * 65)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults saved to:", OUTPUT_DIR)
    print("Stacking experiment completed successfully!")


if __name__ == "__main__":
    main()
