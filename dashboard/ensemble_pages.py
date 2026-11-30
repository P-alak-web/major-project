
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent

CONTROLLED_DIR = (
    ROOT / "outputs" / "eval" / "controlled"
)

GLM_DIR = CONTROLLED_DIR / "glm"

STACKING_DIR = CONTROLLED_DIR / "stacking"

ABLATION_DIR = STACKING_DIR / "ablation"


@st.cache_data
def load_csv(path):

    return pd.read_csv(path)


def render_ensemble_analysis():

    st.caption(
        "Controlled GLM, temporal stacking and "
        "ablation experiments on CERT r4.2."
    )

    paths = {
        "comparison":
            CONTROLLED_DIR /
            "extended_model_comparison.csv",

        "glm":
            GLM_DIR / "glm_metrics.csv",

        "glm_importance":
            GLM_DIR / "glm_feature_importance.csv",

        "glm_validation":
            GLM_DIR / "glm_validation_results.csv",

        "stacking":
            STACKING_DIR / "stacking_metrics.csv",

        "folds":
            STACKING_DIR / "stacking_fold_results.csv",

        "meta_importance":
            STACKING_DIR /
            "stacking_model_importance.csv",

        "ablation":
            ABLATION_DIR /
            "stacking_ablation_results.csv"
    }

    missing = [
        str(path)
        for path in paths.values()
        if not path.exists()
    ]

    if missing:

        st.error("Research output files are missing.")

        for path in missing:
            st.write(path)

        return

    data = {
        name: load_csv(path)
        for name, path in paths.items()
    }

    comparison = data["comparison"]
    stacking = data["stacking"].iloc[0]
    glm = data["glm"].iloc[0]
    ablation = data["ablation"]

    # ==========================================
    # Summary metrics
    # ==========================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Models evaluated",
        len(comparison)
    )

    c2.metric(
        "Stacking Average Precision",
        f"{stacking['pr_auc']:.2%}"
    )

    c3.metric(
        "Recall@10/day",
        f"{stacking['recall_at_10']:.2%}"
    )

    c4.metric(
        "Insiders detected @10",
        f"{int(stacking['insiders_at_10'])}/"
        f"{int(stacking['test_insiders'])}"
    )

    tabs = st.tabs([
        "Model Comparison",
        "GLM Explainability",
        "Temporal Stacking",
        "Ablation Study",
        "Local Explanation",
        "Research Limitations"
    ])

    # ==========================================
    # Tab 1: Seven-model comparison
    # ==========================================

    with tabs[0]:

        st.subheader("Seven-model comparison")

        ordered = comparison.sort_values(
            "pr_auc",
            ascending=True
        )

        fig = px.bar(
            ordered,
            x="pr_auc",
            y="model",
            orientation="h",
            color="pr_auc",
            color_continuous_scale="Blues",
            labels={
                "pr_auc": "Average Precision",
                "model": "Model"
            },
            title="Controlled test performance"
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="ensemble_model_comparison"
        )

        budget = st.selectbox(
            "Daily alert budget",
            [10, 50, 100],
            key="ensemble_alert_budget"
        )

        metric_columns = [
            f"precision_at_{budget}",
            f"recall_at_{budget}"
        ]

        melted = comparison.melt(
            id_vars=["model"],
            value_vars=metric_columns,
            var_name="metric",
            value_name="value"
        )

        fig = px.bar(
            melted,
            x="model",
            y="value",
            color="metric",
            barmode="group",
            title=f"Performance at {budget} alerts/day"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="ensemble_budget_chart"
        )

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download seven-model comparison",
            comparison.to_csv(index=False),
            file_name="extended_model_comparison.csv",
            mime="text/csv"
        )

    # ==========================================
    # Tab 2: GLM
    # ==========================================

    with tabs[1]:

        st.subheader("Generalized Linear Model")

        st.write(
            "Binomial logistic regression with "
            "standardized behavioral features "
            "and L2 regularization."
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Validation AP",
            f"{glm['validation_pr_auc']:.4f}"
        )

        c2.metric(
            "Test AP",
            f"{glm['pr_auc']:.4f}"
        )

        c3.metric(
            "Recall@100/day",
            f"{glm['recall_at_100']:.2%}"
        )

        importance = data["glm_importance"]

        fig = px.bar(
            importance.sort_values(
                "absolute_coefficient"
            ),
            x="coefficient",
            y="feature",
            color="direction",
            orientation="h",
            color_discrete_map={
                "Positive": "#2563eb",
                "Negative": "#dc2626",
                "Neutral": "#888888"
            },
            title="Standardized GLM coefficients"
        )

        fig.update_layout(height=650)

        st.plotly_chart(
            fig,
            width="stretch",
            key="glm_coefficients"
        )

        st.dataframe(
            importance,
            width="stretch",
            hide_index=True
        )

        st.subheader("Hyperparameter evaluation")

        st.dataframe(
            data["glm_validation"],
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Coefficients describe fitted model "
            "associations, not causal relationships."
        )

    # ==========================================
    # Tab 3: Temporal stacking
    # ==========================================

    with tabs[2]:

        st.subheader("Temporal Stacking Meta-Learner")

        st.code(
            "22 behavioral features\n"
            "        |\n"
            "GLM | RF | XGBoost | EBM\n"
            "        |\n"
            "Temporal out-of-fold scores\n"
            "        |\n"
            "Logistic Meta-Learner\n"
            "        |\n"
            "Final ensemble score",
            language=None
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Temporal folds", 3)
        c2.metric("OOF records", "82,290")
        c3.metric("OOF malicious days", 526)

        folds = data["folds"]

        fig = px.bar(
            folds,
            x="fold",
            y="oof_pr_auc",
            color="model",
            barmode="group",
            title="Out-of-fold Average Precision"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="stacking_fold_performance"
        )

        st.dataframe(
            folds,
            width="stretch",
            hide_index=True
        )

        importance = data["meta_importance"]

        fig = px.bar(
            importance.sort_values("coefficient"),
            x="coefficient",
            y="base_model",
            orientation="h",
            title="Meta-Learner coefficients"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="stacking_coefficients"
        )

        st.caption(
            "Coefficient magnitude does not directly "
            "measure incremental predictive utility."
        )

        st.dataframe(
            importance,
            width="stretch",
            hide_index=True
        )

    # ==========================================
    # Tab 4: Ablation
    # ==========================================

    with tabs[3]:

        st.subheader("Stacking ablation study")

        full = ablation.loc[
            ablation["model"] == "Full Stacking"
        ].iloc[0]

        reduced = ablation.loc[
            ablation["model"] == "Without GLM"
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Full ensemble AP",
            f"{full['pr_auc']:.2%}"
        )

        c2.metric(
            "Without GLM AP",
            f"{reduced['pr_auc']:.2%}"
        )

        c3.metric(
            "Observed AP change",
            f"{(reduced['pr_auc'] - full['pr_auc']) * 100:.2f} pp"
        )

        fig = px.bar(
            ablation.sort_values("pr_auc"),
            x="pr_auc",
            y="model",
            orientation="h",
            title="Leave-one-model-out comparison"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="ablation_performance"
        )

        changes = ablation[
            ablation["model"] != "Full Stacking"
        ].copy()

        changes["AP change (pp)"] = (
            changes["ap_change_vs_full"] * 100
        )

        fig = px.bar(
            changes,
            x="AP change (pp)",
            y="model",
            orientation="h",
            title="Performance change after removal"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="ablation_changes"
        )

        st.dataframe(
            ablation,
            width="stretch",
            hide_index=True
        )

        st.info(
            "Removing GLM improved performance on "
            "the existing test set. This remains "
            "an exploratory finding requiring "
            "independent validation."
        )

    # ==========================================
    # Tab 5: Local explanations
    # ==========================================

    with tabs[4]:

        render_local_explanation()

    # ==========================================
    # Tab 6: Limitations
    # ==========================================

    with tabs[5]:

        st.subheader("Research limitations")

        st.markdown(
            """
- CERT r4.2 is a synthetic historical dataset.
- Results are not real-time production validation.
- Base-model parameters were selected using
  the original validation period and reused
  across temporal folds.
- The test set has been evaluated repeatedly.
- Ablation results are exploratory.
- Statistical significance is not established.
- Model scores are not proof of malicious intent.
- Weighted GLM scores are not necessarily
  calibrated probabilities.
- Complete raw-data preprocessing was not
  independently reproduced on this machine.
- Joblib resource-tracker errors occurred during
  EBM fold training, although saved ensemble
  prediction verification passed.
            """
        )


def render_local_explanation():

    import joblib
    import numpy as np

    st.subheader("Local ensemble explanation")

    prediction_path = (
        STACKING_DIR /
        "stacking_test_meta_features.csv"
    )

    model_path = (
        STACKING_DIR /
        "stacking_meta_learner.pkl"
    )

    if not prediction_path.exists():
        st.error("Local prediction data missing.")
        return

    if not model_path.exists():
        st.error("Saved Meta-Learner missing.")
        return

    predictions = load_csv(prediction_path)

    # Limit selector to a manageable set.
    count = st.slider(
        "Number of highest-scoring records",
        min_value=10,
        max_value=100,
        value=20,
        step=10,
        key="ensemble_local_count"
    )

    candidates = predictions.nlargest(
        count,
        "stacking_score"
    ).reset_index(drop=True)

    selected = st.selectbox(
        "Select employee-day",
        options=list(candidates.index),
        format_func=lambda i: (
            f"{candidates.loc[i, 'user']} | "
            f"{candidates.loc[i, 'day']} | "
            f"{candidates.loc[i, 'stacking_score']:.4f}"
        ),
        key="ensemble_local_record"
    )

    row = candidates.iloc[[selected]]

    features = [
        "glm_score",
        "random_forest_score",
        "xgboost_score",
        "ebm_score"
    ]

    # Load only the trusted project model.
    model = joblib.load(model_path)

    scaler = model.named_steps["scaler"]
    meta = model.named_steps["meta"]

    standardized = scaler.transform(
        row[features]
    )[0]

    coefficients = meta.coef_[0]

    contributions = standardized * coefficients

    intercept = float(meta.intercept_[0])

    log_odds = intercept + contributions.sum()

    score = model.predict_proba(
        row[features]
    )[0, 1]

    reconstructed = (
        1 / (1 + np.exp(-log_odds))
    )

    explanation = pd.DataFrame({
        "base_model": [
            "GLM",
            "Random Forest",
            "XGBoost",
            "EBM"
        ],
        "base_score": row[features].iloc[0].to_numpy(),
        "standardized_score": standardized,
        "coefficient": coefficients,
        "log_odds_contribution": contributions
    })

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Ensemble score",
        f"{score:.6f}"
    )

    c2.metric(
        "Ground truth label",
        int(row["label"].iloc[0])
    )

    c3.metric(
        "Reconstruction difference",
        f"{abs(score - reconstructed):.2e}"
    )

    fig = px.bar(
        explanation,
        x="log_odds_contribution",
        y="base_model",
        orientation="h",
        color="log_odds_contribution",
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        title="Local contributions to ensemble log-odds"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="ensemble_local_contributions"
    )

    st.dataframe(
        explanation,
        width="stretch",
        hide_index=True
    )

    st.write(
        f"Meta-Learner intercept: {intercept:.6f}"
    )

    st.write(
        f"Combined log-odds: {log_odds:.6f}"
    )

    st.caption(
        "These are exact contributions at the "
        "Meta-Learner level. They do not explain "
        "every behavioral feature inside each "
        "underlying base model."
    )
