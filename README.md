
# Explainable Insider Threat Detection Using User Behavior Analytics

## Project Overview

An explainable machine learning framework for detecting and prioritizing potentially malicious employee behavior using User Behavior Analytics (UBA).

The system processes organizational activity logs, extracts behavioral features, evaluates supervised and unsupervised machine learning models, generates employee-day threat scores, and provides interpretable explanations through an interactive Streamlit dashboard.

The framework includes seven machine learning models, temporal ensemble learning, controlled comparative evaluation, ablation studies, and multiple explainability techniques.

This project is an academic cybersecurity research prototype intended for security analyst decision support.

## Project Objectives

- Analyze employee behavioral patterns.
- Identify potentially malicious insider activities.
- Extract behavioral features from organizational activity logs.
- Compare supervised and unsupervised detection models.
- Develop an interpretable statistical baseline using GLM.
- Develop a temporal Stacking Meta-Learner.
- Evaluate detection performance under limited analyst alert budgets.
- Generate global and local model explanations.
- Assess explanation alignment, stability and generalization.
- Evaluate individual base-model utility through ablation studies.
- Provide an interactive threat investigation and research dashboard.

## Dataset

CERT Insider Threat Test Dataset, Release r4.2.

### Activity Sources

- Logon and logoff activity
- HTTP browsing activity
- Email activity
- USB device activity
- File operations

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Raw activity events | 32,770,222 |
| Employee-day records | 330,452 |
| Behavioral features | 22 |
| Training records | 169,085 |
| Validation records | 40,097 |
| Testing records | 121,270 |
| Total known malicious employee-days | 966 |
| Training malicious days | 342 |
| Validation malicious days | 223 |
| Testing malicious days | 401 |
| Training employees | 1,000 |
| Validation employees | 947 |
| Testing employees | 918 |
| Known test insiders | 29 |
| Test positive prevalence | 0.331% |

Raw datasets and ground-truth answer files are maintained separately and are not distributed with this repository.

## System Architecture

```mermaid
flowchart TD
    A[CERT Activity Logs] --> B[Data Preprocessing]
    B --> C[Daily Behavioral Feature Engineering]
    C --> D[22 Behavioral Features]
    D --> E[Chronological Data Splitting]

    E --> F1[GLM]
    E --> F2[Random Forest]
    E --> F3[XGBoost]
    E --> F4[EBM]
    E --> F5[Pooled Isolation Forest]
    E --> F6[Per-user Isolation Forest]

    F1 --> G[Temporal OOF Predictions]
    F2 --> G
    F3 --> G
    F4 --> G

    G --> H[Logistic Meta-Learner]
    H --> I[Stacking Ensemble]

    F1 --> J[Employee-Day Threat Scores]
    F2 --> J
    F3 --> J
    F4 --> J
    F5 --> J
    F6 --> J
    I --> J

    J --> K[Daily Alert Ranking]
    K --> L[Controlled Model Evaluation]

    F1 --> M[GLM Coefficients]
    F3 --> N[TreeSHAP]
    F4 --> O[EBM Explanations]
    I --> P[Meta-Learner Contributions]

    Q[Ground Truth] --> L

    M --> R[Explainable AI]
    N --> R
    O --> R
    P --> R

    L --> S[Streamlit Dashboard]
    R --> S
```

## Behavioral Features

The framework uses 22 daily behavioral features.

### Authentication Features

- Total logon events
- Logon count
- Logoff count
- After-hours logons
- New PC count
- Unique PC count

### Web Activity Features

- HTTP requests
- After-hours HTTP requests
- Unique domains
- New domain count
- Cloud storage visits
- Job site visits

### Email Features

- Email count
- After-hours email activity
- External email count
- External attachment count

### USB Features

- USB events
- USB connection count
- USB disconnection count
- After-hours USB activity

### File Activity Features

- File operations
- After-hours file operations

## Machine Learning Models

Seven machine learning models are evaluated.

| Model | Category | Explainability |
|---|---|---|
| Explainable Boosting Machine | Supervised | Intrinsic additive explanations |
| XGBoost | Supervised | TreeSHAP |
| Random Forest | Supervised | Ensemble learning |
| Pooled Isolation Forest | Unsupervised | Anomaly scoring |
| Per-user Isolation Forest | Unsupervised | Employee-specific anomaly scoring |
| Generalized Linear Model | Supervised | Coefficients and odds ratios |
| Stacking Meta-Learner | Supervised ensemble | Base-model score contributions |

EBM remains the primary intrinsically explainable model.

XGBoost is the comparative explainable model using TreeSHAP.

Isolation Forest models provide unsupervised detection baselines.

GLM provides an interpretable statistical baseline.

The Stacking Meta-Learner achieves the highest observed Average Precision among the seven primary evaluated models.

## Evaluation Methodology

All seven models are evaluated on the same chronological test population.

The six standalone models use the same 22 behavioral features, while the Stacking Meta-Learner combines four base-model prediction scores.

### Chronological Dataset Split

| Dataset Split | Period | Records | Malicious Days |
|---|---|---:|---:|
| Training | January 2 – August 31, 2010 | 169,085 | 342 |
| Validation | September 1 – October 31, 2010 | 40,097 | 223 |
| Testing | November 1, 2010 – May 17, 2011 | 121,270 | 401 |

Standalone model hyperparameters are selected using validation Average Precision.

Selected standalone models are refitted on the combined training and validation data before final test evaluation.

The combined development dataset contains 209,182 employee-day records.

Temporal stacking uses expanding-window out-of-fold predictions for Meta-Learner training.

### Evaluation Metrics

- Average Precision, reported as PR-AUC
- Precision at daily alert budgets
- Recall at daily alert budgets
- Distinct insiders detected
- Scenario-specific recall
- Confusion matrix
- False positive rate
- Random Average Precision baseline
- Explanation alignment
- Explanation stability
- Model prediction consistency

Daily alert budgets of 10, 50 and 100 are evaluated.

Employee-day scores are ranked independently for each day.

The random Average Precision baseline is approximately 0.003307.

## Original Five-Model Controlled Comparison

Results at a budget of 10 alerts per day:

| Model | Average Precision | Precision@10 | Recall@10 | Insiders Detected |
|---|---:|---:|---:|---:|
| EBM | 0.830492 | 18.95% | 93.27% | 29/29 |
| XGBoost | 0.824742 | 18.74% | 92.27% | 28/29 |
| Random Forest | 0.565452 | 17.38% | 85.54% | 29/29 |
| Per-user Isolation Forest | 0.011626 | 1.52% | 7.48% | 14/29 |
| Pooled Isolation Forest | 0.009136 | 0.76% | 3.74% | 7/29 |

EBM achieves the highest observed Average Precision and recall at 10 alerts per day among the original five controlled models.

The small performance difference between EBM and XGBoost has not been established as statistically significant.

## Generalized Linear Model

The GLM experiment uses binomial logistic regression with a logit link, standardized behavioral features and L2 regularization.

### Model Configuration

| Parameter | Value |
|---|---|
| Input features | 22 |
| Distribution | Binomial |
| Link function | Logit |
| Feature scaling | StandardScaler |
| Regularization | L2 |
| Solver | LBFGS |
| Maximum iterations | 2,000 |
| Random seed | 42 |
| Selection metric | Validation Average Precision |

### Hyperparameter Evaluation

Eight parameter combinations were evaluated.

| C | Class Weight | Validation Average Precision |
|---:|---|---:|
| 0.01 | None | 0.047073 |
| 0.01 | Balanced | 0.053017 |
| 0.1 | None | 0.047575 |
| 0.1 | Balanced | 0.054963 |
| 1.0 | None | 0.046275 |
| 1.0 | Balanced | 0.055069 |
| 10.0 | None | 0.046218 |
| 10.0 | Balanced | 0.055060 |

Selected parameters:

- C = 1.0
- Class weight = balanced

### GLM Test Performance

| Metric | Result |
|---|---:|
| Validation Average Precision | 0.055069 |
| Test Average Precision | 0.025392 |
| Precision@10 | 0.76% |
| Recall@10 | 3.74% |
| Precision@50 | 2.47% |
| Recall@50 | 58.60% |
| Precision@100 | 2.02% |
| Recall@100 | 82.29% |
| Insiders detected @10 | 11/29 |
| Insiders detected @50 | 29/29 |
| Insiders detected @100 | 29/29 |

GLM achieves higher Average Precision than both Isolation Forest baselines but performs substantially below EBM, XGBoost and Random Forest.

It is retained as an interpretable statistical baseline.

### GLM Explainability

The GLM provides:

- Standardized feature coefficients
- Absolute coefficient magnitudes
- Positive and negative coefficient directions
- Odds ratios per standard deviation

Selected feature coefficients:

| Feature | Coefficient | Odds Ratio |
|---|---:|---:|
| Logoff count | 1.798299 | 6.039364 |
| USB connect count | 1.696516 | 5.454907 |
| Unique PC count | -1.560228 | 0.210088 |
| File operations | -1.168562 | 0.310813 |
| Logon count | -0.742184 | 0.476073 |
| Unique domains | 0.718276 | 2.050894 |
| USB events | 0.662590 | 1.939810 |
| HTTP requests | -0.556266 | 0.573346 |
| Cloud storage visits | -0.466372 | 0.627274 |
| Total logon events | 0.428105 | 1.534347 |

These coefficients describe fitted model associations conditional on other features. They do not establish causal relationships or calibrated real-world probabilities of malicious intent.

## Temporal Stacking Meta-Learner

The stacking architecture combines prediction scores from four supervised base models:

1. Generalized Linear Model
2. Random Forest
3. XGBoost
4. Explainable Boosting Machine

A logistic regression Meta-Learner combines their standardized prediction scores.

### Stacking Architecture

```mermaid
flowchart TD
    A[22 Behavioral Features] --> B1[GLM]
    A --> B2[Random Forest]
    A --> B3[XGBoost]
    A --> B4[EBM]

    B1 --> C1[GLM Score]
    B2 --> C2[Random Forest Score]
    B3 --> C3[XGBoost Score]
    B4 --> C4[EBM Score]

    C1 --> D[Four Meta-Features]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E[StandardScaler]
    E --> F[Logistic Meta-Learner]
    F --> G[Final Ensemble Score]
    G --> H[Daily Alert Ranking]
    F --> I[Local Additive Explanations]
```

### Temporal Out-of-Fold Training

Random cross-validation is avoided to maintain chronological ordering.

The first known malicious employee-day in the dataset occurs on June 10, 2010. Temporal folds therefore begin generating held-out predictions in July 2010, ensuring supervised base-model training includes both classes.

| Fold | Base Model Training Period | OOF Period |
|---|---|---|
| Fold 1 | January–June 2010 | July 2010 |
| Fold 2 | January–July 2010 | August 2010 |
| Fold 3 | January–August 2010 | September–October 2010 |

### Fold Statistics

| Parameter | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| Training records | 126,892 | 147,666 | 169,085 |
| Training positives | 39 | 194 | 342 |
| OOF records | 20,774 | 21,419 | 40,097 |
| OOF positives | 155 | 148 | 223 |

### Out-of-Fold Performance

| Base Model | Fold 1 AP | Fold 2 AP | Fold 3 AP |
|---|---:|---:|---:|
| GLM | 0.056638 | 0.057371 | 0.055069 |
| Random Forest | 0.559812 | 0.708694 | 0.584281 |
| XGBoost | 0.641962 | 0.744884 | 0.770408 |
| EBM | 0.734465 | 0.829807 | 0.812607 |

### Meta-Learner Training Dataset

| Parameter | Value |
|---|---:|
| Temporal folds | 3 |
| Base-model training operations | 12 |
| OOF training records | 82,290 |
| OOF malicious records | 526 |
| OOF normal records | 81,764 |
| Meta-features | 4 |

The Meta-Learner is trained exclusively on development-period out-of-fold predictions.

Final test predictions are generated using the saved base models fitted on the combined training and validation periods.

The final historical test period is not used to fit the Meta-Learner.

### Meta-Learner Configuration

| Parameter | Value |
|---|---|
| Classifier | Logistic Regression |
| Input scores | 4 |
| Feature scaling | StandardScaler |
| C | 1.0 |
| Class weight | None |
| Solver | LBFGS |
| Maximum iterations | 2,000 |
| Random seed | 42 |

## Extended Seven-Model Comparison

All seven primary models are evaluated on the same test population of 121,270 employee-day records, including 401 known malicious employee-days and 29 known insiders.

### Average Precision and Alert Budget Performance

| Rank | Model | Average Precision | Precision@10 | Recall@10 | Recall@50 | Recall@100 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Stacking Meta-Learner | 0.840407 | 19.05% | 93.77% | 97.26% | 99.25% |
| 2 | EBM | 0.830492 | 18.95% | 93.27% | 98.75% | 99.50% |
| 3 | XGBoost | 0.824742 | 18.74% | 92.27% | 98.00% | 99.25% |
| 4 | Random Forest | 0.565452 | 17.38% | 85.54% | 97.76% | 98.25% |
| 5 | GLM | 0.025392 | 0.76% | 3.74% | 58.60% | 82.29% |
| 6 | Per-user Isolation Forest | 0.011626 | 1.52% | 7.48% | 29.68% | 43.39% |
| 7 | Pooled Isolation Forest | 0.009136 | 0.76% | 3.74% | 10.22% | 35.16% |

### Stacking Alert Budget Analysis

| Metric | Top 10/day | Top 50/day | Top 100/day |
|---|---:|---:|---:|
| Precision | 19.05% | 4.10% | 2.44% |
| Recall | 93.77% | 97.26% | 99.25% |
| Malicious days detected | 376 | 390 | 398 |
| Missed malicious days | 25 | 11 | 3 |
| Distinct insiders detected | 29/29 | 29/29 | 29/29 |

### Key Comparative Findings

- Stacking achieves the highest observed Average Precision among the seven primary models.
- Stacking achieves the highest observed recall at 10 daily alerts.
- Stacking identifies all 29 known test insiders at a budget of 10 daily alerts.
- EBM retains higher recall at budgets of 50 and 100 daily alerts.
- GLM outperforms both unsupervised Isolation Forest baselines in Average Precision.
- Higher alert budgets increase detection coverage but introduce additional analyst workload.
- Statistical significance of performance differences has not been established.

### Improvement Over EBM

| Metric | EBM | Full Stacking |
|---|---:|---:|
| Average Precision | 0.830492 | 0.840407 |
| Precision@10 | 18.95% | 19.05% |
| Recall@10 | 93.27% | 93.77% |
| Malicious days detected @10 | 374 | 376 |
| Missed malicious days @10 | 27 | 25 |
| Known insiders detected @10 | 29/29 | 29/29 |

Full Stacking improves observed Average Precision by approximately 0.99 percentage points relative to EBM on the existing historical test set.

## Stacking Ablation Study

Leave-one-model-out experiments evaluate the incremental predictive utility of individual base models.

For each experiment, the Meta-Learner is retrained using the remaining out-of-fold prediction features.

The original base-model predictions are reused without retraining the underlying base models.

### Ablation Results

| Configuration | Base Models | Average Precision | Recall@10 | AP Change |
|---|---:|---:|---:|---:|
| Full Stacking | 4 | 0.840407 | 93.77% | 0.000000 |
| Without GLM | 3 | 0.861979 | 94.76% | +0.021572 |
| Without Random Forest | 3 | 0.836800 | 93.77% | -0.003607 |
| Without XGBoost | 3 | 0.828485 | 92.27% | -0.011922 |
| Without EBM | 3 | 0.699011 | 91.52% | -0.141396 |

### Ablation Findings

- Removing EBM produces the largest observed reduction in Average Precision.
- Removing XGBoost reduces ensemble performance.
- Removing Random Forest produces a relatively small performance reduction.
- Removing GLM improves observed test Average Precision by approximately 2.16 percentage points.
- The complete four-model ensemble is reproduced with an Average Precision difference of 0.0.

The reduced ensemble containing EBM, XGBoost and Random Forest achieves an observed Average Precision of 0.861979.

However, this reduced configuration is an exploratory ablation result selected after examining the existing test results. It requires independent validation before being considered a final improved model.

GLM remains part of the primary seven-model evaluation as an interpretable statistical baseline.

## Explainable Artificial Intelligence

### Explainable Boosting Machine

- Intrinsically interpretable additive model
- 22 main feature terms
- 10 pairwise interaction terms
- Global feature importance
- Local employee-day explanations
- Prediction reconstruction verification

### XGBoost with SHAP

- TreeSHAP explanations
- Global feature importance
- Local feature contributions
- Waterfall plots
- True-positive explanations
- False-positive explanations
- False-negative explanations
- True-negative explanations

### Generalized Linear Model

- Standardized coefficients
- Positive and negative feature associations
- Absolute coefficient importance
- Odds ratios per standard deviation
- Interpretable statistical decision function

### Stacking Meta-Learner

The logistic Meta-Learner provides exact additive explanations at the base-model score level.

| Base Model | Standardized Coefficient | Odds Ratio per SD |
|---|---:|---:|
| EBM | 0.937968 | 2.554784 |
| GLM | 0.758609 | 2.135305 |
| XGBoost | 0.295548 | 1.343862 |
| Random Forest | 0.024082 | 1.024375 |

The standardized coefficient represents the fitted association between a base-model score and the Meta-Learner log-odds, conditional on the remaining scores.

Coefficient magnitude does not necessarily represent incremental predictive utility, as demonstrated by the ablation study.

### Local Ensemble Explanation

Each base-model score is standardized using the fitted Meta-Learner scaler.

The local contribution of a base model is calculated as its standardized score multiplied by its fitted coefficient.

The individual contributions are added to the intercept, producing the combined log-odds.

Applying the sigmoid function reconstructs the final ensemble score.

These explanations describe the Meta-Learner decision rather than individual behavioral feature contributions within the underlying base models.

## Research Experiments

### Unseen-Employee Generalization

Five repeated employee holdout experiments evaluate performance on employees excluded from model fitting.

| Metric | EBM | XGBoost |
|---|---:|---:|
| Mean Average Precision | 0.7293 | 0.7515 |
| Mean Recall@2/day | 86.19% | 84.02% |
| Mean Recall@10/day | 97.57% | 96.96% |

Each experiment evaluates 184 held-out employees.

These original generalization experiments apply to EBM and XGBoost. Equivalent unseen-employee experiments have not yet been established for GLM or Stacking.

### Explanation Alignment

Explanations are compared against known malicious activity categories using an activity-to-feature mapping.

| Metric | EBM | XGBoost |
|---|---:|---:|
| Feature Alignment | 42.24% | 51.14% |
| Activity Coverage | 95.35% | 97.31% |
| Positive Attribution Alignment | 66.04% | 75.06% |
| Hit@5 | 99.25% | 99.25% |

These metrics measure activity-category alignment rather than causal explanation correctness.

### Explanation Stability

Top-five feature explanation stability under synthetic activity-count perturbations:

| Perturbation | EBM | XGBoost |
|---|---:|---:|
| 5% | 89.88% | 91.38% |
| 10% | 86.63% | 87.86% |
| 20% | 84.33% | 84.94% |

### Additional Research Experiments

- Attack scenario analysis
- Isolation Forest training contamination analysis
- Explanation agreement comparison
- Model serialization verification
- Explanation computation performance
- Behavioral feature audits
- Chronological data audits
- GLM hyperparameter evaluation
- Temporal out-of-fold stacking
- Seven-model comparative evaluation
- Base-model ablation analysis
- Mathematical explanation reconstruction

## Model Verification

### Original Saved Model Verification

| Model | Samples Verified | Maximum Score Difference | Status |
|---|---:|---:|---|
| EBM | 1,000 | 1.11e-16 | PASS |
| XGBoost | 1,000 | 2.80e-08 | PASS |
| Random Forest | 1,000 | 7.98e-17 | PASS |
| Pooled Isolation Forest | 1,000 | 9.71e-17 | PASS |
| Per-user Isolation Forest | 1,000 | 9.89e-17 | PASS |

All five original saved models were successfully loaded and verified in the extension environment.

### Stacking Verification

| Verification | Result |
|---|---|
| Saved Meta-Learner loaded | PASS |
| Test records verified | 121,270 |
| Maximum saved score difference | 3.37e-08 |
| Full ensemble AP reproduction difference | 0.0 |
| Mathematical reconstruction records | 121,270 |
| Maximum reconstruction difference | 3.33e-16 |
| Final verification | PASS |

The mathematical reconstruction confirms the numerical fidelity of the Meta-Learner explanations.

It does not establish causal correctness, external generalization or real-world detection reliability.

## Interactive Dashboard

The Streamlit dashboard contains nine pages.

| Page | Functionality |
|---|---|
| Overview | Dataset statistics and activity summaries |
| User Behaviour Analytics | Employee behavioral activity analysis |
| Threat Detection | Historical threat scores and daily alert ranking |
| Explainable AI | Local and global model explanations |
| Ground Truth Validation | Comparison with known malicious activity labels |
| Global ML Evaluation | Original controlled machine learning comparison |
| Attack Scenario Analysis | Scenario-specific detection evaluation |
| Model Reliability & Explainability | Model reliability and explanation research |
| GLM & Ensemble Analysis | Extended seven-model comparison and ensemble experiments |

### GLM & Ensemble Analysis

The new dashboard page contains six analytical tabs:

1. Model Comparison
2. GLM Explainability
3. Temporal Stacking
4. Ablation Study
5. Local Explanation
6. Research Limitations

Features include:

- Seven-model performance comparison
- Interactive daily alert budget selection
- Precision and recall visualization
- Downloadable comparison CSV
- GLM coefficient visualization
- GLM odds ratios
- GLM hyperparameter results
- Temporal fold performance
- Meta-Learner coefficient analysis
- Full versus reduced ensemble comparison
- Ablation performance visualization
- Local base-model log-odds contributions
- Mathematical score reconstruction
- Research limitation documentation

## Dashboard Testing

Automated functional testing was performed using Streamlit AppTest.

### Default-State Regression Testing

| Dashboard Page | Result |
|---|---|
| Overview | PASS |
| User Behaviour Analytics | PASS |
| Threat Detection | PASS |
| Explainable AI | PASS |
| Ground Truth Validation | PASS |
| Global ML Evaluation | PASS |
| Attack Scenario Analysis | PASS |
| Model Reliability & Explainability | PASS |
| GLM & Ensemble Analysis | PASS |

All nine dashboard pages completed default-state execution without reported exceptions or Streamlit errors.

### Interactive Testing

| Control | Configuration | Result |
|---|---|---|
| Daily alert budget | 10 | PASS |
| Daily alert budget | 50 | PASS |
| Daily alert budget | 100 | PASS |
| Local explanation record count | 10 | PASS |
| Local explanation record count | 20 | PASS |
| Local explanation record count | 50 | PASS |
| Local explanation record count | 100 | PASS |

All seven tested interactive configurations passed.

Deprecated Streamlit `use_container_width` parameters were replaced with supported width settings.

Final regression testing confirmed successful execution of all nine pages following the cleanup.

Automated functional tests do not constitute exhaustive interaction or visual layout testing.

## Technology Stack

### Programming and Data Processing

- Python
- Pandas
- NumPy
- SciPy

### Machine Learning

- Scikit-learn
- XGBoost
- InterpretML

### Explainability

- SHAP
- Explainable Boosting Machine
- GLM coefficients
- Logistic Meta-Learner contributions

### Model Persistence

- Joblib

### Dashboard and Visualization

- Streamlit
- Plotly
- Matplotlib

### Development and Version Control

- Windows
- Virtual environments
- Git
- GitHub

The original development environment uses Python 3.14.4.

The extended GLM and Stacking experiments were implemented and tested using Python 3.14.2 on Windows.

## Project Structure

```text
Insider_Threat_Shared/
|
|-- preprocessing/
|   |-- preprocess.py
|
|-- features/
|   |-- create_features.py
|   |-- advanced_features.py
|   |-- http_features.py
|   |-- merge_advanced_features.py
|
|-- models/
|
|-- evaluation/
|   |-- ground_truth.py
|   |-- prepare_controlled_data.py
|   |-- check_common_eligibility.py
|   |-- controlled_model_comparison.py
|   |-- verify_controlled_models.py
|   |-- controlled_glm.py
|   |-- controlled_stacking.py
|   |-- extended_model_comparison.py
|   |-- stacking_ablation.py
|   |-- explain_controlled_ebm.py
|   |-- explain_controlled_xgboost.py
|   |-- compare_explainability.py
|   |-- evaluate_attack_scenarios.py
|   |-- evaluate_explanation_alignment.py
|   |-- evaluate_explanation_stability.py
|   |-- evaluate_controlled_generalization.py
|   |-- evaluate_if_contamination.py
|
|-- backend/
|
|-- dashboard/
|   |-- app.py
|   |-- ml_backend.py
|   |-- real_ml_pages.py
|   |-- evaluation_pages.py
|   |-- ensemble_pages.py
|   |-- .streamlit/
|
|-- tests/
|
|-- reports/
|   |-- research_results/
|       |-- contamination/
|       |-- extended/
|
|-- config.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

The following generated or local directories are excluded from version control:

- dataset/
- data/
- processed/
- outputs/
- saved_models/

Trained model files, employee-level predictions and raw datasets are not distributed through GitHub.

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/P-alak-web/major-project.git
cd major-project
git checkout feature/advanced-uba-models
```

### Step 2: Create a Virtual Environment

```bash
py -3.14 -m venv .venv
```

### Step 3: Activate the Environment

Windows CMD:

```cmd
.venv\Scripts\activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Verify Dependencies

```bash
python -m pip check
```

## Reproducing the Experiments

Execute the following stages from the repository root using the virtual environment's Python interpreter.

The original CERT r4.2 dataset and answer files must be obtained separately.

Inspect the preprocessing and ground-truth scripts for their required input paths and command-line arguments before execution.

Alternatively, trusted project teammates may restore previously generated datasets and model artifacts without repeating all preprocessing and training stages.

### Stage 1: Data Preparation

Relevant scripts:

```text
preprocessing/preprocess.py
features/create_features.py
features/advanced_features.py
features/http_features.py
features/merge_advanced_features.py
evaluation/ground_truth.py
```

Required generated data files:

```text
processed/user_daily_features_advanced_v2.csv
outputs/ground_truth/ground_truth_user_day.csv
outputs/ground_truth/ground_truth_events.csv
```

### Stage 2: Controlled Model Evaluation

```bash
python evaluation/prepare_controlled_data.py
python evaluation/check_common_eligibility.py
python evaluation/controlled_model_comparison.py
python evaluation/verify_controlled_models.py
```

If the original trained models and predictions have already been restored, run the preparation and verification scripts before deciding whether retraining is necessary.

### Stage 3: Explainability Evaluation

```bash
python evaluation/explain_controlled_xgboost.py
python evaluation/explain_controlled_ebm.py
python evaluation/compare_explainability.py
python evaluation/evaluate_attack_scenarios.py
python evaluation/evaluate_explanation_alignment.py
python evaluation/evaluate_explanation_stability.py
```

### Stage 4: Generalization Evaluation

```bash
python evaluation/evaluate_controlled_generalization.py
```

### Stage 5: Contamination Experiment

```bash
python evaluation/evaluate_if_contamination.py
```

### Stage 6: GLM Experiment

```bash
python evaluation/controlled_glm.py
```

This generates:

- Trained GLM and fitted scaler
- Validation results
- Selected hyperparameters
- Test evaluation metrics
- Employee-day predictions
- Feature coefficient importance

### Stage 7: Temporal Stacking Experiment

```bash
python evaluation/controlled_stacking.py
```

This experiment requires the original controlled Random Forest, XGBoost and EBM models, the trained GLM, and their selected parameter files.

It generates:

- Temporal out-of-fold predictions
- Fold-wise base-model evaluation
- Trained logistic Meta-Learner
- Final ensemble predictions
- Test evaluation metrics
- Meta-Learner coefficients
- Experiment configuration

Base models are trained sequentially during temporal fold generation to limit simultaneous memory consumption.

### Stage 8: Extended Model Comparison

```bash
python evaluation/extended_model_comparison.py
```

This combines the original five-model comparison with the GLM and Stacking metrics.

The original comparison file is preserved.

### Stage 9: Stacking Ablation Study

```bash
python evaluation/stacking_ablation.py
```

This evaluates the full stacking ensemble and four leave-one-model-out configurations.

Previously generated base-model scores are reused.

### Stage 10: Launch the Dashboard

After generating or restoring the required datasets, trained models, predictions and evaluation results:

```bash
python -m streamlit run dashboard/app.py
```

Open the local dashboard in a browser:

```text
http://localhost:8501
```

The dashboard cannot run fully from a fresh GitHub clone until the required local artifacts have been generated or restored.

## Generated Experiment Outputs

### GLM Outputs

```text
outputs/eval/controlled/glm/
|-- glm.pkl
|-- glm_metrics.csv
|-- glm_feature_importance.csv
|-- glm_selected_parameters.json
|-- glm_validation_results.csv
|-- predictions_glm.csv
```

### Stacking Outputs

```text
outputs/eval/controlled/stacking/
|-- stacking_meta_learner.pkl
|-- stacking_metrics.csv
|-- stacking_config.json
|-- stacking_fold_results.csv
|-- stacking_model_importance.csv
|-- stacking_oof_predictions.csv
|-- stacking_test_meta_features.csv
|-- predictions_stacking.csv
|-- ablation/
    |-- stacking_ablation_results.csv
    |-- predictions_full_stacking.csv
    |-- predictions_without_glm.csv
    |-- predictions_without_random_forest.csv
    |-- predictions_without_xgboost.csv
    |-- predictions_without_ebm.csv
```

### Consolidated Comparison

```text
outputs/eval/controlled/extended_model_comparison.csv
```

These generated outputs remain local and are excluded from version control.

## Research Results

Original aggregate experimental results are preserved in:

```text
reports/research_results/
```

These include:

- Controlled model comparisons
- Selected hyperparameters
- Generalization results
- Scenario evaluation
- Explanation alignment
- Explanation stability
- Feature importance
- Model verification
- Contamination analysis

Extended aggregate experimental results are preserved in:

```text
reports/research_results/extended/
```

### Extended Research Files

```text
extended/
|-- extended_model_comparison.csv
|-- glm_metrics.csv
|-- glm_feature_importance.csv
|-- glm_selected_parameters.json
|-- glm_validation_results.csv
|-- stacking_metrics.csv
|-- stacking_model_importance.csv
|-- stacking_fold_results.csv
|-- stacking_config.json
|-- stacking_ablation_results.csv
```

These aggregate summaries can be inspected without retraining the models.

Raw datasets, trained PKL models and employee-level prediction exports are not included in the repository.

## Key Research Findings

1. The full temporal stacking ensemble achieves an observed Average Precision of 0.840407, outperforming the original five models on the primary comparison metric.

2. EBM remains the strongest original controlled model and provides intrinsically interpretable behavioral feature explanations.

3. Full Stacking identifies all 29 known test insiders at a daily alert budget of 10.

4. Full Stacking detects 398 out of 401 known malicious test employee-days at a daily alert budget of 100.

5. EBM retains slightly higher recall at larger daily alert budgets.

6. GLM provides a useful interpretable statistical baseline but demonstrates limited standalone predictive performance.

7. The exploratory ablation configuration without GLM achieves an Average Precision of 0.861979.

8. Removing EBM produces the largest observed reduction in ensemble performance.

9. Meta-Learner coefficient magnitude does not necessarily indicate incremental predictive utility.

10. Exact local Meta-Learner score reconstruction was verified across all 121,270 test records.

11. All nine Streamlit dashboard pages and seven tested interactive configurations execute successfully.

## Research Contributions

The framework integrates the following research components:

- Common behavioral feature engineering across detection models
- Chronological controlled evaluation
- Analyst-budget-based alert ranking
- Comparative supervised and unsupervised model evaluation
- Intrinsically interpretable machine learning
- SHAP-based feature explanations
- Explanation alignment and stability analysis
- Employee holdout generalization experiments
- Interpretable GLM baseline
- Temporal out-of-fold ensemble learning
- Base-model ablation analysis
- Exact additive Meta-Learner explanations
- Interactive research dashboard
- Preserved aggregate experimental results

## Research Limitations

### Dataset Limitations

- CERT r4.2 is a synthetic historical dataset.
- The dataset is highly imbalanced.
- Unlabelled employee-days are assumed normal for evaluation.
- Scenario-specific sample sizes are unequal.
- Explicit user-relative and peer-group baseline features are absent.
- Synthetic perturbations do not reproduce all real-world behavior changes.

### Evaluation Limitations

- The historical test period has been examined repeatedly during development.
- Statistical significance of observed model performance differences has not been established.
- Employee holdouts exclude employees from model fitting but do not constitute independent external validation.
- Equivalent unseen-employee generalization experiments have not yet been established for the new GLM and Stacking models.
- High recall is accompanied by substantial false alert burden.

### Temporal Stacking Limitations

- Base-model hyperparameters were selected using the original validation period and reused across temporal folds.
- This introduces hyperparameter-selection dependence within the OOF development data.
- Strict nested temporal hyperparameter validation was not performed.
- The reduced ensemble without GLM is an exploratory ablation configuration requiring independent validation.
- Test-set ablation performance must not be treated as an unbiased estimate of a newly selected final model.

### Explainability Limitations

- Explanation alignment depends on a manually defined activity-to-feature mapping.
- Model coefficients do not establish causal relationships.
- Meta-Learner explanations describe base-model score contributions rather than complete behavioral feature attribution.
- Mathematical reconstruction establishes numerical fidelity rather than causal explanation correctness.
- Model scores are not necessarily calibrated probabilities of malicious intent.

### Implementation Limitations

- Complete raw-data preprocessing was not independently reproduced in the extension environment.
- Fresh-environment end-to-end reproducibility remains to be verified.
- Joblib resource-tracker errors occurred during EBM temporal fold training.
- All stacking folds completed successfully, and subsequent saved ensemble prediction verification passed.
- Automated dashboard testing does not constitute exhaustive visual or interaction testing.
- The framework is a historical academic prototype rather than a real-time production monitoring system.

## Future Scope

Potential future improvements include:

- Independent external dataset validation
- Nested temporal hyperparameter optimization
- Statistical confidence intervals for model comparisons
- Independent validation of reduced stacking architectures
- Unseen-employee generalization for GLM and Stacking
- Probability calibration
- User-relative behavioral baselines
- Peer-group behavioral baselines
- Additional ensemble explanation stability experiments
- Improved analyst alert prioritization
- End-to-end reproducibility testing
- Expanded automated dashboard testing
- Privacy-preserving behavioral analytics

## Team Contributions

Individual responsibilities and contributions are maintained by the project team.

Project development includes:

- Dataset preparation and behavioral feature engineering
- Supervised and unsupervised model development
- Controlled model evaluation
- Explainability research
- Generalization and contamination experiments
- GLM implementation
- Temporal Stacking Meta-Learner implementation
- Ablation studies
- Dashboard development and testing
- Research documentation and reproducibility

## Disclaimer

This system is an academic cybersecurity research prototype intended for security analyst decision support.

An anomaly or high model score is not proof of malicious intent.

The framework is not intended to make automated disciplinary decisions, replace human security investigation or establish individual employee intent.

All reported performance metrics are specific to the experimental dataset, model configurations and evaluation methodology described in this repository.
