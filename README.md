# Medical Insurance — Applied Machine Learning Project

Predictive modeling on a medical insurance dataset (~84,000 members) across three problems: cost prediction, customer segmentation, and claim volume forecasting.

---

## Dataset

`medical_insurance.csv` — one row per insured member with features including age, BMI, smoking status, region, chronic conditions, risk score, annual premiums, claims history, and hospitalization records.

---

## Problem 1 — Claim Cost Prediction

**Goal:** Predict the annual medical cost for each member.

Since insurance claim distributions are heavily right-skewed, standard linear regression is a poor fit. Three approaches are compared:

| Notebook | Model | Why |
|---|---|---|
| `Q1_LinearRegression.ipynb` | Multiple Linear Regression | Baseline |
| `Q1_TweedieRegressor.ipynb` | Tweedie GLM | Handles skewed, zero-inflated cost distributions |
| `Q1_TwoPartModel.ipynb` | Two-Part Model | Separates "will there be a claim?" from "how much?" |

Preprocessing in `Q1_PreprocessingAndEda.ipynb`. Data: `cleaned_medical_insurance_problem1.csv`, `mlr_data.csv`.

---

## Problem 2 — Customer Stratification

**Goal:** Segment members into groups for targeted care management.

Pipeline:
1. Log-transform skewed variables (claims, costs, hospitalizations)
2. One-hot encode categoricals → **PCA** to 15 components
3. Cluster with **K-Means** (k=6) and **GMM** (k=6)
4. Visualize clusters in 2D with **UMAP**

Top drivers of PC1: `chronic_count`, `risk_score`, `is_high_risk`, `annual_medical_cost`.

Notebook: `Q2_Clustering.ipynb` — Data: `cleaned_medical_insurance.csv`.

---

## Problem 3 — Claim Volume Prediction

**Goal:** Predict how many claims a member will file (count data → integer ≥ 0).

| Notebook | Model |
|---|---|
| `Q3_PoissonRegression.ipynb` | Poisson GLM (baseline) |
| `Q3_GradientBoosting.ipynb` | Gradient Boosting (ensemble) |

Top predictors: `visits_last_year`, `risk_score`, `avg_claim_amount`.

Preprocessing: `Q3_Preprocesing.ipynb` — Data: `cleaned_medical_insurance.csv`.

---

## Setup
```bash
git clone https://github.com/Vedant9799/AMLProject.git
cd AMLProject
pip install numpy pandas matplotlib seaborn scikit-learn umap-learn jupyter
jupyter notebook
```

Open the notebooks in order (Preprocessing → Model notebooks) for each problem.
