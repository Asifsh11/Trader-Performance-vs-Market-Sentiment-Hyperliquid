import { useState } from "react";

const steps = [
  {
    id: 1,
    phase: "01",
    title: "Problem Definition",
    tag: "FOUNDATION",
    color: "#FF6B35",
    content: {
      goal: "Frame the ML problem type before touching data.",
      points: [
        "Supervised / Unsupervised / Reinforcement / Self-supervised?",
        "Regression, Classification (binary/multi-class/multi-label), Clustering, Ranking?",
        "Define the business metric → map it to an ML metric (Accuracy, F1, AUC-ROC, RMSE, mAP…)",
        "Baseline: what does a dumb rule-based system score? Beat that first.",
      ],
      code: `# Decision checklist (pseudocode mindset)
# Do you have labeled data?   → Supervised
# Are labels continuous?      → Regression
# Are labels categorical?     → Classification
# No labels?                  → Unsupervised (clustering / dim-reduction)
# Sequential decisions + reward? → Reinforcement Learning`,
    },
  },
  {
    id: 2,
    phase: "02",
    title: "Data Collection & Versioning",
    tag: "DATA",
    color: "#4ECDC4",
    content: {
      goal: "Raw data pipeline with reproducibility baked in.",
      points: [
        "Sources: CSVs, SQL (MySQL/Postgres), APIs, scraping, Kaggle, HuggingFace datasets",
        "Version your data with DVC (Data Version Control) — treat data like code",
        "Log provenance: where did each row come from?",
        "Split strategy early: train / val / test — never leak test set",
      ],
      code: `import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("raw_data.csv")

# Stratified split to preserve class distribution
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)
# Ratio → 70% train | 15% val | 15% test`,
    },
  },
  {
    id: 3,
    phase: "03",
    title: "Exploratory Data Analysis",
    tag: "EDA",
    color: "#A8DADC",
    content: {
      goal: "Understand distributions, correlations, anomalies before modeling.",
      points: [
        "Shape, dtypes, null counts, value_counts for categoricals",
        "Distribution plots: histograms, boxplots (outlier detection)",
        "Correlation matrix — Pearson for numeric, Cramér's V for categorical",
        "Target imbalance check → dictates sampling strategy later",
        "Use ydata-profiling (ex pandas-profiling) for automated EDA reports",
      ],
      code: `import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Quick profiling
print(df.describe())
print(df.isnull().sum())
print(df["target"].value_counts(normalize=True))  # class balance

# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm")
plt.tight_layout()
plt.show()

# Automated EDA (install: pip install ydata-profiling)
from ydata_profiling import ProfileReport
report = ProfileReport(df, title="EDA Report", explorative=True)
report.to_file("eda_report.html")`,
    },
  },
  {
    id: 4,
    phase: "04",
    title: "Data Preprocessing",
    tag: "PREPROCESSING",
    color: "#FFE66D",
    content: {
      goal: "Clean, encode, scale — always fit on train, transform on val/test.",
      points: [
        "Missing values: SimpleImputer (mean/median/mode) or KNNImputer",
        "Categorical encoding: OrdinalEncoder (ordinal), OneHotEncoder (nominal)",
        "Scaling: StandardScaler (Gaussian-ish), MinMaxScaler (bounded), RobustScaler (outlier-heavy)",
        "Outlier treatment: IQR clipping, Winsorizing, Isolation Forest",
        "Use sklearn Pipelines — prevents data leakage, makes deployment clean",
      ],
      code: `from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

numeric_features = ["age", "income", "score"]
categorical_features = ["gender", "region"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])`,
    },
  },
  {
    id: 5,
    phase: "05",
    title: "Feature Engineering",
    tag: "FEATURES",
    color: "#C77DFF",
    content: {
      goal: "Create signal. Domain knowledge > algorithmic brute force.",
      points: [
        "Interaction terms, polynomial features (PolynomialFeatures)",
        "Date decomposition: day_of_week, is_weekend, hour_sin/cos (cyclical encoding)",
        "Target encoding for high-cardinality categoricals (use cross-validation folds to avoid leakage)",
        "Log/Box-Cox transform skewed continuous features",
        "Feature selection: SelectKBest, mutual_info_classif, SHAP importance post-model",
      ],
      code: `import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# Cyclical encoding for time features (prevents 23→0 discontinuity)
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

# Log transform (add 1 to handle zeros)
df["log_income"] = np.log1p(df["income"])

# Interaction features
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_poly = poly.fit_transform(X_train[numeric_features])

# SHAP-based feature importance (post first model)
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val)
shap.summary_plot(shap_values, X_val)`,
    },
  },
  {
    id: 6,
    phase: "06",
    title: "Model Selection",
    tag: "MODELING",
    color: "#FF6B6B",
    content: {
      goal: "Start simple. Complexity earns its place.",
      points: [
        "Baseline: LogisticRegression / LinearRegression / DummyClassifier",
        "Tree ensembles: RandomForest → XGBoost → LightGBM (industry default for tabular)",
        "Neural networks: only when volume > 100K rows or unstructured data",
        "Use cross_val_score (k-fold) for reliable estimates, not single train/val split",
        "Compare with same preprocessing pipeline to avoid confounding",
      ],
      code: `from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score
import numpy as np

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
}

for name, model in models.items():
    # Wrap model in full pipeline
    full_pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    scores = cross_val_score(full_pipeline, X_train, y_train, cv=5, scoring="f1_macro")
    print(f"{name}: {scores.mean():.4f} ± {scores.std():.4f}")`,
    },
  },
  {
    id: 7,
    phase: "07",
    title: "Hyperparameter Tuning",
    tag: "OPTIMIZATION",
    color: "#06D6A0",
    content: {
      goal: "Optimize without overfitting to the validation set.",
      points: [
        "GridSearchCV: exhaustive, small param spaces",
        "RandomizedSearchCV: large param spaces, faster",
        "Optuna: Bayesian optimization, industry standard for serious tuning",
        "Always tune on train+val (CV folds), evaluate final model on held-out test",
        "Log all trials — MLflow or Optuna's built-in study dashboard",
      ],
      code: `import optuna
from sklearn.metrics import f1_score

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }
    model = XGBClassifier(**params, eval_metric="logloss", random_state=42)
    pipeline = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1_macro")
    return scores.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100, show_progress_bar=True)

print("Best params:", study.best_params)
print("Best F1:", study.best_value)`,
    },
  },
  {
    id: 8,
    phase: "08",
    title: "Evaluation & Interpretability",
    tag: "EVALUATION",
    color: "#F72585",
    content: {
      goal: "Evaluate on test set ONCE. Diagnose failures. Explain predictions.",
      points: [
        "Classification: Confusion matrix, Precision/Recall/F1, AUC-ROC, AUC-PR (imbalanced)",
        "Regression: RMSE, MAE, R², MAPE",
        "Calibration: reliability diagram (predicted probability vs actual frequency)",
        "SHAP for global + local explanations — required in regulated industries",
        "Error analysis: where does it fail? Build stratified slices",
      ],
      code: `from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import ConfusionMatrixDisplay
import shap

# Final evaluation on held-out test set (only once)
y_pred = best_pipeline.predict(X_test)
y_proba = best_pipeline.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print(f"AUC-ROC: {roc_auc_score(y_test, y_proba):.4f}")

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

# SHAP explainability
explainer = shap.TreeExplainer(best_pipeline.named_steps["model"])
X_test_transformed = best_pipeline.named_steps["preprocessor"].transform(X_test)
shap_values = explainer.shap_values(X_test_transformed)
shap.summary_plot(shap_values, X_test_transformed)`,
    },
  },
  {
    id: 9,
    phase: "09",
    title: "Experiment Tracking",
    tag: "MLOPS",
    color: "#3A86FF",
    content: {
      goal: "Every run logged. Reproducible. Comparable.",
      points: [
        "MLflow: open source, local or remote, integrates with sklearn/XGBoost/PyTorch",
        "Log: params, metrics, artifacts (model pkl, plots, data samples)",
        "DVC: version data + models alongside code in Git",
        "Use mlflow.autolog() for sklearn/XGBoost — zero boilerplate",
        "W&B (Weights & Biases): preferred for deep learning projects",
      ],
      code: `import mlflow
import mlflow.sklearn

mlflow.set_experiment("classification_project")

with mlflow.start_run(run_name="lgbm_optuna_v3"):
    mlflow.log_params(study.best_params)
    mlflow.log_metric("f1_macro_cv", study.best_value)
    mlflow.log_metric("auc_roc_test", roc_auc_score(y_test, y_proba))

    # Log full pipeline (preprocessor + model)
    mlflow.sklearn.log_model(best_pipeline, "model")

    # Log artifacts
    mlflow.log_artifact("eda_report.html")
    mlflow.log_figure(plt.gcf(), "confusion_matrix.png")

# Retrieve later
loaded_model = mlflow.sklearn.load_model("runs:/<run_id>/model")`,
    },
  },
  {
    id: 10,
    phase: "10",
    title: "Deployment",
    tag: "PRODUCTION",
    color: "#FB8500",
    content: {
      goal: "Serve predictions. Monitor drift. Retrain on signal.",
      points: [
        "Serialize pipeline: joblib.dump (sklearn) — saves preprocessor + model together",
        "REST API: FastAPI (production standard) — async, auto-docs, Pydantic validation",
        "Containerize: Docker → deploy on AWS SageMaker / GCP Vertex / Azure ML",
        "Monitor: evidently for data drift + concept drift",
        "Retraining trigger: metric degradation, data drift threshold, scheduled cadence",
      ],
      code: `# serialize
import joblib
joblib.dump(best_pipeline, "model_pipeline_v1.joblib")

# FastAPI serving (main.py)
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, pandas as pd

app = FastAPI()
pipeline = joblib.load("model_pipeline_v1.joblib")

class InputData(BaseModel):
    age: float
    income: float
    score: float
    gender: str
    region: str

@app.post("/predict")
def predict(data: InputData):
    df = pd.DataFrame([data.model_dump()])
    prediction = pipeline.predict(df)[0]
    probability = pipeline.predict_proba(df)[0].max()
    return {"prediction": int(prediction), "confidence": round(float(probability), 4)}

# Run: uvicorn main:app --host 0.0.0.0 --port 8000`,
    },
  },
];

export default function MLRoadmap() {
  const [active, setActive] = useState(0);
  const step = steps[active];

  return (
    <div style={{
      fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
      background: "#0a0a0f",
      color: "#e0e0e0",
      minHeight: "100vh",
      display: "flex",
      flexDirection: "column",
    }}>
      {/* Header */}
      <div style={{
        borderBottom: "1px solid #1e1e2e",
        padding: "20px 32px",
        display: "flex",
        alignItems: "center",
        gap: "16px",
        background: "#0d0d1a",
      }}>
        <div style={{
          width: "8px", height: "8px", borderRadius: "50%",
          background: "#FF6B35", boxShadow: "0 0 12px #FF6B35"
        }} />
        <span style={{ color: "#666", fontSize: "11px", letterSpacing: "3px" }}>ML PIPELINE</span>
        <span style={{ color: "#333" }}>—</span>
        <span style={{ color: "#888", fontSize: "11px", letterSpacing: "2px" }}>INDUSTRY STANDARD WORKFLOW</span>
      </div>

      <div style={{ display: "flex", flex: 1, overflow: "hidden" }}>
        {/* Sidebar */}
        <div style={{
          width: "220px",
          minWidth: "220px",
          borderRight: "1px solid #1e1e2e",
          overflowY: "auto",
          background: "#0d0d1a",
        }}>
          {steps.map((s, i) => (
            <div
              key={s.id}
              onClick={() => setActive(i)}
              style={{
                padding: "14px 20px",
                cursor: "pointer",
                borderLeft: `3px solid ${active === i ? s.color : "transparent"}`,
                background: active === i ? "#13131f" : "transparent",
                transition: "all 0.15s",
                borderBottom: "1px solid #111",
              }}
            >
              <div style={{ fontSize: "10px", color: active === i ? s.color : "#444", letterSpacing: "2px", marginBottom: "4px" }}>
                {s.phase}
              </div>
              <div style={{ fontSize: "12px", color: active === i ? "#fff" : "#666", lineHeight: 1.3 }}>
                {s.title}
              </div>
            </div>
          ))}
        </div>

        {/* Main content */}
        <div style={{ flex: 1, overflowY: "auto", padding: "32px 40px" }}>
          <div style={{ maxWidth: "860px" }}>
            {/* Phase header */}
            <div style={{ display: "flex", alignItems: "baseline", gap: "16px", marginBottom: "8px" }}>
              <span style={{
                fontSize: "48px", fontWeight: "900", color: step.color,
                opacity: 0.2, lineHeight: 1,
              }}>{step.phase}</span>
              <div>
                <div style={{
                  display: "inline-block",
                  background: step.color + "22",
                  color: step.color,
                  fontSize: "10px",
                  letterSpacing: "3px",
                  padding: "3px 10px",
                  borderRadius: "2px",
                  border: `1px solid ${step.color}44`,
                  marginBottom: "6px",
                }}>{step.tag}</div>
                <h1 style={{ margin: 0, fontSize: "26px", fontWeight: "700", color: "#f0f0f0" }}>
                  {step.title}
                </h1>
              </div>
            </div>

            {/* Goal */}
            <div style={{
              background: "#13131f",
              border: `1px solid ${step.color}33`,
              borderLeft: `3px solid ${step.color}`,
              padding: "12px 18px",
              marginTop: "20px",
              marginBottom: "24px",
              fontSize: "13px",
              color: "#ccc",
              borderRadius: "0 4px 4px 0",
            }}>
              <span style={{ color: step.color, fontWeight: "700", letterSpacing: "1px", fontSize: "10px" }}>OBJECTIVE  </span>
              {step.content.goal}
            </div>

            {/* Key points */}
            <div style={{ marginBottom: "28px" }}>
              {step.content.points.map((pt, i) => (
                <div key={i} style={{
                  display: "flex", gap: "12px", alignItems: "flex-start",
                  padding: "8px 0",
                  borderBottom: "1px solid #111",
                }}>
                  <span style={{ color: step.color, fontSize: "11px", marginTop: "2px", minWidth: "16px" }}>
                    {String(i + 1).padStart(2, "0")}
                  </span>
                  <span style={{ fontSize: "13px", color: "#bbb", lineHeight: 1.6 }}>{pt}</span>
                </div>
              ))}
            </div>

            {/* Code block */}
            <div style={{
              background: "#080810",
              border: "1px solid #1e1e2e",
              borderRadius: "6px",
              overflow: "hidden",
            }}>
              <div style={{
                background: "#0d0d1a",
                padding: "8px 16px",
                borderBottom: "1px solid #1e1e2e",
                display: "flex",
                gap: "8px",
                alignItems: "center",
              }}>
                {["#FF5F57", "#FEBC2E", "#28C840"].map((c, i) => (
                  <div key={i} style={{ width: "10px", height: "10px", borderRadius: "50%", background: c }} />
                ))}
                <span style={{ color: "#333", fontSize: "11px", marginLeft: "8px", letterSpacing: "1px" }}>
                  step_{step.phase}.py
                </span>
              </div>
              <pre style={{
                margin: 0,
                padding: "20px 24px",
                fontSize: "12px",
                lineHeight: "1.8",
                color: "#a8b2d8",
                overflowX: "auto",
                whiteSpace: "pre-wrap",
              }}>
                <code>{step.content.code}</code>
              </pre>
            </div>

            {/* Nav */}
            <div style={{ display: "flex", gap: "12px", marginTop: "32px" }}>
              {active > 0 && (
                <button
                  onClick={() => setActive(active - 1)}
                  style={{
                    background: "transparent",
                    border: "1px solid #2a2a3e",
                    color: "#666",
                    padding: "10px 20px",
                    cursor: "pointer",
                    fontSize: "11px",
                    letterSpacing: "2px",
                    borderRadius: "3px",
                  }}
                >← PREV</button>
              )}
              {active < steps.length - 1 && (
                <button
                  onClick={() => setActive(active + 1)}
                  style={{
                    background: step.color,
                    border: "none",
                    color: "#000",
                    padding: "10px 24px",
                    cursor: "pointer",
                    fontSize: "11px",
                    fontWeight: "700",
                    letterSpacing: "2px",
                    borderRadius: "3px",
                  }}
                >NEXT →</button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
