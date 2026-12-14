"""
prepare_app_models.py

Creates the model files used by the RA-Predict web app from the two XGBoost
models reported in the manuscript:

    full     10 predictors  (ESR, CRP, anti-CCP, HB, uric acid + 5 yes/no)
    routine   7 predictors  (HB, uric acid + 5 yes/no; no ESR, CRP or anti-CCP)

Run it in a folder that contains

    RA_ML_Coded_1.csv
    results_10vars/XGBoost_model.pkl                 (+ _test_results.csv, _repeatedCV_results.csv)
    results_7vars/XGBoost_7vars_model.pkl            (+ _test_results.csv, _repeatedCV_results.csv)

    python prepare_app_models.py

It writes the folder  model/  with, for each model,
    RA_Predict_<id>.json      the model in XGBoost's native format (safer across versions than a pickle)
    background_<id>.csv       100 training patients (50 RA, 50 control) for the SHAP explanation
and
    models.json               the list of models the app offers: predictors, input ranges and performance
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import xgboost
from sklearn.model_selection import train_test_split

SEED = 42
BACKGROUND_N = 100
APP_DIR = "model"

MODELS = [
    {
        "id": "full",
        "name": "All laboratory tests",
        "short": "10-predictor model",
        "description": "ESR, CRP, anti-CCP, haemoglobin and uric acid, plus five clinical questions.",
        "bundle": "results_10vars/XGBoost_model.pkl",
        "test": "results_10vars/XGBoost_test_results.csv",
        "cv": "results_10vars/XGBoost_repeatedCV_results.csv",
    },
    {
        "id": "routine",
        "name": "Without ESR, CRP and anti-CCP",
        "short": "7-predictor model",
        "description": (
            "Haemoglobin and uric acid, plus five clinical questions. Leaves out the "
            "inflammatory and serological markers that form part of the RA "
            "classification criteria, so it is less accurate."
        ),
        "bundle": "results_7vars/XGBoost_7vars_model.pkl",
        "test": "results_7vars/XGBoost_7vars_test_results.csv",
        "cv": "results_7vars/XGBoost_7vars_repeatedCV_results.csv",
    },
]

df = pd.read_csv("RA_ML_Coded_1.csv")
df.columns = df.columns.str.strip()
y = df["RA"]

os.makedirs(APP_DIR, exist_ok=True)
registry = []

for spec in MODELS:
    bundle = joblib.load(spec["bundle"])
    model, features = bundle["model"], list(bundle["features"])

    # Same stratified 80/20 split (seed 42) as in the model notebooks
    X_train, _, y_train, _ = train_test_split(
        df[features], y, test_size=0.2, stratify=y, random_state=SEED)

    rng = np.random.RandomState(SEED)
    ytr = y_train.to_numpy()
    idx = np.concatenate([
        rng.choice(np.where(ytr == 1)[0], BACKGROUND_N // 2, replace=False),
        rng.choice(np.where(ytr == 0)[0], BACKGROUND_N // 2, replace=False),
    ])
    background = X_train.iloc[idx]

    model_file = f"RA_Predict_{spec['id']}.json"
    background_file = f"background_{spec['id']}.csv"
    model.save_model(os.path.join(APP_DIR, model_file))
    background.to_csv(os.path.join(APP_DIR, background_file), index=False)

    # check: the JSON model reproduces the pickle
    check = xgboost.XGBClassifier()
    check.load_model(os.path.join(APP_DIR, model_file))
    diff = np.abs(check.predict_proba(df[features])[:, 1]
                  - model.predict_proba(df[features])[:, 1]).max()
    assert diff < 1e-6, f"{spec['id']}: JSON model differs from the pickle ({diff})"

    binary = [f for f in features if set(df[f].unique()) <= {0, 1}]
    continuous = [f for f in features if f not in binary]

    test = pd.read_csv(spec["test"]).set_index("Metric")["Value"]
    cv = pd.read_csv(spec["cv"]).set_index("Metric")

    registry.append({
        "id": spec["id"],
        "name": spec["name"],
        "short": spec["short"],
        "description": spec["description"],
        "model_file": model_file,
        "background_file": background_file,
        "features": features,
        "continuous": continuous,
        "binary": binary,
        # Range of each continuous predictor in the study data (n = 400)
        "train_ranges": {f: [float(df[f].min()), float(df[f].max())] for f in continuous},
        "performance": {
            "cv_auc": round(float(cv.loc["ROC-AUC", "Mean"]), 3),
            "cv_sensitivity": round(float(cv.loc["Sensitivity", "Mean"]), 3),
            "cv_specificity": round(float(cv.loc["Specificity", "Mean"]), 3),
            "cv_accuracy": round(float(cv.loc["Accuracy", "Mean"]), 3),
            "test_auc": round(float(test["ROC-AUC"]), 3),
            "test_sensitivity": round(float(test["Sensitivity"]), 3),
            "test_specificity": round(float(test["Specificity"]), 3),
        },
        "params": {k: v for k, v in bundle["params"].items()},
    })
    print(f"{spec['id']:8s} {len(features)} predictors | JSON vs pickle max diff {diff:.1e} | "
          f"CV AUC {registry[-1]['performance']['cv_auc']}")

with open(os.path.join(APP_DIR, "models.json"), "w") as f:
    json.dump({"xgboost_version": xgboost.__version__, "models": registry}, f, indent=2)

print(f"xgboost {xgboost.__version__} | wrote {APP_DIR}/ with {len(registry)} models")
