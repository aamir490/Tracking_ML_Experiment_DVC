# src/train.py
import yaml, json, os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# ----------------------------
# Paths (change BASE if needed)
# ----------------------------
BASE = "/content/drive/MyDrive/MLOPS/Tracking_ML_Experiment_DVC"
params_path = os.path.join(BASE, "params.yaml")
data_path = os.path.join(BASE, "data/students.csv")
model_path = os.path.join(BASE, "models/student_model.pkl")
metrics_path = os.path.join(BASE, "metrics.json")

# ----------------------------
# Load params
# ----------------------------
with open(params_path) as f:
    params = yaml.safe_load(f)

# Hyperparameters for RandomForest
rf_params = params["train"]
# Train-test split ratio
test_size = params["fit"]["test_size"]

# ----------------------------
# Load dataset
# ----------------------------
df = pd.read_csv(data_path)

# Features (all columns except target)
X = df.drop(columns=["purchased"])
y = df["purchased"]

# ----------------------------
# Split data
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=rf_params.get("random_state", 42)
)

# ----------------------------
# Train model
# ----------------------------
model = RandomForestClassifier(
    n_estimators=rf_params.get("n_estimators", 100),
    max_depth=rf_params.get("max_depth", None),
    random_state=rf_params.get("random_state", 42)
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

# ----------------------------
# Calculate metrics
# ----------------------------
metrics = {
    "accuracy": float(accuracy_score(y_test, preds)),
    "precision": float(precision_score(y_test, preds, zero_division=0)),
    "recall": float(recall_score(y_test, preds, zero_division=0)),
    "f1": float(f1_score(y_test, preds, zero_division=0))
}

# ----------------------------
# Save model & metrics
# ----------------------------
os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(model, model_path)

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print("✅ Model trained and saved:", model_path)
print("✅ Metrics saved:", metrics_path)
print("📊 Metrics:", metrics)
