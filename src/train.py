# src/train.py
import yaml, json, os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Absolute paths (adjust if needed)
BASE = "/content/drive/MyDrive/MLOPS/Experiment_Tracking_DVC"
params_path = os.path.join(BASE, "params.yaml")
data_path = os.path.join(BASE, "data/students.csv")
model_path = os.path.join(BASE, "models/student_model.pkl")
metrics_path = os.path.join(BASE, "metrics.json")

# load params
with open(params_path) as f:
    params = yaml.safe_load(f)

p = params["train"]
rf_params = params["train"]

# load data
df = pd.read_csv(data_path)
# Example: assume df has features and 'target' column
X = df.drop(columns=["target"])
y = df["target"]

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=rf_params.get("random_state",42))

# model
model = RandomForestClassifier(
    n_estimators=rf_params.get("n_estimators",100),
    max_depth=rf_params.get("max_depth", None),
    random_state=rf_params.get("random_state", 42)
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

# metrics
metrics = {
    "accuracy": float(accuracy_score(y_test, preds)),
    "precision": float(precision_score(y_test, preds, zero_division=0)),
    "recall": float(recall_score(y_test, preds, zero_division=0)),
    "f1": float(f1_score(y_test, preds, zero_division=0))
}

# save metrics and model
os.makedirs(os.path.dirname(model_path), exist_ok=True)
import joblib
joblib.dump(model, model_path)

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print("✅ Model trained and saved:", model_path)
print("✅ Metrics saved:", metrics_path)
