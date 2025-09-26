import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
import joblib
import os

# 1. Load dataset
df = pd.read_csv("data.csv")

# Drop useless columns
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

# Encode target (M=1, B=0)
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Logistic Regression
model = LogisticRegression(solver="liblinear", random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Predictions
probs = model.predict_proba(X_test_scaled)[:, 1]
preds = (probs >= 0.5).astype(int)

# 6. Evaluation
print("\nClassification Report:")
print(classification_report(y_test, preds))

conf_mat = confusion_matrix(y_test, preds)
acc = accuracy_score(y_test, preds)
prec = precision_score(y_test, preds)
rec = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, probs)

print(f"\nAccuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, "
      f"F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

# 7. Save artifacts
os.makedirs("artifacts", exist_ok=True)

pd.DataFrame({
    "metric": ["accuracy","precision","recall","f1","roc_auc"],
    "value": [acc, prec, rec, f1, roc_auc]
}).to_csv("artifacts/metrics.csv", index=False)

# Confusion Matrix plot
plt.figure()
plt.imshow(conf_mat, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
for i in range(conf_mat.shape[0]):
    for j in range(conf_mat.shape[1]):
        plt.text(j, i, str(conf_mat[i,j]), ha="center", va="center")
plt.savefig("artifacts/confusion_matrix.png")
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, probs)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.2f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("artifacts/roc_curve.png")
plt.close()

# Sigmoid function visualization
z = np.linspace(-10,10,400)
sig = 1 / (1 + np.exp(-z))
plt.figure()
plt.plot(z, sig)
plt.title("Sigmoid Function")
plt.xlabel("z")
plt.ylabel("sigmoid(z)")
plt.savefig("artifacts/sigmoid.png")
plt.close()

# Save model & scaler
joblib.dump(model, "artifacts/logistic_model.joblib")
joblib.dump(scaler, "artifacts/scaler.joblib")

print("\nAll artifacts saved in 'artifacts/' folder.")
