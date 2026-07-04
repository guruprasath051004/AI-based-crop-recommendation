# step3_evaluate.py

import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ── Load data & model ──────────────────────────────────────
data = pd.read_csv("crop_data.csv")
X = data.drop('label', axis=1)
y = data['label']

with open("crop_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

y_encoded = le.transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ── Predict on test set ────────────────────────────────────
y_pred = model.predict(X_test)

# ── Accuracy ───────────────────────────────────────────────
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc * 100:.2f}%")

# ── Cross-validation (5-fold) ──────────────────────────────
cv_scores = cross_val_score(model, X, y_encoded, cv=5, scoring='accuracy')
print(f"Cross-Val Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# ── Classification report ──────────────────────────────────
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── Confusion matrix ───────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(16, 13))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlGn',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title("Confusion Matrix", fontsize=14)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png")

# ── Feature importance ─────────────────────────────────────
feature_names = X.columns.tolist()
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(9, 5))
plt.bar(range(len(feature_names)),
        importances[indices],
        color='steelblue', edgecolor='white')
plt.xticks(range(len(feature_names)),
           [feature_names[i] for i in indices])
plt.title("Feature Importance")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Saved: feature_importance.png")