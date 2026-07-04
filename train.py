# train.py — automatically downloads dataset if missing

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pickle
import os
import urllib.request

# ── Auto-download dataset if not found ────────────────────
CSV_FILE = "crop_data.csv"

if not os.path.exists(CSV_FILE):
    print("crop_data.csv not found. Downloading...")
    url = "https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv"
    urllib.request.urlretrieve(url, CSV_FILE)
    print("Downloaded successfully!")
else:
    print("crop_data.csv found.")

# ── Load dataset ───────────────────────────────────────────
data = pd.read_csv(CSV_FILE)
print("Dataset loaded. Shape:", data.shape)
print("Columns:", data.columns.tolist())
print("Crops:", data['label'].unique().tolist())

# ── Fix column name if needed ──────────────────────────────
# Some versions use 'ph' others use 'pH' — normalize it
data.columns = [c.strip().lower() for c in data.columns]
data.rename(columns={'ph': 'ph'}, inplace=True)
print("Cleaned columns:", data.columns.tolist())

# ── Features and label ─────────────────────────────────────
X = data.drop('label', axis=1)
y = data['label']

# ── Encode labels ──────────────────────────────────────────
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ── Train/test split ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ── Train model ────────────────────────────────────────────
print("\nTraining Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc * 100:.2f}%")

# ── Save model and encoder ─────────────────────────────────
with open("crop_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("\nSaved: crop_model.pkl")
print("Saved: label_encoder.pkl")
print("\nDone! Now run predict.py or flask_api.py")