# step1_explore.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load dataset ──────────────────────────────────────────
data = pd.read_csv("crop_data.csv")

print("Shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

print("\nColumn names:", data.columns.tolist())
print("\nData types:\n", data.dtypes)
print("\nMissing values:\n", data.isnull().sum())
print("\nCrop labels:\n", data['label'].value_counts())

# ── Basic statistics ───────────────────────────────────────
print("\nStatistics:")
print(data.describe())

# ── Visualize: Distribution of each feature ───────────────
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
axes = axes.flatten()

for i, feature in enumerate(features):
    axes[i].hist(data[feature], bins=30, color='steelblue', edgecolor='white')
    axes[i].set_title(f'Distribution of {feature}')
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Count')

plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=150)
plt.show()
print("Saved: feature_distributions.png")

# ── Correlation heatmap ────────────────────────────────────
plt.figure(figsize=(9, 7))
sns.heatmap(data[features].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("Saved: correlation_heatmap.png")

# ── Boxplot: N, P, K per crop ──────────────────────────────
plt.figure(figsize=(18, 5))
for i, feat in enumerate(['N', 'P', 'K']):
    plt.subplot(1, 3, i+1)
    sns.boxplot(data=data, x='label', y=feat, palette='Set2')
    plt.xticks(rotation=90, fontsize=7)
    plt.title(f'{feat} by Crop')
plt.tight_layout()
plt.savefig("npk_by_crop.png", dpi=150)
plt.show()
print("Saved: npk_by_crop.png")