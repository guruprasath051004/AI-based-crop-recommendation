# step4_predict.py

import numpy as np
import pickle
from market_prices import CROP_PRICES

# ── Load model and encoder ─────────────────────────────────
with open("crop_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)


def recommend_crop(N, P, K, temperature, humidity, ph, rainfall, top_n=3):
    """
    Predicts the best crop and most profitable crop
    given soil and weather conditions.

    Parameters:
        N           : Nitrogen content in soil
        P           : Phosphorus content
        K           : Potassium content
        temperature : Avg temperature in °C
        humidity    : Relative humidity in %
        ph          : Soil pH value
        rainfall    : Annual rainfall in mm
        top_n       : Number of top crops to consider for profit

    Returns:
        dict with best_crop, profitable_crop, top_n_crops
    """
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

    # Get probabilities for all crops
    probs = model.predict_proba(input_data)[0]

    # Get indices of top N crops (highest probability)
    top_indices = np.argsort(probs)[::-1][:top_n]

    # Map indices back to crop names
    top_crops = []
    for idx in top_indices:
        crop_name = le.classes_[idx]
        confidence = round(probs[idx] * 100, 2)
        price = CROP_PRICES.get(crop_name, 0)
        top_crops.append({
            "crop":       crop_name,
            "confidence": confidence,
            "price_per_kg": price
        })

    # Best by confidence (model's top pick)
    best_crop = top_crops[0]["crop"]

    # Most profitable from top N
    profitable_crop = max(
        top_crops,
        key=lambda x: x["price_per_kg"]
    )["crop"]

    return {
        "best_crop":       best_crop,
        "profitable_crop": profitable_crop,
        "top_crops":       top_crops
    }


# ── Test with a sample input ───────────────────────────────
if __name__ == "__main__":
    result = recommend_crop(
        N=90, P=40, K=40,
        temperature=25,
        humidity=80,
        ph=6.5,
        rainfall=200
    )

    print("=" * 45)
    print("  AI CROP RECOMMENDATION SYSTEM")
    print("=" * 45)
    print(f"  Best Suitable Crop : {result['best_crop'].upper()}")
    print(f"  Most Profitable    : {result['profitable_crop'].upper()}")
    print("-" * 45)
    print("  Top 3 Recommended Crops:")
    for i, c in enumerate(result["top_crops"], 1):
        print(f"  {i}. {c['crop']:<15} "
              f"Confidence: {c['confidence']:5.1f}%   "
              f"Price: ₹{c['price_per_kg']}/kg")
    print("=" * 45)