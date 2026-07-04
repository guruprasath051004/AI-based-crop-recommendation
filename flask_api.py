# flask_api.py

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle

app = Flask(__name__)
CORS(app)  # ← this fixes the browser connection error

CROP_PRICES = {
    "rice": 22, "wheat": 26, "maize": 19, "cotton": 60,
    "sugarcane": 4, "coffee": 180, "jute": 38, "lentil": 55,
    "chickpea": 50, "pigeonpeas": 65, "kidneybeans": 80,
    "mothbeans": 60, "mungbean": 70, "blackgram": 72,
    "pomegranate": 120, "mango": 45, "grapes": 90,
    "watermelon": 12, "muskmelon": 15, "apple": 100,
    "orange": 40, "papaya": 18, "coconut": 25, "banana": 20
}

# Load model once at startup
with open("crop_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

print("Model loaded successfully!")


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Crop Recommendation API is running!"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        body = request.get_json()

        required = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        for field in required:
            if field not in body:
                return jsonify({"error": f"Missing field: {field}"}), 400

        input_data = np.array([[
            float(body["N"]),
            float(body["P"]),
            float(body["K"]),
            float(body["temperature"]),
            float(body["humidity"]),
            float(body["ph"]),
            float(body["rainfall"])
        ]])

        probs = model.predict_proba(input_data)[0]
        top_indices = np.argsort(probs)[::-1][:3]

        top_crops = []
        for idx in top_indices:
            name = le.classes_[idx]
            top_crops.append({
                "crop":         name,
                "confidence":   round(float(probs[idx]) * 100, 2),
                "price_per_kg": CROP_PRICES.get(name, 0)
            })

        best_crop       = top_crops[0]["crop"]
        profitable_crop = max(top_crops, key=lambda x: x["price_per_kg"])["crop"]

        return jsonify({
            "status":          "success",
            "best_crop":       best_crop,
            "profitable_crop": profitable_crop,
            "top_crops":       top_crops
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)