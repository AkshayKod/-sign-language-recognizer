import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from src.config import cfg
from src.utils.logger import logger
from src.inference.engine import InferenceEngine

app = Flask(__name__)
CORS(app)

engine = InferenceEngine()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/status", methods=["GET"])
def status():
    """Returns server status and model readiness."""
    return jsonify({
        "status": "ready" if engine.model is not None else "model_not_loaded",
        "model_path": engine.model_path,
        "num_classes": len(engine.labels),
        "backbone": cfg.models.get("default_backbone", "EfficientNetV2B0"),
        "resolution": cfg.data.get("img_size", 256)
    })

@app.route("/predict", methods=["POST"])
def predict():
    """Processes base64 frame payload, runs hand detection & temporal prediction."""
    try:
        data = request.json
        if not data or "image" not in data:
            return jsonify({"error": "No image payload provided"}), 400

        # Decode base64 frame from client
        img_data = data["image"].split(",")[1] if "," in data["image"] else data["image"]
        img_bytes = base64.b64decode(img_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame_bgr is None:
            return jsonify({"error": "Failed to decode frame"}), 400

        res = engine.predict_frame(frame_bgr)
        return jsonify(res)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    logger.info("Starting Sign Language Alphabet Recognizer Web Server...")
    import threading
    import webbrowser
    def open_browser():
        webbrowser.open("http://127.0.0.1:5000")

    threading.Timer(1.5, open_browser).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
