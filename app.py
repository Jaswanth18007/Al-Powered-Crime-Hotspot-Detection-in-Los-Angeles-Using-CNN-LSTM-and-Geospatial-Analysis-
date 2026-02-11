import os
import json
from typing import Dict

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, redirect, url_for
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
import h3

class CNN_LSTM_Model(nn.Module):
    def __init__(self):
        super().__init__()

        # CNN with 64 output channels
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # (B, 64, 1, 1)
        )

        # LSTM with 128 hidden units
        self.lstm = nn.LSTM(input_size=1, hidden_size=128, batch_first=True)

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(128 + 64, 64),  # 128 from LSTM, 64 from CNN
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, seq, img_tensor):  # img_tensor must be (B, 3, 64, 64)
        seq = seq.unsqueeze(-1)  # (B, 12, 1)
        lstm_out, _ = self.lstm(seq)
        lstm_feat = lstm_out[:, -1, :]  # (B, 128)

        cnn_feat = self.cnn(img_tensor).squeeze(-1).squeeze(-1)  # (B, 64)

        combined = torch.cat((lstm_feat, cnn_feat), dim=1)  # (B, 192)
        return self.fc(combined)



# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = "best_hybrid_model.pt"
#MODEL_PATH = "cnn_lstm_model.pt"

NPZ_PATH = "cnn_lstm_data.npz"
IMG_DIR = "street_view_images"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Risk mapping used during training
IDX2LABEL = {0: "Low", 1: "Medium", 2: "High"}
COLOR_MAP = {"Low": "#33cc33", "Medium": "#ffcc00", "High": "#ff3333"}

# -----------------------------
# Helper Functions
# -----------------------------

@torch.no_grad()
def extract_img_features(resnet, img_path: str, transform: T.Compose) -> torch.Tensor:
    """Return a (1, 2048) tensor of global image features."""
    img = Image.open(img_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(DEVICE)  # (1, 3, 224, 224)
    feats = resnet(img_t)  # (1, 2048)
    return feats.cpu()

# -----------------------------
# Data & Model Loading (once at startup)
# -----------------------------

print("[INFO] Loading model and data ...")

# Load sequence & auxiliary data
npz = np.load(NPZ_PATH, allow_pickle=True)
X_seq = npz["X_seq"]  # shape: (N, 12)
h3_hexes = npz["h3_hexes"]  # shape: (N, ) strings
common_crime_arr = npz.get("common_crime", None)  # Optional

# Build look-up tables for quick access
SEQ_LOOKUP: Dict[str, np.ndarray] = {hex_id: X_seq[i] for i, hex_id in enumerate(h3_hexes)}
CRIME_LOOKUP: Dict[str, str] = {}
if common_crime_arr is not None:
    CRIME_LOOKUP = {hex_id: common_crime_arr[i] for i, hex_id in enumerate(h3_hexes)}

# Image feature extractor (pre-trained ResNet-50 without fc layer)
resnet_backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
resnet_backbone.fc = nn.Identity()  # output: (B, 2048)
resnet_backbone.eval().to(DEVICE)

img_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Hybrid model
model = CNN_LSTM_Model().to(DEVICE)
state = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state)
model.eval()

print("[INFO] Model and data loaded successfully ")

# -----------------------------
# Flask Application
# -----------------------------

app = Flask(__name__)
# Helper: Image preprocessing for CNN
def preprocess_image(img_path):
    img = Image.open(img_path).convert("RGB")
    tf = T.Compose([
        T.Resize((64, 64)),
        T.ToTensor()
    ])
    return tf(img).unsqueeze(0).to(DEVICE)  # (1, 3, 64, 64)

# Flask route
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    lat = data.get("lat")
    lon = data.get("lon")

    if lat is None or lon is None:
        return jsonify({"error": "lat and lon are required"}), 400

    # Convert to H3 hex (level 8)
    hex_id = h3.latlng_to_cell(lat, lon, 8)

    # Fetch sequence data
    seq_vec = SEQ_LOOKUP.get(hex_id)
    if seq_vec is None:
        return jsonify({"error": "Location outside coverage area."}), 404

    # Fetch image
    img_path = os.path.join(IMG_DIR, f"{hex_id}.jpg")
    if not os.path.exists(img_path):
        return jsonify({"error": "No image available for this location."}), 404

    # Prepare tensors
    seq_tensor = torch.tensor(seq_vec, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # (1, 12)
    img_tensor = preprocess_image(img_path)  # (1, 3, 64, 64)

    # Forward pass
    with torch.no_grad():
        logits = model(seq_tensor, img_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_idx].item())

    risk_level = IDX2LABEL[pred_idx]
    common_crime = CRIME_LOOKUP.get(hex_id, "Unknown")

    response = {
        "risk_level": risk_level,
        "common_crime": common_crime,
        "confidence": round(confidence, 2)
    }
    return jsonify(response)



@app.route("/map")
def serve_map():
    return send_from_directory('.', 'map.html')

@app.route("/")
def index():
    """Default route – serve the map page (or redirect to it)."""
    # If you prefer a redirect, replace the next line with:
    # return redirect(url_for('serve_map'))
    return send_from_directory('.', 'map.html')


if __name__ == "__main__":
    # If map.html doesn't exist, remind the user
    if not os.path.exists("map.html"):
        print("[WARNING] map.html not found in current directory. Generate it or open the provided template.")
    app.run(host="0.0.0.0", port=5000, debug=False)
