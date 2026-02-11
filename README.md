# Al-Powered-Crime-Hotspot-Detection-in-Los-Angeles-Using-CNN-LSTM-and-Geospatial-Analysis-

**Overview**
This project presents an AI-driven crime risk prediction system for the city of Los Angeles, combining deep learning, geospatial encoding, and urban imagery.
A hybrid CNN–LSTM model is used to forecast monthly crime risk levels (Low, Medium, High) at a fine-grained spatial resolution using H3 hexagonal grids.

The system integrates:

Historical LAPD crime data (temporal patterns)
Google Street View imagery (spatial/environmental context)
Deep learning inference
Interactive crime risk visualization via a web map

This work was developed as part of an MSc Research Project in Data Analytics at the National College of Ireland.

**Dataset Information**
Primary Crime Dataset
Name: Crime Data from 2020 to Present
Source: Los Angeles Police Department (LAPD)
Website: Los Angeles Open Data Portal
Dataset Link:
**https://data.lacity.org/Public-Safety/Crime-Data-from-2020-to-Present/2nrs-mtv8**

**Dataset Description**

The dataset contains publicly reported crime incidents across the city of Los Angeles from January 2020 onwards. Each record includes:
Date and time of occurrence
Crime type and description
Geographic coordinates (latitude & longitude)
Reporting district and area
Victim-related attributes (used only in aggregated form)

**For this project:**

Data was cleaned, filtered, and aggregated monthly
All crime events were mapped to H3 hexagonal grids (resolution 8)
Individual-level identifiers were not used, ensuring privacy compliance

**Street-Level Imagery Dataset**

Source: Google Street View
Access Method: Google Maps Static Street View API
Website: https://developers.google.com/maps/documentation/streetview

**Imagery Usage**

Street View images were collected at the centroid of each H3 hexagon
Images were resized to 64×64 RGB format
Used exclusively to extract environmental and spatial context
No personal data or identifiable individuals were stored or analyzed

**Data Ethics & Licensing**

LAPD crime data is open-access public data
Google Street View imagery usage complies with Google Maps Platform terms
All data is used strictly for academic research and non-commercial purposes
Results represent risk estimation, not crime certainty or enforcement guidance

**Key Features**
Fine-grained spatial segmentation using H3 hexagons (resolution 8)
Hybrid CNN–LSTM deep learning architecture
CNN extracts environmental features from Street View images
LSTM models historical crime trends over time
Flask-based prediction API
Interactive Folium map for crime risk visualization
Color-coded risk zones:
Green – Low Risk
Yellow – Medium Risk
Red – High Risk

🏗️ System Architecture
LAPD Crime Data (Time Series)
            │
            ├── LSTM ──┐
            │          │
Google Street View Images
            │          ├── Feature Fusion ── Risk Classification
            ├── CNN ───┘
            │
        H3 Geospatial Encoding
            │
      Flask API + Interactive Map

**Risk Prediction Workflow**

User clicks a location on the interactive map
Latitude & longitude are converted to an H3 hex ID
Crime history sequence + Street View image are loaded

**CNN-LSTM model predicts:**

Risk Level (Low / Medium / High)
Confidence score
Common crime type (optional)
Results are visualized on the map

**Model Details**

CNN Branch (Spatial Features)
Input: 64 × 64 × 3 RGB Street View images
Convolution + ReLU + MaxPooling layers
Output: 128-dimensional spatial feature vector

LSTM Branch (Temporal Features)
Input: Monthly crime count sequences (6–12 months)
LSTM with 64 hidden units
Output: 64-dimensional temporal feature vector

Fusion & Classification
Feature concatenation
Fully connected layers
Softmax classification into 3 risk levels

**Model Performance (Summary)**
Model	Accuracy
CNN only	~32%
LSTM only	~79%
CNN-LSTM (Hybrid)	~80.5%

Hybrid model significantly outperforms standalone models
Best performance in Low and High risk zones
Medium risk remains the most challenging class

**Project Structure**
├── app.py                     # Flask backend
├── map.html                   # Interactive frontend map
├── best_hybrid_model.pt       # Trained CNN-LSTM model
├── cnn_lstm_data.npz          # Preprocessed dataset
├── street_view_images/        # Google Street View images
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation

**System Requirements**
Hardware
Minimum 16 GB RAM (32 GB recommended)
CPU with 4+ cores
GPU with CUDA support (optional, speeds up inference)

Software
OS: Windows 11 / Ubuntu 20.04+
Python: 3.9+
Python Libraries
pandas
numpy
h3
scikit-learn
matplotlib
requests
Pillow
folium
tqdm
flask
torch
torchvision

**Installation & Setup**
**1.** Clone the Repository
git clone https://github.com/your-username/crime-hotspot-detection.git
cd crime-hotspot-detection

**2.** Install Dependencies
pip install -r requirements.txt

**3️.** Ensure Required Files Exist
best_hybrid_model.pt
cnn_lstm_data.npz
street_view_images/ folder

Running the Application
python app.py


Expected console output:
[INFO] Loading model and data ...
[INFO] Model and data loaded successfully

Open your browser and navigate to:
http://localhost:5000/map

**Interactive Map Usage**

Click anywhere in Los Angeles
View predicted:
Crime risk level
Confidence score
Most common crime type
Zoom and pan to explore different neighborhoods

**Ethical Considerations**

Uses aggregated and anonymized public crime data
No personal or demographic identifiers
Acknowledges potential biases due to:
Underreporting
Historical policing patterns
Designed for decision support, not predictive policing enforcement

**Limitations**

City-specific (trained only on Los Angeles data)
Static historical data (no real-time streaming)
Medium-risk class less separable
Street View images may be temporally outdated

**License**

This project is for academic and research purposes only.
Please cite appropriately if used in publications or derivative work.
