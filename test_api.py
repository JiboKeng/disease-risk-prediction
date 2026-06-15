import requests

API_URL = "http://127.0.0.1:8000/predict"

# Sample 13clinical feature
patient_data = {
    "age": 58.0,
    "trestbps": 140.0,
    "chol": 289.0,
    "thalach": 160.0,
    "oldpeak": 1.8,
    "sex": 1,
    "cp": 0,
    "fbs": 0,
    "restecg": 0,
    "exang": 1,
    "slope": 1,
    "oldpeak_ordinal": 2,
    "bp_ordinal": 3
}

print("Sending patient clinical metrics to server...")
response = requests.post(API_URL, json=patient_data)

print(f"Server response: {response.status_code}")
print("Server Prediction Output:")
print(response.json())