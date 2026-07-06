import joblib
import numpy as np

# Load trained model
model = joblib.load("heart_model.pkl")

print("Heart Disease Prediction System")

# Take user input
age = int(input("Age: "))
sex = int(input("Sex (0 = Female, 1 = Male): "))
cp = int(input("Chest Pain Type (0-3): "))
trestbps = int(input("Resting BP: "))
chol = int(input("Cholesterol: "))
fbs = int(input("Fasting Blood Sugar (0/1): "))
restecg = int(input("ECG (0-2): "))
thalach = int(input("Max Heart Rate: "))
exang = int(input("Exercise Angina (0/1): "))
oldpeak = float(input("Oldpeak: "))
slope = int(input("Slope (0-2): "))
ca = int(input("Major Vessels (0-3): "))
thal = int(input("Thal (1-3): "))

# Convert to model input
input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                        restecg, thalach, exang, oldpeak,
                        slope, ca, thal]])

# Predict
prediction = model.predict(input_data)

if prediction[0] == 1:
    print("\n⚠️ Result: Heart Disease Detected")
else:
    print("\n✅ Result: No Heart Disease")