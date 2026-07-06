print("Hello! Welcome to Heart Disease Prediction Project")

import pandas as pd

# Read dataset
df = pd.read_csv("heart.csv")

# Display first 5 rows
print(df.head())

# Show dataset shape
print("Rows and Columns:", df.shape)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
import matplotlib.pyplot as plt

importance = model.feature_importances_
features = X.columns

plt.figure(figsize=(10,5))
plt.bar(features, importance)
plt.xticks(rotation=45)
plt.title("Feature Importance (Heart Disease Prediction)")
plt.tight_layout()
plt.show()
# Sample prediction
sample = X_test.iloc[0:1]
prediction = model.predict(sample)

print("Sample Prediction:", prediction[0])
print("\nEnter Patient Details")

age = int(input("Age: "))
sex = int(input("Sex (0 = Female, 1 = Male): "))
cp = int(input("Chest Pain Type (0-3): "))
trestbps = int(input("Resting Blood Pressure: "))
chol = int(input("Cholesterol: "))
fbs = int(input("Fasting Blood Sugar >120 (0/1): "))
restecg = int(input("Resting ECG (0-2): "))
thalach = int(input("Maximum Heart Rate: "))
exang = int(input("Exercise Induced Angina (0/1): "))
oldpeak = float(input("Oldpeak: "))
slope = int(input("Slope (0-2): "))
ca = int(input("Number of Major Vessels (0-3): "))
thal = int(input("Thal (1-3): "))

patient = [[
    age, sex, cp, trestbps, chol, fbs,
    restecg, thalach, exang, oldpeak,
    slope, ca, thal
]]

prediction = model.predict(patient)

if prediction[0] == 1:
    print("\n✅ Prediction: Heart Disease Detected")
else:
    print("\n✅ Prediction: No Heart Disease")
    # Train model
model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

# Save model
import joblib

joblib.dump(model, "heart_model.pkl")
print("Model saved successfully!")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.show()