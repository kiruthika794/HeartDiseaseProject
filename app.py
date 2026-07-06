from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("heart_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = [float(x) for x in request.form.values()]
        final_input = np.array([data])

        prediction = model.predict(final_input)
        probability = model.predict_proba(final_input)[0][1]
        risk_percent = round(probability * 100, 2)

        if prediction[0] == 1:
            result = f"⚠️ Heart Disease Detected (Risk: {risk_percent}%)"
        else:
            result = f"✅ No Heart Disease (Risk: {risk_percent}%)"

        return render_template("index.html", prediction_text=result)

    except:
        return render_template("index.html", prediction_text="Error in input!")

if __name__ == "__main__":
    app.run(debug=True)