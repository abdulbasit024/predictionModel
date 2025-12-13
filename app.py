from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load model
with open("trainedModel.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    # Convert to DataFrame with correct column order
    df = pd.DataFrame([{
        'ID': data['ID'],
        'Gender': data['Gender'],
        'Study_Hours': data['Study_Hours'],
        'Attendance': data['Attendance'],
        'Past_Exam_Scores': data['Past_Exam_Scores'],
        'Internet_Access_at_Home': data['Internet_Access_at_Home'],
        'Extracurricular_Activities': data['Extracurricular_Activities'],
        'Final_Exam_Score': data['Final_Exam_Score']
    }])

    # Scale data
    df_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(df_scaled)[0]

    message = "Congrats! You are Pass" if prediction == 1 else "Sorry! You are Fail"

    return jsonify({
        "message": message
    })

    # return jsonify({
    #     "prediction": float(prediction)
    # })

if __name__ == '__main__':
    app.run(debug=True)
