"""
app.py -- Flask Web Application
Credit Card Approval Prediction System
"""
from flask import Flask, render_template, request
import joblib
import json
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# ---- Load trained artifacts ----
model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
encoders = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))
feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))

with open(os.path.join(MODEL_DIR, 'model_results.json')) as f:
    model_results = json.load(f)

with open(os.path.join(MODEL_DIR, 'categorical_options.json')) as f:
    categorical_options = json.load(f)

CATEGORICAL_COLS = ['Gender', 'Own_Car', 'Own_Realty', 'Income_Type',
                     'Education_Type', 'Family_Status', 'Housing_Type', 'Occupation_Type']


@app.route('/')
def home():
    """Home Page Introduction"""
    return render_template(
        'index.html',
        options=categorical_options,
        best_model=model_results['best_model'],
        accuracies=model_results['accuracies'],
    )


@app.route('/predict', methods=['POST'])
def predict():
    """Credit Card Approval Prediction Interface - handles form submission and returns result"""
    form = request.form

    try:
        raw = {
            'Gender': form['gender'],
            'Own_Car': form['own_car'],
            'Own_Realty': form['own_realty'],
            'Income_Type': form['income_type'],
            'Education_Type': form['education_type'],
            'Family_Status': form['family_status'],
            'Housing_Type': form['housing_type'],
            'Occupation_Type': form['occupation_type'],
            'Children_Count': int(form['children_count']),
            'Annual_Income': float(form['annual_income']),
            'Age_Years': int(form['age_years']),
            'Employment_Years': float(form['employment_years']),
            'Family_Members': int(form['family_members']),
            'Flag_Work_Phone': int(form['flag_work_phone']),
            'Flag_Email': int(form['flag_email']),
            'Existing_Loan_Balance': float(form['existing_loan_balance']),
            'Credit_Inquiries': int(form['credit_inquiries']),
        }
    except (KeyError, ValueError) as e:
        return render_template('index.html', options=categorical_options,
                                best_model=model_results['best_model'],
                                accuracies=model_results['accuracies'],
                                error=f"Invalid input: please check every field. ({e})")

    # Encode categorical fields using the SAME encoders fit during training
    encoded_row = []
    for col in CATEGORICAL_COLS:
        le = encoders[col]
        try:
            encoded_row.append(le.transform([raw[col]])[0])
        except ValueError:
            # Unseen category fallback -> use the most frequent class index
            encoded_row.append(0)

    numeric_values = [
        raw['Children_Count'], raw['Annual_Income'], raw['Age_Years'],
        raw['Employment_Years'], raw['Family_Members'], raw['Flag_Work_Phone'],
        raw['Flag_Email'], raw['Existing_Loan_Balance'], raw['Credit_Inquiries']
    ]

    features = np.array(encoded_row + numeric_values).reshape(1, -1)
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    try:
        proba = model.predict_proba(features_scaled)[0][int(prediction)]
    except AttributeError:
        proba = None

    result = {
        'decision': 'APPROVED' if prediction == 1 else 'REJECTED',
        'is_approved': bool(prediction == 1),
        'confidence': f"{proba * 100:.1f}%" if proba is not None else 'N/A',
        'applicant': raw,
    }

    return render_template(
        'result.html',
        result=result,
        best_model=model_results['best_model'],
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
