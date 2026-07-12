# Credit Card Approval Prediction System

An end-to-end machine learning project that predicts whether a credit card
application will be **approved** or **rejected**, using Python, Flask,
Machine Learning, Data Visualization, and (optionally) IBM Cloud technologies.

Banks receive thousands of applications a day; a lot get rejected for high
existing debt, low income, or too many credit inquiries. This project trains
a classifier on applicant financial/demographic data and serves instant
predictions through a Flask web app.

## Project structure

```
credit_card_approval/
├── data/
│   └── credit_card_approval.csv       # dataset (synthetic, see note below)
├── generate_dataset.py                # builds the dataset
├── eda.py                             # exploratory data analysis (count/dist plots)
├── train_model.py                     # preprocessing + trains all 4 models + saves best
├── notebooks/
│   └── credit_card_approval_analysis.ipynb   # step-by-step notebook version
├── models/                            # saved model, scaler, encoders (created by train_model.py)
├── app.py                             # Flask web application
├── templates/
│   ├── index.html                     # home page + prediction form
│   └── result.html                    # prediction result page
├── static/
│   ├── style.css
│   └── eda/                           # saved EDA chart images
└── requirements.txt
```

## About the dataset

This environment has no internet access, so `generate_dataset.py` produces a
**synthetic dataset** with the same structure, feature names, and realistic
statistical relationships as the classic Kaggle "Credit Card Approval
Prediction" dataset (application record + credit record, with a multi-class
`Payment_Status` column that gets converted into a binary approval label).

**To use a real dataset instead:** download the Kaggle "Credit Card Approval
Prediction" dataset (or your own bank's data with similar columns), save it as
`data/credit_card_approval.csv` with matching column names (or adjust
`train_model.py`'s `feature_cols` / `categorical_cols` to your columns), and
re-run `train_model.py`. Everything downstream — encoders, scaler, model
training, and the Flask app — works unchanged.

## Setup

```bash
cd credit_card_approval
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Run the full pipeline

```bash
python generate_dataset.py   # (skip this if you're using your own CSV)
python eda.py                # saves charts to static/eda/
python train_model.py        # trains Logistic Regression, Decision Tree,
                              # Random Forest, XGBoost -- saves the best one
python app.py                 # starts the Flask app
```

Then open **http://127.0.0.1:5000** in your browser.

Alternatively, open `notebooks/credit_card_approval_analysis.ipynb` in Jupyter
to walk through EDA, preprocessing, and model training interactively.

## About XGBoost in this sandbox

This project's code always tries `from xgboost import XGBClassifier` first.
On your own machine (with `pip install xgboost` from requirements.txt), the
real XGBoost runs. In the sandbox used to build/test this project there was no
internet access to install the `xgboost` package, so the code automatically
fell back to scikit-learn's `GradientBoostingClassifier`, which has the same
`.fit` / `.predict` / `.predict_proba` interface — purely so the pipeline
could be verified end-to-end here. You won't need to change anything; just
`pip install -r requirements.txt` and it'll use real XGBoost.

## Models & evaluation

`train_model.py` trains all four classifiers, prints accuracy, confusion
matrix, and classification report for each, then automatically saves the
best-performing model (by test accuracy) plus the fitted `StandardScaler` and
`LabelEncoder`s to `models/`, so the Flask app can load them and encode new
applicant input exactly the way training data was encoded.

## Optional: IBM Watson Machine Learning deployment

To host the model on IBM Cloud instead of (or alongside) the local Flask app:

1. Provision a Watson Machine Learning service instance on IBM Cloud.
2. `pip install ibm-watson-machine-learning` and authenticate with your API key.
3. Store `models/best_model.pkl` as a WML deployable asset and create an
   online deployment.
4. Point `app.py`'s `/predict` route at the deployment's scoring endpoint
   instead of loading the local pickle file, if you want cloud-hosted
   real-time inference.

## Notes

- This is a learning/portfolio project. Predictions are illustrative only and
  not a real lending decision.
- Feel free to swap in a real applicant dataset — the whole pipeline (EDA →
  preprocessing → training → Flask app) is built to work unchanged as long as
  column names line up.
