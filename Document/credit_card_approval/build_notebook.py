import json

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}

cells = []

cells.append(md("# Credit Card Approval Prediction System\n"
                 "Hands-on ML project: predict whether a credit card application will be "
                 "approved or rejected, using Python, Flask, Machine Learning, Data "
                 "Visualization, and IBM Cloud technologies.\n"))

cells.append(md("## 1. Environment Setup & Package Installation"))
cells.append(code(
"import numpy as np\n"
"import pandas as pd\n"
"import matplotlib.pyplot as plt\n"
"import seaborn as sns\n"
"from sklearn.model_selection import train_test_split\n"
"from sklearn.preprocessing import LabelEncoder, StandardScaler\n"
"from sklearn.linear_model import LogisticRegression\n"
"from sklearn.tree import DecisionTreeClassifier\n"
"from sklearn.ensemble import RandomForestClassifier\n"
"from sklearn.metrics import accuracy_score, confusion_matrix, classification_report\n"
"try:\n"
"    from xgboost import XGBClassifier\n"
"except ImportError:\n"
"    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier\n"
"\n"
"sns.set_style('whitegrid')\n"
"%matplotlib inline"
))

cells.append(md("## 2. Dataset Collection & Understanding"))
cells.append(code(
"df = pd.read_csv('data/credit_card_approval.csv')\n"
"print(df.shape)\n"
"df.head()"
))
cells.append(code("df.info()"))
cells.append(code("df.describe()"))

cells.append(md("## 3. Data Visualization & Analysis (EDA)"))
cells.append(code(
"fig, axes = plt.subplots(2, 2, figsize=(14, 10))\n"
"sns.countplot(data=df, x='Gender', ax=axes[0,0])\n"
"sns.countplot(data=df, x='Income_Type', ax=axes[0,1]); axes[0,1].tick_params(axis='x', rotation=30)\n"
"sns.countplot(data=df, x='Education_Type', ax=axes[1,0]); axes[1,0].tick_params(axis='x', rotation=30)\n"
"sns.countplot(data=df, x='Payment_Status', ax=axes[1,1], order=sorted(df['Payment_Status'].unique()))\n"
"plt.tight_layout(); plt.show()"
))
cells.append(code(
"fig, axes = plt.subplots(2, 2, figsize=(14, 10))\n"
"sns.histplot(df['Annual_Income'].dropna(), kde=True, ax=axes[0,0])\n"
"sns.histplot(df['Age_Years'], kde=True, ax=axes[0,1])\n"
"sns.histplot(df['Employment_Years'].dropna(), kde=True, ax=axes[1,0])\n"
"sns.histplot(df['Existing_Loan_Balance'], kde=True, ax=axes[1,1])\n"
"plt.tight_layout(); plt.show()"
))

cells.append(md("## 4. Data Preprocessing & Feature Engineering"))
cells.append(code(
"# Duplicates\n"
"print('Duplicates:', df.duplicated().sum())\n"
"df = df.drop_duplicates()\n"
"\n"
"# Missing values\n"
"print(df.isnull().sum()[df.isnull().sum() > 0])\n"
"df['Annual_Income'] = df['Annual_Income'].fillna(df['Annual_Income'].median())\n"
"df['Employment_Years'] = df['Employment_Years'].fillna(df['Employment_Years'].median())\n"
"df['Occupation_Type'] = df['Occupation_Type'].fillna(df['Occupation_Type'].mode()[0])"
))
cells.append(code(
"# Convert multi-class payment status into binary approval label\n"
"GOOD_STATUSES = {'C', 'X', '0'}\n"
"df['Approved'] = df['Payment_Status'].apply(lambda x: 1 if x in GOOD_STATUSES else 0)\n"
"df['Approved'].value_counts()"
))
cells.append(code(
"categorical_cols = ['Gender','Own_Car','Own_Realty','Income_Type','Education_Type',\n"
"                    'Family_Status','Housing_Type','Occupation_Type']\n"
"encoders = {}\n"
"for col in categorical_cols:\n"
"    le = LabelEncoder()\n"
"    df[col + '_enc'] = le.fit_transform(df[col])\n"
"    encoders[col] = le\n"
"\n"
"feature_cols = [c + '_enc' for c in categorical_cols] + [\n"
"    'Children_Count','Annual_Income','Age_Years','Employment_Years','Family_Members',\n"
"    'Flag_Work_Phone','Flag_Email','Existing_Loan_Balance','Credit_Inquiries']\n"
"\n"
"X = df[feature_cols]\n"
"y = df['Approved']\n"
"\n"
"scaler = StandardScaler()\n"
"X_scaled = scaler.fit_transform(X)\n"
"X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)"
))

cells.append(md("## 5. Machine Learning Model Building"))
cells.append(code(
"pos_weight = (y_train == 0).sum() / (y_train == 1).sum()\n"
"\n"
"models = {\n"
"    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),\n"
"    'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),\n"
"    'Random Forest': RandomForestClassifier(n_estimators=250, max_depth=10, class_weight='balanced', random_state=42),\n"
"    'XGBoost': XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.1, random_state=42),\n"
"}\n"
"\n"
"results = {}\n"
"for name, model in models.items():\n"
"    model.fit(X_train, y_train)\n"
"    preds = model.predict(X_test)\n"
"    acc = accuracy_score(y_test, preds)\n"
"    results[name] = acc\n"
"    print(f'--- {name} ---')\n"
"    print('Accuracy:', round(acc, 4))\n"
"    print(confusion_matrix(y_test, preds))\n"
"    print(classification_report(y_test, preds))\n"
"    print()"
))
cells.append(code(
"best_name = max(results, key=results.get)\n"
"print('Best model:', best_name, '-> accuracy', results[best_name])"
))

cells.append(md("## 6. Save Best Model for the Flask App"))
cells.append(code(
"import joblib\n"
"best_model = models[best_name]\n"
"joblib.dump(best_model, 'models/best_model.pkl')\n"
"joblib.dump(scaler, 'models/scaler.pkl')\n"
"joblib.dump(encoders, 'models/encoders.pkl')\n"
"joblib.dump(feature_cols, 'models/feature_cols.pkl')\n"
"print('Saved.')"
))

cells.append(md(
"## 7. Next Step: Flask Web Application\n"
"See `app.py` in this project for the Flask application that loads these saved "
"artifacts and serves the Home Page, Prediction Interface, and Result Display "
"described in the project instructions. Run it with:\n"
"```bash\n"
"python app.py\n"
"```\n"
"Then open http://127.0.0.1:5000 in your browser.\n"
"\n"
"### IBM Watson Machine Learning Deployment (optional)\n"
"To deploy this model to IBM Cloud instead of / in addition to the local Flask app:\n"
"1. Create a Watson Machine Learning service instance on IBM Cloud.\n"
"2. Use the `ibm-watson-machine-learning` Python SDK to authenticate with your API key.\n"
"3. Store the trained model (`best_model.pkl`) as a WML deployable asset and create an online deployment.\n"
"4. Call the deployment's scoring endpoint from `app.py` instead of loading the local pickle, "
"if you want cloud-hosted real-time inference."
))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, 'notebooks'), exist_ok=True)
with open(os.path.join(BASE_DIR, 'notebooks', 'credit_card_approval_analysis.ipynb'), 'w') as f:
    json.dump(nb, f, indent=1)

print("Notebook written.")
