"""
train_model.py
----------------
Data preprocessing, feature engineering, model training (Logistic Regression,
Decision Tree, Random Forest, XGBoost), evaluation, and saving the best model
for the Flask app.
"""
import pandas as pd
import numpy as np
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    # xgboost isn't installable in this sandbox (no internet access).
    # On your own machine, `pip install xgboost` and this branch won't run --
    # the real XGBClassifier will be used automatically instead.
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
    HAS_XGBOOST = False

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'credit_card_approval.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset: {df.shape}")

# ============================================================
# 2. Data Preprocessing & Feature Engineering
# ============================================================

# --- Remove duplicate records ---
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# --- Handle missing values ---
df['Annual_Income'] = df['Annual_Income'].fillna(df['Annual_Income'].median())
df['Employment_Years'] = df['Employment_Years'].fillna(df['Employment_Years'].median())
df['Occupation_Type'] = df['Occupation_Type'].fillna(df['Occupation_Type'].mode()[0])

# --- Convert multi-class payment status into binary target ---
# 'C' (paid off), 'X' (no loan that month), '0' (1-29 days past due) => GOOD applicant => Approved (1)
# '1'-'5' (30+ days past due / bad debt)                             => HIGH RISK      => Rejected (0)
GOOD_STATUSES = {'C', 'X', '0'}
df['Approved'] = df['Payment_Status'].apply(lambda x: 1 if x in GOOD_STATUSES else 0)

print("\nTarget distribution (1=Approved, 0=Rejected):")
print(df['Approved'].value_counts())

# --- Encode categorical variables into numerical format ---
categorical_cols = ['Gender', 'Own_Car', 'Own_Realty', 'Income_Type',
                    'Education_Type', 'Family_Status', 'Housing_Type', 'Occupation_Type']

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])
    encoders[col] = le

feature_cols = [c + '_enc' for c in categorical_cols] + [
    'Children_Count', 'Annual_Income', 'Age_Years', 'Employment_Years',
    'Family_Members', 'Flag_Work_Phone', 'Flag_Email',
    'Existing_Loan_Balance', 'Credit_Inquiries'
]

X = df[feature_cols]
y = df['Approved']

# --- Scale numerical features ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ============================================================
# 3. Machine Learning Model Building
# ============================================================
pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

xgb_kwargs = dict(n_estimators=250, max_depth=5, learning_rate=0.1, random_state=42)
if HAS_XGBOOST:
    xgb_kwargs['scale_pos_weight'] = pos_weight

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=250, max_depth=10, class_weight='balanced', random_state=42),
    'XGBoost': XGBClassifier(**xgb_kwargs),
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds).tolist()
    report = classification_report(y_test, preds, output_dict=True)

    results[name] = {'accuracy': acc, 'confusion_matrix': cm, 'report': report}
    trained_models[name] = model

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", np.array(cm))
    print(classification_report(y_test, preds))

# ============================================================
# 4. Select and save the best-performing model
# ============================================================
best_name = max(results, key=lambda n: results[n]['accuracy'])
best_model = trained_models[best_name]
print(f"\nBest performing model: {best_name} (accuracy={results[best_name]['accuracy']:.4f})")

joblib.dump(best_model, f'{MODEL_DIR}/best_model.pkl')
joblib.dump(scaler, f'{MODEL_DIR}/scaler.pkl')
joblib.dump(encoders, f'{MODEL_DIR}/encoders.pkl')
joblib.dump(feature_cols, f'{MODEL_DIR}/feature_cols.pkl')

with open(f'{MODEL_DIR}/model_results.json', 'w') as f:
    json.dump({
        'best_model': best_name,
        'accuracies': {k: v['accuracy'] for k, v in results.items()},
        'xgboost_native_used': HAS_XGBOOST,
    }, f, indent=2)

with open(f'{MODEL_DIR}/categorical_options.json', 'w') as f:
    options = {col: sorted(df[col].unique().tolist()) for col in categorical_cols}
    json.dump(options, f, indent=2)

print("\nModel, scaler, encoders and feature list saved to /models")
print("\nAll model accuracies:")
for k, v in results.items():
    print(f"  {k}: {v['accuracy']:.4f}")
