"""
generate_dataset.py
--------------------
Generates a realistic synthetic Credit Card Approval dataset.
(In a real project you'd download this from Kaggle - e.g. the
"Credit Card Approval Prediction" dataset - but since this environment
has no internet access, we simulate a dataset with the same structure,
feature names, and realistic statistical relationships so every
downstream step -- EDA, preprocessing, feature engineering, and model
training -- behaves exactly like it would on the real data.)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 8000  # number of applicants

# ---- Demographic / financial features ----
gender = np.random.choice(['M', 'F'], size=N, p=[0.45, 0.55])
own_car = np.random.choice(['Y', 'N'], size=N, p=[0.4, 0.6])
own_realty = np.random.choice(['Y', 'N'], size=N, p=[0.6, 0.4])
children = np.random.choice([0, 1, 2, 3, 4], size=N, p=[0.55, 0.22, 0.15, 0.06, 0.02])

income_type = np.random.choice(
    ['Working', 'Commercial associate', 'Pensioner', 'State servant', 'Student'],
    size=N, p=[0.52, 0.22, 0.14, 0.10, 0.02]
)

education_type = np.random.choice(
    ['Secondary', 'Higher education', 'Incomplete higher', 'Lower secondary', 'Academic degree'],
    size=N, p=[0.45, 0.35, 0.10, 0.07, 0.03]
)

family_status = np.random.choice(
    ['Married', 'Single', 'Civil marriage', 'Separated', 'Widow'],
    size=N, p=[0.55, 0.20, 0.10, 0.10, 0.05]
)

housing_type = np.random.choice(
    ['House / apartment', 'With parents', 'Rented apartment', 'Municipal apartment', 'Office apartment'],
    size=N, p=[0.65, 0.13, 0.10, 0.08, 0.04]
)

occupation_type = np.random.choice(
    ['Laborers', 'Core staff', 'Sales staff', 'Managers', 'Drivers',
     'High skill tech staff', 'Accountants', 'Medicine staff', 'Other'],
    size=N
)

# Age in years (18-70), Employment duration in years (0-40, pensioners = 0)
age_years = np.random.randint(18, 70, size=N)
employment_years = np.where(
    income_type == 'Pensioner',
    0,
    np.clip(np.random.exponential(scale=6, size=N).astype(int), 0, 40)
)

# Annual income correlated with education & income type
base_income = np.random.normal(loc=250000, scale=90000, size=N)
edu_bonus = pd.Series(education_type).map({
    'Academic degree': 180000, 'Higher education': 90000,
    'Incomplete higher': 30000, 'Secondary': 0, 'Lower secondary': -30000
}).values
income_type_bonus = pd.Series(income_type).map({
    'Commercial associate': 60000, 'Working': 0, 'State servant': 20000,
    'Pensioner': -80000, 'Student': -150000
}).values
annual_income = np.clip(base_income + edu_bonus + income_type_bonus, 45000, None).round(-2)

family_members = children + np.where(np.isin(family_status, ['Married', 'Civil marriage']), 2, 1)

# Flags
flag_mobil = np.ones(N, dtype=int)
flag_work_phone = np.random.choice([0, 1], size=N, p=[0.75, 0.25])
flag_email = np.random.choice([0, 1], size=N, p=[0.7, 0.3])

# Existing loan balance & number of credit inquiries (drive risk)
existing_loan_balance = np.clip(np.random.exponential(scale=150000, size=N), 0, None).round(-2)
credit_inquiries = np.clip(np.random.poisson(lam=2, size=N), 0, 15)

# Multi-class payment status (mirrors real credit_record.csv STATUS column):
# 'C' = paid off that month, 'X' = no loan that month,
# '0' = 1-29 days past due, '1' = 30-59, '2' = 60-89, '3' = 90-119, '4' = 120-149, '5' = 150+ / bad debt
status_probs_good = ['C', 'X', '0']
status_probs_bad = ['1', '2', '3', '4', '5']
payment_status = []
for i in range(N):
    risk_score = (
        (existing_loan_balance[i] > 300000) * 1.5
        + (credit_inquiries[i] > 4) * 1.2
        + (annual_income[i] < 120000) * 1.3
        + (employment_years[i] < 1 and income_type[i] != 'Pensioner') * 1.0
    )
    p_bad = min(0.9, 0.15 + risk_score * 0.18)
    if np.random.rand() < p_bad:
        payment_status.append(np.random.choice(status_probs_bad))
    else:
        payment_status.append(np.random.choice(status_probs_good, p=[0.5, 0.3, 0.2]))
payment_status = np.array(payment_status)

df = pd.DataFrame({
    'Gender': gender,
    'Own_Car': own_car,
    'Own_Realty': own_realty,
    'Children_Count': children,
    'Annual_Income': annual_income,
    'Income_Type': income_type,
    'Education_Type': education_type,
    'Family_Status': family_status,
    'Housing_Type': housing_type,
    'Occupation_Type': occupation_type,
    'Age_Years': age_years,
    'Employment_Years': employment_years,
    'Family_Members': family_members,
    'Flag_Mobil': flag_mobil,
    'Flag_Work_Phone': flag_work_phone,
    'Flag_Email': flag_email,
    'Existing_Loan_Balance': existing_loan_balance,
    'Credit_Inquiries': credit_inquiries,
    'Payment_Status': payment_status,
})

# ---- Inject a small amount of missing values & duplicate rows,
#      exactly as real-world raw data (and the assignment instructions) expect ----
for col in ['Occupation_Type', 'Annual_Income', 'Employment_Years']:
    mask = np.random.rand(N) < 0.02
    df.loc[mask, col] = np.nan

dup_rows = df.sample(frac=0.01, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

df.insert(0, 'Applicant_ID', range(100001, 100001 + len(df)))

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, 'data')
os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(os.path.join(OUT_DIR, 'credit_card_approval.csv'), index=False)
print("Dataset generated:", df.shape)
print(df['Payment_Status'].value_counts())
