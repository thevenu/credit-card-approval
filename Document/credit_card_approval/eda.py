"""
eda.py -- Exploratory Data Analysis
Generates count plots & distribution plots as described in the project instructions.
"""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EDA_DIR = os.path.join(BASE_DIR, 'static', 'eda')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'credit_card_approval.csv')

os.makedirs(EDA_DIR, exist_ok=True)
sns.set_style('whitegrid')

df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())

# ---- Count plots ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.countplot(data=df, x='Gender', ax=axes[0, 0], palette='viridis')
axes[0, 0].set_title('Applicant Count by Gender')

sns.countplot(data=df, x='Income_Type', ax=axes[0, 1], palette='viridis')
axes[0, 1].set_title('Applicant Count by Income Type')
axes[0, 1].tick_params(axis='x', rotation=30)

sns.countplot(data=df, x='Education_Type', ax=axes[1, 0], palette='viridis')
axes[1, 0].set_title('Applicant Count by Education Type')
axes[1, 0].tick_params(axis='x', rotation=30)

sns.countplot(data=df, x='Payment_Status', ax=axes[1, 1],
              order=sorted(df['Payment_Status'].unique()), palette='rocket')
axes[1, 1].set_title('Applicant Count by Payment Status')

plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, 'count_plots.png'), dpi=120)
plt.close()

# ---- Distribution plots ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.histplot(df['Annual_Income'].dropna(), kde=True, ax=axes[0, 0], color='steelblue')
axes[0, 0].set_title('Annual Income Distribution')

sns.histplot(df['Age_Years'], kde=True, ax=axes[0, 1], color='seagreen')
axes[0, 1].set_title('Applicant Age Distribution')

sns.histplot(df['Employment_Years'].dropna(), kde=True, ax=axes[1, 0], color='indianred')
axes[1, 0].set_title('Employment Duration Distribution (Years)')

sns.histplot(df['Existing_Loan_Balance'], kde=True, ax=axes[1, 1], color='goldenrod')
axes[1, 1].set_title('Existing Loan Balance Distribution')

plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, 'distribution_plots.png'), dpi=120)
plt.close()

print("\nEDA plots saved to static/eda/")
