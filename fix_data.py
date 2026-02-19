import pandas as pd
import os

# This is the raw UCI version which definitely has the target column
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
columns = [
    'status', 'duration', 'credit_history', 'purpose', 'amount', 
    'savings', 'employment_duration', 'installment_rate', 'personal_status_sex', 
    'other_debtors', 'present_residence', 'property', 'age', 
    'other_installment_plans', 'housing', 'number_credits', 
    'job', 'people_liable', 'telephone', 'foreign_worker', 'Risk'
]

df = pd.read_csv(url, sep=' ', names=columns)
# Standardize Risk: 1 is Good, 2 is Bad -> Change to 0 and 1
df['Risk'] = df['Risk'].replace({1: 0, 2: 1})

os.makedirs('data', exist_ok=True)
df.to_csv('data/german_credit_data.csv', index=False)
print("✅ FIXED: New dataset with 'Risk' column saved to data/german_credit_data.csv")