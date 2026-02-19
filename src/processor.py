import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def clean_and_encode(df):
    """
    Station 3: The Transformer.
    Updated to match the official UCI column names.
    """
    # 1. Fill holes (In this version, 'savings' and 'status' are the key columns)
    # If there are nulls, we fill them. 
    df = df.fillna('unknown')
    
    # 2. Identify text columns (Categorical)
    text_cols = df.select_dtypes(include=['object']).columns
    
    # 3. Label Encoding: Turning text into numbers
    le = LabelEncoder()
    for col in text_cols:
        df[col] = le.fit_transform(df[col])
        
    print("🚀 Station 3 Complete: All data is now numeric.")
    return df

if __name__ == "__main__":
    raw_data_path = os.path.join('data', 'german_credit_data.csv')
    df = pd.read_csv(raw_data_path)
    processed_df = clean_and_encode(df)
    print(processed_df.head())