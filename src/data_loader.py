import pandas as pd
import os

def load_data(filename='german_credit_data.csv'):
    """Loads the German Credit Dataset from the data folder."""
    # Construct path to the data folder
    path = os.path.join('data', filename)
    
    if not os.path.exists(path):
        print(f"❌ Error: {path} not found!")
        return None
        
    df = pd.read_csv(path, index_col=0) # Kaggle version usually has an index column
    print(f"✅ Data Loaded! Shape: {df.shape}")
    return df

if __name__ == "__main__":
    df = load_data()
    if df is not None:
        print("\n--- Column Names ---")
        print(df.columns.tolist())
        print("\n--- Missing Values ---")
        print(df.isnull().sum())