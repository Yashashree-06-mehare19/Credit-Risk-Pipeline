import pandas as pd
import os
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Import your own cleaning function from the other file
from processor import clean_and_encode

def train_model(df):
    """
    Station 4: Training the Brain.
    Identifies the target, splits data, trains the model, and saves it.
    """
    # 1. Identify the Target column (Handles different Kaggle versions)
    if 'Risk' in df.columns:
        target = 'Risk'
    elif 'class' in df.columns:
        target = 'class'
    else:
        print(f"❌ Error: Target column not found! Columns are: {df.columns.tolist()}")
        return None

    print(f"🎯 Target column identified as: '{target}'")
    
    # 2. Define X (Features) and y (Target)
    X = df.drop(columns=[target]) 
    y = df[target]
    
    # 3. Split: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Create & Train the Brain (Random Forest)
    print("🧠 Training the Random Forest...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate the results
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"✅ Training Complete! Model Accuracy: {accuracy:.2f}")
    print("\n--- Classification Report ---")
    print(classification_report(y_test, predictions))
    
    # 6. Save the trained model to the /models folder
    if not os.path.exists('models'): 
        os.makedirs('models')
    
    model_path = 'models/credit_risk_model.pkl'
    joblib.dump(model, model_path)
    print(f"💾 Model saved successfully at: {model_path}")
    
    return model

if __name__ == "__main__":
    print("\n--- 🚀 Credit Risk Pipeline: Starting Execution ---")
    
    data_file = os.path.join('data', 'german_credit_data.csv')
    
    if os.path.exists(data_file):
        # NOTE: We removed index_col=0 because the new CSV doesn't have an extra index column
        df_raw = pd.read_csv(data_file) 
        print(f"📂 Data Loaded: {len(df_raw)} rows found.")
        
        print("⚙️  Running Processor...")
        df_processed = clean_and_encode(df_raw)
        
        print("🏋️  Running Trainer...")
        trained_brain = train_model(df_processed)
        
        if trained_brain:
            print("\n✨ PIPELINE SUCCESS: Your model is ready!")
    else:
        print(f"❌ Error: Could not find '{data_file}'.")