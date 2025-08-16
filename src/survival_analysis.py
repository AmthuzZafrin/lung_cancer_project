import pandas as pd
from lifelines import CoxPHFitter
import os
import sys
import pickle

def main():
    csv_path = "data/lung_cancer.csv"

    # Check if CSV exists
    if not os.path.exists(csv_path):
        print(f"❌ File not found: {csv_path}")
        sys.exit(1)

    # Load dataset
    df = pd.read_csv(csv_path)
    print(f"✅ Dataset loaded. Shape: {df.shape}")

    # Convert date columns
    df['diagnosis_date'] = pd.to_datetime(df['diagnosis_date'], errors='coerce')
    df['end_treatment_date'] = pd.to_datetime(df['end_treatment_date'], errors='coerce')

    # Calculate follow-up days
    df['followup_days'] = (df['end_treatment_date'] - df['diagnosis_date']).dt.days

    # Create event column
    df['event'] = 1 - df['survived']

    # Drop invalid rows
    df = df.dropna(subset=['followup_days', 'event'])
    df = df[df['followup_days'] > 0]

    if df.empty:
        print("❌ No valid data left after cleaning. Cannot run survival analysis.")
        sys.exit(1)

    # Drop non-informative columns
    df = df.drop(columns=['id', 'survived'])

    # Select numeric columns for Cox model
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    cox_df = df[numeric_cols]

    # Fit Cox Proportional Hazards model
    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col='followup_days', event_col='event')

    # Print summary
    print("\nCox Proportional Hazards Model Summary:\n")
    print(cph.summary)

    # Save model using pickle
    os.makedirs("models", exist_ok=True)
    with open("models/cox_model.pkl", "wb") as f:
        pickle.dump(cph, f)
    print("\n✅ Cox model saved to 'models/cox_model.pkl'.")

if __name__ == "__main__":
    main()
