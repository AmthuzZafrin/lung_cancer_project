# src/train_model.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
def load_data():
    df = pd.read_csv("data/lung_cancer.csv")
    print(f"Dataset shape: {df.shape}")
    print(df.head())
    return df

# Preprocess data
def build_preprocessor(num_features, cat_features):
    num_transformer = StandardScaler()
    cat_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ]
    )
    return preprocessor

def main():
    df = load_data()

    # Features and target
    feature_columns = [
        'age', 'gender', 'country', 'cancer_stage', 'family_history',
        'smoking_status', 'bmi', 'cholesterol_level', 'hypertension',
        'asthma', 'cirrhosis', 'other_cancer', 'treatment_type'
    ]
    target_column = 'survived'

    missing_cols = [col for col in feature_columns + [target_column] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")

    X = df[feature_columns].sample(20000, random_state=42)  # only 20k rows
    y = df[target_column].loc[X.index]
 
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    # Identify numeric and categorical features
    num_features = ['age', 'bmi', 'cholesterol_level']
    cat_features = [col for col in feature_columns if col not in num_features]

    preprocessor = build_preprocessor(num_features, cat_features)

    # Build pipeline
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1))

    ])

    # Train model
    rf_pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = rf_pipeline.predict(X_test)
    print(f"\nModel Accuracy: {accuracy_score(y_test, y_pred)}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save pipeline and encoders
    os.makedirs("models", exist_ok=True)
    joblib.dump(rf_pipeline, "models/rf_pipe.joblib")
    print("\n✅ Model saved as 'models/rf_pipe.joblib'")

if __name__ == "__main__":
    main()
