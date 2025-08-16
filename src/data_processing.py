# src/data_processing.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def load_data(path="data/lung_cancer.csv"):
    df = pd.read_csv(path, parse_dates=["diagnosis_date", "end_treatment_date"])
    return df

def add_derived_columns(df):
    # followup days: end_treatment_date - diagnosis_date
    df = df.copy()
    df['followup_days'] = (df['end_treatment_date'] - df['diagnosis_date']).dt.days
    # binary target
    df['survived_bin'] = df['survived'].map({'yes':1, 'no':0})
    # event for survival: died -> 1, alive -> 0
    df['event'] = (df['survived'] == 'no').astype(int)
    # simple family history flag
    df['has_family_history'] = df['family_history'].map({'yes':1, 'no':0})
    # smoker flag
    df['is_smoker'] = df['smoking_status'].isin(['current smoker','former smoker']).astype(int)
    # map cancer stage to ordinal (adjust if different text)
    stage_map = {'Stage I':1,'Stage II':2,'Stage III':3,'Stage IV':4}
    df['stage_ord'] = df['cancer_stage'].map(stage_map)
    return df

def build_preprocessor(num_features, cat_features):
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore',  sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_features),
        ('cat', cat_pipeline, cat_features)
    ])
    return preprocessor
