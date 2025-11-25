"""
Experiment 1(b): Find missing values from Real Estate dataset
Dataset: Real Estate Price Prediction from Kaggle
GOOGLE COLAB VERSION - Downloads dataset automatically
"""

import pandas as pd
import numpy as np

# For Google Colab - Download dataset using kagglehub
print("Downloading Real Estate dataset from Kaggle...")
try:
    import kagglehub
    path = kagglehub.dataset_download("quantbruce/real-estate-price-prediction")
    print(f"Dataset downloaded to: {path}")
    df = pd.read_csv(f'{path}/Real estate.csv')
except ImportError:
    print("Installing kagglehub...")
    import subprocess
    subprocess.check_call(['pip', 'install', '-q', 'kagglehub'])
    import kagglehub
    path = kagglehub.dataset_download("quantbruce/real-estate-price-prediction")
    df = pd.read_csv(f'{path}/Real estate.csv')

print("\n" + "="*50)
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\n" + "="*50)
print("MISSING VALUES ANALYSIS")
print("="*50)

# Check for missing values
missing_values = df.isnull().sum()
print("\nMissing values per column:")
print(missing_values)

# Missing values percentage
missing_percentage = (df.isnull().sum() / len(df)) * 100
print("\nMissing values percentage:")
print(missing_percentage)

# Total missing values
total_missing = df.isnull().sum().sum()
print(f"\nTotal missing values in dataset: {total_missing}")

# Visualize missing data
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
if total_missing == 0:
    print("✓ No missing values found in the dataset!")
else:
    print(f"Found {total_missing} missing values")
    print("\nColumns with missing values:")
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            print(f"  - {col}: {df[col].isnull().sum()} missing values")
