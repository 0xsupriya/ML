"""
Experiment 1(d): Feature Scaling
Standardization and Normalization techniques
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Sample data
data = {
    'Age': [25, 30, 35, 40, 45],
    'Salary': [30000, 50000, 60000, 80000, 100000],
    'Score': [60, 75, 80, 90, 95]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)
print("\nOriginal Statistics:")
print(df.describe())

# 1. Standardization (Z-score normalization)
print("\n" + "="*50)
print("1. STANDARDIZATION (StandardScaler)")
print("="*50)

scaler_standard = StandardScaler()
df_standardized = pd.DataFrame(
    scaler_standard.fit_transform(df),
    columns=df.columns
)

print(df_standardized)
print("\nStandardized Statistics:")
print(df_standardized.describe())

# 2. Normalization (Min-Max Scaling)
print("\n" + "="*50)
print("2. NORMALIZATION (MinMaxScaler)")
print("="*50)

scaler_minmax = MinMaxScaler()
df_normalized = pd.DataFrame(
    scaler_minmax.fit_transform(df),
    columns=df.columns
)

print(df_normalized)
print("\nNormalized Statistics:")
print(df_normalized.describe())

print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print("✓ Standardization: Mean=0, Std=1")
print("✓ Normalization: Range [0, 1]")
