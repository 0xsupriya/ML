"""
Experiment 1(a): Find dependent and independent variables from Mall Customers dataset
GOOGLE COLAB VERSION - Downloads dataset automatically
"""

import pandas as pd

# For Google Colab - Download dataset using kagglehub
print("Downloading Mall Customers dataset from Kaggle...")
try:
    import kagglehub
    path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
    print(f"Dataset downloaded to: {path}")
    df = pd.read_csv(f'{path}/Mall_Customers.csv')
except ImportError:
    print("Installing kagglehub...")
    import subprocess
    subprocess.check_call(['pip', 'install', '-q', 'kagglehub'])
    import kagglehub
    path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
    df = pd.read_csv(f'{path}/Mall_Customers.csv')

print("\n" + "="*50)
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

# Identify variables
print("\n" + "="*50)
print("VARIABLE ANALYSIS")
print("="*50)

# Independent Variables (Features)
independent_vars = ['Gender', 'Age', 'Annual Income (k$)']
print("\nIndependent Variables (X):")
for var in independent_vars:
    print(f"  - {var}")

# Dependent Variable (Target)
dependent_var = 'Spending Score (1-100)'
print(f"\nDependent Variable (y):")
print(f"  - {dependent_var}")

# Extract X and y
X = df[independent_vars]
y = df[dependent_var]

print("\nIndependent Variables Shape:", X.shape)
print("Dependent Variable Shape:", y.shape)

print("\nDataset Info:")
print(df.info())
