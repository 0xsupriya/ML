"""
Experiment 2(a): Outlier Detection and Removal
Using IQR method and Z-score
"""

import pandas as pd
import numpy as np

# Sample data with outliers
np.random.seed(42)
data = {
    'Age': [25, 30, 28, 35, 40, 32, 150, 29, 31, 38],  # 150 is an outlier
    'Salary': [30000, 50000, 45000, 60000, 70000, 55000, 500000, 48000, 52000, 65000],  # 500000 is outlier
    'Score': [60, 75, 70, 80, 85, 72, 78, 68, 73, 82]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)
print(f"\nOriginal Shape: {df.shape}")

# Method 1: IQR Method
print("\n" + "="*50)
print("METHOD 1: IQR (Interquartile Range)")
print("="*50)

def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    print(f"\n{column}:")
    print(f"  Q1: {Q1}, Q3: {Q3}, IQR: {IQR}")
    print(f"  Lower Bound: {lower_bound}, Upper Bound: {upper_bound}")
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    print(f"  Outliers found: {len(outliers)}")
    if len(outliers) > 0:
        print(f"  Outlier values: {outliers[column].values}")
    
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

df_clean = df.copy()
for col in ['Age', 'Salary']:
    df_clean = remove_outliers_iqr(df_clean, col)

print(f"\nCleaned Dataset Shape: {df_clean.shape}")
print("\nCleaned Dataset:")
print(df_clean)

# Method 2: Z-score Method
print("\n" + "="*50)
print("METHOD 2: Z-Score (threshold = 3)")
print("="*50)

from scipy import stats

df_zscore = df.copy()
z_scores = np.abs(stats.zscore(df_zscore[['Age', 'Salary']]))
df_zscore = df_zscore[(z_scores < 3).all(axis=1)]

print(f"Cleaned Dataset Shape: {df_zscore.shape}")
print("\nCleaned Dataset:")
print(df_zscore)
