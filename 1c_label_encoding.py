"""
Experiment 1(c): Label Encoding
Encode categorical variables to numerical values
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Sample data with categorical variables
data = {
    'Name': ['John', 'Mary', 'Bob', 'Alice', 'Tom'],
    'Gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
    'City': ['NYC', 'LA', 'Chicago', 'NYC', 'LA'],
    'Education': ['Bachelor', 'Master', 'PhD', 'Bachelor', 'Master']
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

print("\n" + "="*50)
print("LABEL ENCODING")
print("="*50)

# Create a copy for encoding
df_encoded = df.copy()

# Encode categorical columns
label_encoder = LabelEncoder()

categorical_columns = ['Gender', 'City', 'Education']

for col in categorical_columns:
    df_encoded[col] = label_encoder.fit_transform(df[col])
    print(f"\n{col} Encoding:")
    print(f"  Original values: {df[col].unique()}")
    print(f"  Encoded values: {df_encoded[col].unique()}")

print("\n" + "="*50)
print("Encoded Dataset:")
print(df_encoded)

print("\n" + "="*50)
print("Comparison:")
print(pd.concat([df, df_encoded], axis=1, keys=['Original', 'Encoded']))
