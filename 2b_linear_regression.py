"""
Experiment 2(b): Linear Regression
Dataset: Housing Prices from Kaggle
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Sample housing data (or load from Kaggle)
# Dataset: https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
np.random.seed(42)
data = {
    'Size': [1500, 1600, 1700, 1875, 1100, 1550, 2350, 2450, 1425, 1700],
    'Bedrooms': [3, 3, 2, 4, 2, 3, 4, 5, 3, 3],
    'Age': [10, 15, 20, 5, 25, 8, 3, 2, 12, 18],
    'Price': [300000, 320000, 280000, 400000, 220000, 310000, 500000, 550000, 270000, 290000]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# Split features and target
X = df[['Size', 'Bedrooms', 'Age']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n" + "="*50)
print("LINEAR REGRESSION MODEL")
print("="*50)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print(f"\nCoefficients: {model.coef_}")
print(f"Intercept: {model.intercept_}")

print(f"\nR² Score: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

print("\nPredictions vs Actual:")
results = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
print(results)
