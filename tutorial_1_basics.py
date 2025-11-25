"""
🎓 ML BASICS TUTORIAL
Learn Machine Learning step by step!
"""

# ============================================
# STEP 1: IMPORT LIBRARIES
# ============================================
# These are the tools we need

import pandas as pd          # For handling data (like Excel)
import numpy as np           # For math operations
from sklearn.model_selection import train_test_split  # Split data
from sklearn.linear_model import LinearRegression     # Our first model!
from sklearn.metrics import mean_squared_error, r2_score  # Check accuracy

print("=" * 60)
print("🎓 MACHINE LEARNING BASICS TUTORIAL")
print("=" * 60)

# ============================================
# STEP 2: UNDERSTAND THE DATA
# ============================================
# Let's create simple data to understand

print("\n📊 STEP 1: CREATE/LOAD DATA")
print("-" * 40)

# Simple example: Predict salary based on years of experience
data = {
    'Years_Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [30000, 35000, 40000, 45000, 55000, 60000, 70000, 75000, 85000, 95000]
}

df = pd.DataFrame(data)
print("Our Data:")
print(df)

# ============================================
# STEP 3: IDENTIFY X and y
# ============================================
# X = Features (input) - what we use to predict
# y = Target (output) - what we want to predict

print("\n🎯 STEP 2: IDENTIFY X (features) and y (target)")
print("-" * 40)

X = df[['Years_Experience']]  # Feature (input)
y = df['Salary']              # Target (output)

print(f"X (Features/Input): Years of Experience")
print(f"y (Target/Output): Salary")
print(f"\nX shape: {X.shape}")  # (10 rows, 1 column)
print(f"y shape: {y.shape}")    # (10 values)

# ============================================
# STEP 4: SPLIT DATA (Train & Test)
# ============================================
# Why? We train on some data, test on unseen data
# This checks if model actually learned, not memorized

print("\n✂️ STEP 3: SPLIT DATA (80% train, 20% test)")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,    # 20% for testing
    random_state=42   # For reproducibility
)

print(f"Training data: {len(X_train)} samples")
print(f"Testing data: {len(X_test)} samples")

# ============================================
# STEP 5: CREATE AND TRAIN MODEL
# ============================================
# This is where the "learning" happens!

print("\n🤖 STEP 4: CREATE AND TRAIN MODEL")
print("-" * 40)

# Create the model (Linear Regression)
model = LinearRegression()

# Train the model (fit it to data)
model.fit(X_train, y_train)

print("✅ Model trained successfully!")
print(f"Model learned: Salary = {model.coef_[0]:.2f} × Experience + {model.intercept_:.2f}")

# ============================================
# STEP 6: MAKE PREDICTIONS
# ============================================
# Now let's use our trained model!

print("\n🔮 STEP 5: MAKE PREDICTIONS")
print("-" * 40)

# Predict on test data
y_pred = model.predict(X_test)

# Show predictions vs actual
print("Predictions vs Actual:")
for actual, predicted in zip(y_test.values, y_pred):
    print(f"  Actual: ${actual:,.0f}  |  Predicted: ${predicted:,.0f}")

# ============================================
# STEP 7: EVALUATE MODEL
# ============================================
# How good is our model?

print("\n📈 STEP 6: EVALUATE MODEL")
print("-" * 40)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R² Score: {r2:.4f}")
print(f"  → {r2*100:.1f}% of variance explained (closer to 100% = better)")
print(f"\nRMSE: ${rmse:,.0f}")
print(f"  → Average prediction error (lower = better)")

# ============================================
# STEP 8: USE MODEL FOR NEW PREDICTIONS
# ============================================

print("\n🚀 STEP 7: PREDICT NEW VALUES")
print("-" * 40)

# Predict salary for someone with 15 years experience
new_experience = [[15]]
predicted_salary = model.predict(new_experience)
print(f"Predicted salary for 15 years experience: ${predicted_salary[0]:,.0f}")

# ============================================
# SUMMARY
# ============================================
print("\n" + "=" * 60)
print("🎯 ML WORKFLOW SUMMARY")
print("=" * 60)
print("""
1. 📊 Load/Create Data
2. 🎯 Identify X (features) and y (target)
3. ✂️ Split into train/test sets
4. 🤖 Create and train model
5. 🔮 Make predictions
6. 📈 Evaluate model performance
7. 🚀 Use model for new predictions

That's it! You just built your first ML model! 🎉
""")
