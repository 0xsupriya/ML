"""
🎓 ML CODE EXPLAINED - LINE BY LINE
Every single line explained for beginners!
"""

# ════════════════════════════════════════════════════════════════
# PART 1: IMPORTING LIBRARIES
# ════════════════════════════════════════════════════════════════

import pandas as pd
# ↑ WHAT: Import pandas library, nickname it "pd"
# ↑ WHY:  Pandas helps us work with data tables (like Excel)
# ↑ USE:  pd.DataFrame(), pd.read_csv()

import numpy as np
# ↑ WHAT: Import numpy library, nickname it "np"
# ↑ WHY:  Numpy does math operations on arrays/numbers
# ↑ USE:  np.sqrt() for square root, np.array() for arrays

from sklearn.model_selection import train_test_split
# ↑ WHAT: Import train_test_split function from sklearn
# ↑ WHY:  To split data into training and testing parts
# ↑ USE:  train_test_split(X, y, test_size=0.2)

from sklearn.linear_model import LinearRegression
# ↑ WHAT: Import LinearRegression algorithm
# ↑ WHY:  This is our ML model that learns to predict numbers
# ↑ USE:  model = LinearRegression()

from sklearn.metrics import mean_squared_error, r2_score
# ↑ WHAT: Import functions to measure model performance
# ↑ WHY:  To check how good/bad our predictions are
# ↑ USE:  r2_score(actual, predicted)

print("Libraries imported successfully! ✅")

# ════════════════════════════════════════════════════════════════
# PART 2: CREATING DATA
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 2: CREATING DATA")
print("="*60)

# Create a dictionary with our data
data = {
    'Years_Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [30000, 35000, 40000, 45000, 55000, 60000, 70000, 75000, 85000, 95000]
}
# ↑ WHAT: A dictionary with 2 keys, each holding a list
# ↑ WHY:  This is our raw data - experience and salaries
# ↑ STRUCTURE:
#   data = {
#       'column_name1': [values...],
#       'column_name2': [values...]
#   }

print("Dictionary created:")
print(f"  Years_Experience: {data['Years_Experience']}")
print(f"  Salary: {data['Salary']}")

# Convert dictionary to DataFrame
df = pd.DataFrame(data)
# ↑ WHAT: Convert dictionary to a pandas DataFrame (table)
# ↑ WHY:  DataFrames are easier to work with than dictionaries
# ↑ RESULT: A table with rows and columns

print("\nDataFrame (table):")
print(df)
print(f"\nDataFrame shape: {df.shape}")
# ↑ shape = (rows, columns) = (10, 2)
#   10 rows (employees), 2 columns (experience, salary)

# ════════════════════════════════════════════════════════════════
# PART 3: DEFINING X AND y
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 3: DEFINING X (input) AND y (output)")
print("="*60)

# X = Features (INPUT) - what we use to predict
X = df[['Years_Experience']]
# ↑ WHAT: Extract 'Years_Experience' column as X
# ↑ WHY:  This is the INPUT - what we know
# ↑ NOTE: Double brackets [[]] make it a 2D array (required by sklearn)
#         Single brackets [] would give 1D array

print("X (Features/Input):")
print(X)
print(f"X type: {type(X)}")
print(f"X shape: {X.shape}")  # (10, 1) = 10 rows, 1 feature

# y = Target (OUTPUT) - what we want to predict
y = df['Salary']
# ↑ WHAT: Extract 'Salary' column as y
# ↑ WHY:  This is the OUTPUT - what we want to predict
# ↑ NOTE: Single brackets [] give a Series (1D), which is fine for y

print("\ny (Target/Output):")
print(y)
print(f"y type: {type(y)}")
print(f"y shape: {y.shape}")  # (10,) = 10 values

# Visual explanation:
print("\n📊 VISUAL EXPLANATION:")
print("""
    X (Input)              y (Output)
    ─────────              ──────────
    1 year         →       $30,000
    2 years        →       $35,000
    3 years        →       $40,000
    ...            →       ...
    
    We want to learn: X → y
    So we can predict: 15 years → $???
""")

# ════════════════════════════════════════════════════════════════
# PART 4: SPLITTING DATA
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 4: SPLITTING DATA (Train & Test)")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X,              # Features (input)
    y,              # Target (output)
    test_size=0.2,  # 20% for testing, 80% for training
    random_state=42 # Seed for reproducibility (same split every time)
)
# ↑ WHAT: Split data into 4 parts
# ↑ RETURNS:
#   X_train = Training features (80%)
#   X_test  = Testing features (20%)
#   y_train = Training targets (80%)
#   y_test  = Testing targets (20%)

print("BEFORE SPLIT:")
print(f"  Total X: {len(X)} samples")
print(f"  Total y: {len(y)} samples")

print("\nAFTER SPLIT:")
print(f"  X_train: {len(X_train)} samples (for training)")
print(f"  X_test:  {len(X_test)} samples (for testing)")
print(f"  y_train: {len(y_train)} samples")
print(f"  y_test:  {len(y_test)} samples")

print("\n📊 WHY SPLIT?")
print("""
    Training Data (80%)          Testing Data (20%)
    ───────────────────          ─────────────────
    Used to TEACH the model      Used to CHECK the model
    
    Like studying for an exam:
    • Training = Reading the textbook
    • Testing = Taking the exam (new questions!)
    
    If we test on training data, model might just memorize!
""")

# ════════════════════════════════════════════════════════════════
# PART 5: CREATING THE MODEL
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 5: CREATING THE MODEL")
print("="*60)

model = LinearRegression()
# ↑ WHAT: Create an empty LinearRegression model
# ↑ WHY:  This model will learn to draw a line through our data
# ↑ ANALOGY: Like buying an empty notebook - ready to learn!

print("Model created: LinearRegression()")
print("The model is empty - it hasn't learned anything yet!")
print("\n📊 What is Linear Regression?")
print("""
    It finds the best line through the data points:
    
    Salary
    ↑
    │         * 
    │       *
    │     *    ← Best fit line
    │   *
    │ *
    └──────────→ Experience
    
    The line equation: y = mx + b
    • m = slope (how much salary increases per year)
    • b = intercept (starting salary at 0 years)
""")

# ════════════════════════════════════════════════════════════════
# PART 6: TRAINING THE MODEL
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 6: TRAINING THE MODEL")
print("="*60)

model.fit(X_train, y_train)
# ↑ WHAT: Train the model on training data
# ↑ HOW:  model.fit(input, output)
# ↑ INSIDE: Model finds the best line through the points
# ↑ RESULT: Model learns the relationship between X and y

print("model.fit(X_train, y_train) - Training complete! ✅")
print("\nWhat the model learned:")
print(f"  Coefficient (slope): {model.coef_[0]:.2f}")
# ↑ coef_ = how much y increases when x increases by 1
#   Here: salary increases by ~$7,241 per year of experience

print(f"  Intercept: {model.intercept_:.2f}")
# ↑ intercept_ = y value when x = 0
#   Here: base salary at 0 years = ~$18,922

print(f"\n📊 THE LEARNED EQUATION:")
print(f"  Salary = {model.coef_[0]:.2f} × Experience + {model.intercept_:.2f}")
print("""
    Example: For 5 years experience:
    Salary = 7241.38 × 5 + 18922.41
    Salary = 36206.90 + 18922.41
    Salary = $55,129 (approximately)
""")

# ════════════════════════════════════════════════════════════════
# PART 7: MAKING PREDICTIONS
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 7: MAKING PREDICTIONS")
print("="*60)

y_pred = model.predict(X_test)
# ↑ WHAT: Use trained model to predict salaries for test data
# ↑ HOW:  model.predict(input)
# ↑ INPUT:  X_test (years of experience we're testing)
# ↑ OUTPUT: predicted salaries

print("model.predict(X_test) - Predictions made! ✅")
print(f"\nX_test (input experiences):")
print(X_test.values.flatten())

print(f"\ny_pred (predicted salaries):")
print(y_pred)

print(f"\ny_test (actual salaries):")
print(y_test.values)

print("\n📊 COMPARISON:")
print("-" * 40)
for i, (actual, predicted) in enumerate(zip(y_test.values, y_pred)):
    diff = abs(actual - predicted)
    print(f"  Sample {i+1}:")
    print(f"    Actual:    ${actual:,.0f}")
    print(f"    Predicted: ${predicted:,.0f}")
    print(f"    Error:     ${diff:,.0f}")

# ════════════════════════════════════════════════════════════════
# PART 8: EVALUATING THE MODEL
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 8: EVALUATING THE MODEL")
print("="*60)

# R² Score (R-squared)
r2 = r2_score(y_test, y_pred)
# ↑ WHAT: Measure how well model explains the data
# ↑ RANGE: 0 to 1 (0% to 100%)
# ↑ MEANING:
#   1.0 = Perfect predictions
#   0.0 = Model is useless
#   0.99 = 99% of variance explained (excellent!)

print(f"R² Score: {r2:.4f}")
print(f"  → Model explains {r2*100:.1f}% of the variance")
print(f"  → 1.0 = perfect, 0.0 = useless")

# RMSE (Root Mean Squared Error)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
# ↑ WHAT: Average prediction error in dollars
# ↑ HOW:  sqrt(average of (actual - predicted)²)
# ↑ LOWER IS BETTER

print(f"\nRMSE: ${rmse:,.0f}")
print(f"  → On average, predictions are off by ${rmse:,.0f}")
print(f"  → Lower is better")

print("\n📊 HOW TO READ THESE METRICS:")
print("""
    R² Score:
    ├── 0.90+ = Excellent
    ├── 0.70-0.90 = Good
    ├── 0.50-0.70 = Moderate
    └── < 0.50 = Poor
    
    RMSE:
    └── Compare to your y values
        If salaries are ~$50,000 and RMSE is $1,000
        That's only 2% error - very good!
""")

# ════════════════════════════════════════════════════════════════
# PART 9: PREDICTING NEW VALUES
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("PART 9: PREDICTING NEW VALUES")
print("="*60)

# Predict for someone with 15 years experience
new_data = [[15]]  # Must be 2D array [[value]]
# ↑ NOTE: Double brackets because model expects 2D input

prediction = model.predict(new_data)
# ↑ WHAT: Predict salary for 15 years experience

print(f"Input: 15 years of experience")
print(f"Predicted Salary: ${prediction[0]:,.0f}")

print("\n📊 MANUAL CALCULATION:")
print(f"  Salary = {model.coef_[0]:.2f} × 15 + {model.intercept_:.2f}")
print(f"  Salary = {model.coef_[0] * 15:.2f} + {model.intercept_:.2f}")
print(f"  Salary = ${model.coef_[0] * 15 + model.intercept_:,.0f}")

# ════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("🎯 COMPLETE CODE SUMMARY")
print("="*60)

print("""
┌─────────────────────────────────────────────────────────────┐
│  THE COMPLETE ML CODE IN 10 LINES:                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. import pandas, numpy, sklearn                          │
│                                                             │
│  2. df = pd.DataFrame(data)      # Load data               │
│                                                             │
│  3. X = df[['feature']]          # Input                   │
│  4. y = df['target']             # Output                  │
│                                                             │
│  5. X_train, X_test, y_train, y_test = train_test_split()  │
│                                                             │
│  6. model = LinearRegression()   # Create model            │
│  7. model.fit(X_train, y_train)  # Train model             │
│                                                             │
│  8. y_pred = model.predict(X_test)  # Predict              │
│                                                             │
│  9. r2_score(y_test, y_pred)     # Evaluate                │
│                                                             │
│  10. model.predict([[new_value]]) # Use model!             │
│                                                             │
└─────────────────────────────────────────────────────────────┘

🎉 That's ALL you need to build an ML model!
""")
