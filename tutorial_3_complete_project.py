"""
🎓 ML TUTORIAL 3: HANDS-ON PRACTICE
Build a complete ML project step by step!
"""

print("=" * 60)
print("🎓 ML TUTORIAL 3: COMPLETE PROJECT")
print("Predict if a person will buy a product")
print("=" * 60)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================
# STEP 1: CREATE DATASET
# ============================================
print("\n📊 STEP 1: CREATE DATASET")
print("-" * 40)

# Sample customer data
data = {
    'Age': [25, 35, 45, 20, 35, 52, 23, 40, 60, 48, 33, 29, 55, 42, 30],
    'Gender': ['Male', 'Female', 'Female', 'Male', 'Male', 'Female', 'Male', 
               'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male'],
    'Income': [30000, 50000, 70000, 20000, 45000, 80000, 25000, 60000, 
               90000, 75000, 55000, 35000, 85000, 65000, 40000],
    'Purchased': ['No', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 
                  'Yes', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)
print(df)

# ============================================
# STEP 2: DATA PREPROCESSING
# ============================================
print("\n🔧 STEP 2: DATA PREPROCESSING")
print("-" * 40)

# 2a. Encode categorical variables (text → numbers)
print("\n2a. Label Encoding (Gender: Male→1, Female→0)")
le = LabelEncoder()
df['Gender_encoded'] = le.fit_transform(df['Gender'])

# 2b. Encode target variable
df['Purchased_encoded'] = le.fit_transform(df['Purchased'])

print(df[['Gender', 'Gender_encoded', 'Purchased', 'Purchased_encoded']].head())

# ============================================
# STEP 3: PREPARE X AND y
# ============================================
print("\n🎯 STEP 3: PREPARE FEATURES (X) AND TARGET (y)")
print("-" * 40)

X = df[['Age', 'Gender_encoded', 'Income']]
y = df['Purchased_encoded']

print("Features (X):")
print(X.head())
print(f"\nTarget (y): {y.values}")

# ============================================
# STEP 4: FEATURE SCALING
# ============================================
print("\n⚖️ STEP 4: FEATURE SCALING")
print("-" * 40)

print("Before scaling:")
print(f"  Age range: {X['Age'].min()} - {X['Age'].max()}")
print(f"  Income range: {X['Income'].min()} - {X['Income'].max()}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nAfter scaling (all features on similar scale):")
print(f"  All values now between approximately -2 and 2")

# ============================================
# STEP 5: SPLIT DATA
# ============================================
print("\n✂️ STEP 5: TRAIN-TEST SPLIT")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# ============================================
# STEP 6: TRAIN MODEL
# ============================================
print("\n🤖 STEP 6: TRAIN MODEL")
print("-" * 40)

model = DecisionTreeClassifier(random_state=42, max_depth=3)
model.fit(X_train, y_train)

print("✅ Model trained!")

# ============================================
# STEP 7: EVALUATE
# ============================================
print("\n📈 STEP 7: EVALUATE MODEL")
print("-" * 40)

y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.1f}%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("""
[[TN, FP]     TN = Correctly predicted NO
 [FN, TP]]    TP = Correctly predicted YES
              FP = Wrongly predicted YES
              FN = Wrongly predicted NO
""")

# ============================================
# STEP 8: MAKE NEW PREDICTIONS
# ============================================
print("\n🔮 STEP 8: PREDICT FOR NEW CUSTOMERS")
print("-" * 40)

# New customers
new_customers = pd.DataFrame({
    'Age': [28, 55, 35],
    'Gender_encoded': [1, 0, 1],  # 1=Male, 0=Female
    'Income': [40000, 90000, 50000]
})

# Scale the new data
new_customers_scaled = scaler.transform(new_customers)

# Predict
predictions = model.predict(new_customers_scaled)

print("New Customer Predictions:")
for i, (age, income, pred) in enumerate(zip(new_customers['Age'], 
                                             new_customers['Income'], 
                                             predictions)):
    result = "Will BUY ✅" if pred == 1 else "Won't buy ❌"
    print(f"  Customer {i+1}: Age={age}, Income=${income:,} → {result}")

# ============================================
# SUMMARY
# ============================================
print("\n" + "=" * 60)
print("🎯 WHAT YOU LEARNED")
print("=" * 60)
print("""
1. ✅ Load/create data
2. ✅ Preprocess: Encode categories, scale features
3. ✅ Split into train/test
4. ✅ Train a classifier
5. ✅ Evaluate with accuracy and confusion matrix
6. ✅ Make predictions on new data

🚀 NEXT STEPS:
• Try different algorithms (SVM, Random Forest, KNN)
• Use real Kaggle datasets
• Learn about hyperparameter tuning
• Explore cross-validation

You're now ready to build ML projects! 🎉
""")
