"""
🎓 ML TUTORIAL 2: UNDERSTANDING ALGORITHMS
Which algorithm to use and when?
"""

print("=" * 60)
print("🎓 ML TUTORIAL 2: CHOOSING THE RIGHT ALGORITHM")
print("=" * 60)

print("""
📌 KEY CONCEPT: Problem Types

┌─────────────────────────────────────────────────────────────┐
│                    MACHINE LEARNING                         │
├──────────────────────┬──────────────────────────────────────┤
│   SUPERVISED         │   UNSUPERVISED                       │
│   (has labels)       │   (no labels)                        │
├──────────┬───────────┼──────────────────────────────────────┤
│REGRESSION│CLASSIFICATION│ CLUSTERING                        │
│(numbers) │(categories)  │ (find groups)                     │
└──────────┴───────────────┴──────────────────────────────────┘
""")

# ============================================
# REGRESSION vs CLASSIFICATION
# ============================================
print("\n" + "=" * 60)
print("📊 REGRESSION vs CLASSIFICATION")
print("=" * 60)

print("""
🔢 REGRESSION - Predict a NUMBER
   Examples:
   • House price: $250,000
   • Temperature: 25.5°C
   • Salary: $75,000
   
   Algorithms:
   → Linear Regression (simple, fast)
   → Decision Tree Regressor
   → Random Forest Regressor

🏷️ CLASSIFICATION - Predict a CATEGORY
   Examples:
   • Email: Spam / Not Spam
   • Disease: Yes / No
   • Animal: Cat / Dog / Bird
   
   Algorithms:
   → Logistic Regression (for 2 classes)
   → Decision Tree Classifier
   → Random Forest, SVM, KNN
""")

# ============================================
# DEMO: CLASSIFICATION
# ============================================
print("\n" + "=" * 60)
print("🎯 DEMO: CLASSIFICATION (Predict flower species)")
print("=" * 60)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()
X = iris.data        # Features (petal/sepal measurements)
y = iris.target      # Target (flower species: 0, 1, or 2)

print(f"\nDataset: Iris flowers")
print(f"Features: {iris.feature_names}")
print(f"Classes: {iris.target_names}")
print(f"Samples: {len(X)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy*100:.1f}%")

# ============================================
# CHEAT SHEET
# ============================================
print("\n" + "=" * 60)
print("📋 ALGORITHM CHEAT SHEET")
print("=" * 60)

print("""
┌───────────────────┬──────────────────────────────────────┐
│ PROBLEM           │ USE THIS ALGORITHM                   │
├───────────────────┼──────────────────────────────────────┤
│ Predict numbers   │ Linear Regression                    │
│ Yes/No questions  │ Logistic Regression                  │
│ Multiple classes  │ Decision Tree, Random Forest, SVM    │
│ Find groups       │ K-Means Clustering                   │
│ Find neighbors    │ KNN (K-Nearest Neighbors)            │
│ Best accuracy     │ Ensemble (Random Forest, XGBoost)    │
└───────────────────┴──────────────────────────────────────┘

🎯 WHEN TO USE WHAT:

• Small data, simple problem → Linear/Logistic Regression
• Need interpretability → Decision Tree
• Need accuracy → Random Forest, XGBoost
• Unknown clusters → K-Means
• Image data → Deep Learning (CNN)
• Text data → NLP models
""")

# ============================================
# KEY TERMS
# ============================================
print("\n" + "=" * 60)
print("📖 KEY ML TERMS TO KNOW")
print("=" * 60)

print("""
📌 FEATURES (X): Input variables used to make predictions
   Example: Age, Income, Education

📌 TARGET (y): What we're trying to predict
   Example: Will buy product? (Yes/No)

📌 TRAINING: Teaching the model with data

📌 TESTING: Checking model on unseen data

📌 OVERFITTING: Model memorizes data, fails on new data
   → Solution: Use more data, simpler model

📌 UNDERFITTING: Model too simple to learn patterns
   → Solution: Use more features, complex model

📌 ACCURACY: % of correct predictions (for classification)

📌 R² SCORE: How well model explains variance (for regression)
   → 0 = bad, 1 = perfect
""")

print("\n🎉 Tutorial 2 Complete! Next: Try different algorithms!")
