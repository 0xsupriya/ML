"""
Experiment 7: Ensemble Learning
Random Forest and Gradient Boosting
Dataset: Iris dataset
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

print("Dataset Shape:", X.shape)
print("Classes:", iris.target_names)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("\n" + "="*50)
print("ENSEMBLE LEARNING")
print("="*50)

# 1. Random Forest
print("\n1. Random Forest Classifier:")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"   Accuracy: {rf_accuracy:.4f}")

# 2. Gradient Boosting
print("\n2. Gradient Boosting Classifier:")
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_accuracy = accuracy_score(y_test, gb_pred)
print(f"   Accuracy: {gb_accuracy:.4f}")

# 3. Voting Classifier (Ensemble of multiple models)
print("\n3. Voting Classifier (Ensemble):")
dt_model = DecisionTreeClassifier(random_state=42)
voting_model = VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
        ('dt', dt_model)
    ],
    voting='hard'
)
voting_model.fit(X_train, y_train)
voting_pred = voting_model.predict(X_test)
voting_accuracy = accuracy_score(y_test, voting_pred)
print(f"   Accuracy: {voting_accuracy:.4f}")

# Summary
print("\n" + "="*50)
print("RESULTS SUMMARY")
print("="*50)
print(f"Random Forest:       {rf_accuracy:.4f}")
print(f"Gradient Boosting:   {gb_accuracy:.4f}")
print(f"Voting Classifier:   {voting_accuracy:.4f}")

# Feature importance from Random Forest
print("\nFeature Importance (Random Forest):")
feature_importance = pd.DataFrame({
    'Feature': iris.feature_names,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance)
