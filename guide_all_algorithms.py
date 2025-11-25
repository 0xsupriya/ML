"""
🎯 ALL ALGORITHMS IN ONE FILE - Compare and Learn!
Each algorithm with the SAME code pattern
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

# Load Iris dataset (good for classification)
from sklearn.datasets import load_iris, load_diabetes

print("=" * 70)
print("🎯 ALL ML ALGORITHMS - SIDE BY SIDE COMPARISON")
print("=" * 70)

# ════════════════════════════════════════════════════════════════
# THE UNIVERSAL PATTERN (same for ALL algorithms!)
# ════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  📝 THE UNIVERSAL PATTERN (Works for ANY algorithm!)                ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║    from sklearn.xxx import AlgorithmName                            ║
║                                                                      ║
║    model = AlgorithmName()      # Step 1: Create                    ║
║    model.fit(X_train, y_train)  # Step 2: Train                     ║
║    predictions = model.predict(X_test)  # Step 3: Predict           ║
║                                                                      ║
║    THAT'S IT! Same 3 lines for every algorithm!                     ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

# ════════════════════════════════════════════════════════════════
# PREPARE DATA
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("📊 PREPARING DATA")
print("=" * 70)

# Classification data (Iris - predict flower type)
iris = load_iris()
X_clf = iris.data
y_clf = iris.target

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.3, random_state=42
)

print(f"Classification: Predict flower species (3 classes)")
print(f"  Training: {len(X_train_clf)} samples")
print(f"  Testing: {len(X_test_clf)} samples")

# Regression data (simple salary prediction)
np.random.seed(42)
X_reg = np.random.rand(100, 1) * 10  # Experience 0-10 years
y_reg = 30000 + 5000 * X_reg.flatten() + np.random.randn(100) * 2000

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)

print(f"\nRegression: Predict salary based on experience")
print(f"  Training: {len(X_train_reg)} samples")
print(f"  Testing: {len(X_test_reg)} samples")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 1: LINEAR REGRESSION (for predicting numbers)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("1️⃣  LINEAR REGRESSION (Predict Numbers)")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Predict a continuous number (price, salary, temperature)
   • Relationship is roughly linear (straight line)
   • Need fast, simple, interpretable results
   
📖 EXAMPLES:
   • House price prediction
   • Salary based on experience
   • Sales forecasting
""")

from sklearn.linear_model import LinearRegression

# THE 3 MAGIC LINES:
model_lr = LinearRegression()           # 1. Create
model_lr.fit(X_train_reg, y_train_reg)  # 2. Train
y_pred_lr = model_lr.predict(X_test_reg) # 3. Predict

r2 = r2_score(y_test_reg, y_pred_lr)
print(f"✅ R² Score: {r2:.4f} (closer to 1 = better)")
print(f"   Learned: Salary = {model_lr.coef_[0]:.0f} × Experience + {model_lr.intercept_:.0f}")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 2: LOGISTIC REGRESSION (for Yes/No classification)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("2️⃣  LOGISTIC REGRESSION (Predict Yes/No)")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Binary classification (2 classes: Yes/No, 0/1)
   • Need probability of outcome
   • Simple, fast baseline model
   
📖 EXAMPLES:
   • Spam or Not Spam
   • Will customer buy? Yes/No
   • Disease present? Yes/No
""")

from sklearn.linear_model import LogisticRegression

# THE 3 MAGIC LINES:
model_logr = LogisticRegression(max_iter=200)
model_logr.fit(X_train_clf, y_train_clf)
y_pred_logr = model_logr.predict(X_test_clf)

accuracy = accuracy_score(y_test_clf, y_pred_logr)
print(f"✅ Accuracy: {accuracy*100:.1f}%")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 3: DECISION TREE (explainable rules)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("3️⃣  DECISION TREE (If-Then Rules)")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Need to EXPLAIN decisions (why this prediction?)
   • Data has clear decision boundaries
   • Both classification and regression
   
📖 EXAMPLES:
   • Loan approval (explain why rejected)
   • Medical diagnosis (show reasoning)
   • Customer churn prediction
""")

from sklearn.tree import DecisionTreeClassifier

# THE 3 MAGIC LINES:
model_dt = DecisionTreeClassifier(max_depth=3, random_state=42)
model_dt.fit(X_train_clf, y_train_clf)
y_pred_dt = model_dt.predict(X_test_clf)

accuracy = accuracy_score(y_test_clf, y_pred_dt)
print(f"✅ Accuracy: {accuracy*100:.1f}%")
print(f"   Tree Depth: {model_dt.get_depth()}")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 4: RANDOM FOREST (high accuracy)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("4️⃣  RANDOM FOREST (Best Accuracy)")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Need HIGHEST accuracy
   • Complex patterns in data
   • Don't need to explain individual predictions
   
📖 EXAMPLES:
   • Fraud detection
   • Disease prediction
   • Any competition/production model
""")

from sklearn.ensemble import RandomForestClassifier

# THE 3 MAGIC LINES:
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train_clf, y_train_clf)
y_pred_rf = model_rf.predict(X_test_clf)

accuracy = accuracy_score(y_test_clf, y_pred_rf)
print(f"✅ Accuracy: {accuracy*100:.1f}%")
print(f"   Number of trees: 100")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 5: SVM (Support Vector Machine)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("5️⃣  SVM - Support Vector Machine")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Clear separation between classes
   • Works well with many features
   • Medium-sized datasets
   
📖 EXAMPLES:
   • Image classification
   • Text categorization
   • Face recognition
""")

from sklearn.svm import SVC

# Scale data (important for SVM!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_clf)
X_test_scaled = scaler.transform(X_test_clf)

# THE 3 MAGIC LINES:
model_svm = SVC(kernel='rbf', random_state=42)
model_svm.fit(X_train_scaled, y_train_clf)
y_pred_svm = model_svm.predict(X_test_scaled)

accuracy = accuracy_score(y_test_clf, y_pred_svm)
print(f"✅ Accuracy: {accuracy*100:.1f}%")
print(f"   Kernel: RBF (good for non-linear data)")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 6: KNN (K-Nearest Neighbors)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("6️⃣  KNN - K-Nearest Neighbors")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Simple, intuitive approach
   • Similar items should be classified similarly
   • Small to medium datasets
   
📖 EXAMPLES:
   • Recommendation systems
   • Image recognition
   • Pattern matching
""")

from sklearn.neighbors import KNeighborsClassifier

# THE 3 MAGIC LINES:
model_knn = KNeighborsClassifier(n_neighbors=3)
model_knn.fit(X_train_scaled, y_train_clf)
y_pred_knn = model_knn.predict(X_test_scaled)

accuracy = accuracy_score(y_test_clf, y_pred_knn)
print(f"✅ Accuracy: {accuracy*100:.1f}%")
print(f"   K (neighbors): 3")

# ════════════════════════════════════════════════════════════════
# ALGORITHM 7: K-MEANS (Clustering)
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("7️⃣  K-MEANS CLUSTERING (Find Groups)")
print("=" * 70)

print("""
📖 WHEN TO USE:
   • Find hidden groups in data (no labels!)
   • Customer segmentation
   • Data exploration
   
📖 EXAMPLES:
   • Customer segments (high-value, low-value)
   • Market segmentation
   • Image compression
""")

from sklearn.cluster import KMeans

# THE 3 MAGIC LINES (slightly different - no y!):
model_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
model_kmeans.fit(X_clf)  # No y - unsupervised!
clusters = model_kmeans.predict(X_clf)

print(f"✅ Found 3 clusters")
print(f"   Cluster sizes: {np.bincount(clusters)}")

# ════════════════════════════════════════════════════════════════
# SUMMARY COMPARISON
# ════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("📊 SUMMARY - ALL ALGORITHMS COMPARED")
print("=" * 70)

print("""
┌──────────────────────┬─────────────┬────────────────────────────────┐
│ ALGORITHM            │ TYPE        │ BEST FOR                       │
├──────────────────────┼─────────────┼────────────────────────────────┤
│ Linear Regression    │ Regression  │ Predicting numbers             │
│ Logistic Regression  │ Classify    │ Yes/No questions               │
│ Decision Tree        │ Both        │ Explainable decisions          │
│ Random Forest        │ Both        │ Best accuracy                  │
│ SVM                  │ Classify    │ Clear class separation         │
│ KNN                  │ Classify    │ Simple, similar = same class   │
│ K-Means              │ Clustering  │ Find hidden groups             │
└──────────────────────┴─────────────┴────────────────────────────────┘
""")

print("""
🎯 QUICK TIPS:

1. ALWAYS start simple (Linear/Logistic Regression)
2. If not good enough, try Random Forest
3. Need to explain? Use Decision Tree
4. Finding groups? Use K-Means
5. Scale your data for SVM and KNN!

Remember: The SAME 3 lines work for ALL algorithms:
   model = Algorithm()
   model.fit(X_train, y_train)
   predictions = model.predict(X_test)
""")
