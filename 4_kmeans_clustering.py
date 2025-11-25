"""
Experiment 4: K-Means Clustering
Dataset: Mall Customers from Kaggle
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Sample customer data
# Dataset: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
np.random.seed(42)
data = {
    'CustomerID': range(1, 21),
    'Annual_Income': [15, 16, 17, 18, 19, 40, 42, 43, 45, 46, 70, 72, 75, 78, 80, 100, 105, 110, 115, 120],
    'Spending_Score': [39, 81, 6, 77, 40, 76, 94, 3, 72, 53, 35, 92, 99, 38, 61, 97, 27, 63, 23, 29]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df.head(10))

# Select features for clustering
X = df[['Annual_Income', 'Spending_Score']]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n" + "="*50)
print("K-MEANS CLUSTERING")
print("="*50)

# Find optimal number of clusters using Elbow method
inertias = []
K_range = range(2, 7)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

print("\nElbow Method - Inertia for different K values:")
for k, inertia in zip(K_range, inertias):
    print(f"  K={k}: {inertia:.2f}")

# Apply K-Means with optimal clusters (e.g., k=3)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print(f"\nClustering with K={optimal_k}:")
print(df)

print("\nCluster Centers (scaled):")
print(kmeans.cluster_centers_)

print("\nCluster Distribution:")
print(df['Cluster'].value_counts().sort_index())
