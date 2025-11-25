"""
Experiment 4: K-Means Clustering
GOOGLE COLAB VERSION - Downloads dataset automatically
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# For Google Colab - Download dataset using kagglehub
print("Downloading Mall Customers dataset from Kaggle...")
try:
    import kagglehub
    path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
    print(f"Dataset downloaded to: {path}")
    df = pd.read_csv(f'{path}/Mall_Customers.csv')
except ImportError:
    print("Installing kagglehub...")
    import subprocess
    subprocess.check_call(['pip', 'install', '-q', 'kagglehub'])
    import kagglehub
    path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
    df = pd.read_csv(f'{path}/Mall_Customers.csv')

print("\n" + "="*50)
print("Dataset:")
print(df.head(10))

# Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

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

# Apply K-Means with optimal clusters (e.g., k=5)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print(f"\nClustering with K={optimal_k}:")
print(df.head(20))

print("\nCluster Centers (scaled):")
print(kmeans.cluster_centers_)

print("\nCluster Distribution:")
print(df['Cluster'].value_counts().sort_index())
