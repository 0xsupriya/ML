"""
Download Kaggle datasets automatically using kagglehub
Run this script first before running experiments 1a, 1b, and 4
"""

import kagglehub
import shutil
import os

print("=" * 60)
print("Downloading Kaggle Datasets")
print("=" * 60)

# Get the current directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# 1. Download Mall Customers dataset
print("\n1. Downloading Mall Customers dataset...")
try:
    path1 = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
    print(f"✓ Downloaded to: {path1}")
    
    # Copy to current directory
    source_file = os.path.join(path1, "Mall_Customers.csv")
    dest_file = os.path.join(current_dir, "Mall_Customers.csv")
    if os.path.exists(source_file):
        shutil.copy(source_file, dest_file)
        print(f"✓ Copied to: {dest_file}")
    else:
        print(f"⚠ File not found at: {source_file}")
except Exception as e:
    print(f"✗ Error downloading Mall Customers: {e}")

# 2. Download Real Estate dataset
print("\n2. Downloading Real Estate dataset...")
try:
    path2 = kagglehub.dataset_download("quantbruce/real-estate-price-prediction")
    print(f"✓ Downloaded to: {path2}")
    
    # Copy to current directory
    source_file = os.path.join(path2, "Real estate.csv")
    dest_file = os.path.join(current_dir, "Real_estate.csv")
    if os.path.exists(source_file):
        shutil.copy(source_file, dest_file)
        print(f"✓ Copied to: {dest_file}")
    else:
        print(f"⚠ File not found at: {source_file}")
except Exception as e:
    print(f"✗ Error downloading Real Estate: {e}")

print("\n" + "=" * 60)
print("Download Complete!")
print("=" * 60)
print("\nYou can now run:")
print("  - python 1a_dependent_independent_variables.py")
print("  - python 1b_missing_values.py")
print("  - python 4_kmeans_clustering.py")
print("\nAll other experiments work without downloads!")
