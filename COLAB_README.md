# 🚀 Google Colab Instructions

## Quick Start for Google Colab

All experiments work on Google Colab! Use the files with `colab_` prefix for automatic dataset downloading.

### 📝 Files for Google Colab:

**Use these files in Colab (auto-download datasets):**

- `colab_1a_dependent_independent_variables.py`
- `colab_1b_missing_values.py`
- `colab_4_kmeans_clustering.py`

**These work directly in Colab (no datasets needed):**

- `1c_label_encoding.py`
- `1d_feature_scaling.py`
- `2a_outlier_detection.py`
- `2b_linear_regression.py`
- `3_svm.py`
- `5_knn.py`
- `6_decision_tree.py`
- `7_ensemble_learning.py`

## 🎯 How to Run in Google Colab:

### Option 1: Copy-Paste Method (Easiest)

1. Open Google Colab: https://colab.research.google.com
2. Create a new notebook
3. Copy the code from any `colab_*.py` file or regular `.py` file
4. Paste into a Colab cell
5. Run! (Shift + Enter)

### Option 2: Upload Files Method

1. Open Google Colab
2. Click Files icon (📁) on the left
3. Click "Upload" and select the `.py` file
4. In a cell, run:

```python
!python filename.py
```

### Option 3: GitHub Method

If this repo is on GitHub:

1. Open Google Colab
2. File → Open Notebook → GitHub tab
3. Paste your GitHub URL
4. Select the notebook/file

## 📦 Install Required Packages in Colab

Most packages are pre-installed in Colab. If needed, run:

```python
!pip install pandas numpy scikit-learn scipy kagglehub
```

## ✨ Key Differences from Local:

- **Colab files** (`colab_*.py`): Auto-download datasets from Kaggle
- **Local files** (regular `.py`): Use locally downloaded CSV files
- Colab has most ML libraries pre-installed
- Colab provides free GPU (not needed for these experiments)

## 🎓 Recommended Run Order:

1. Start with `1c_label_encoding.py` (no dataset needed)
2. Try `3_svm.py` (uses built-in Iris dataset)
3. Then run `colab_1a_dependent_independent_variables.py` (auto-downloads)
4. Run any other experiments!

## 💡 Tips:

- **First time?** Kagglehub will download datasets automatically (takes ~10 seconds)
- **Subsequent runs?** Datasets are cached, runs faster!
- **File not found?** Use the `colab_` version of the file
- **Import errors?** Run: `!pip install packagename`

Happy Learning! 🎉
