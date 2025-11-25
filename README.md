# Machine Learning Experiments

This repository contains simple Python implementations of various machine learning algorithms and techniques.

## 📋 Experiments List

| No.  | Experiment                        | Description                                      |
| ---- | --------------------------------- | ------------------------------------------------ |
| 1(a) | Dependent & Independent Variables | Identify variables from Mall Customers dataset   |
| 1(b) | Missing Values                    | Find missing values in Real Estate dataset       |
| 1(c) | Label Encoding                    | Encode categorical variables                     |
| 1(d) | Feature Scaling                   | Standardization and Normalization                |
| 2(a) | Outlier Detection                 | Detect and remove outliers using IQR and Z-score |
| 2(b) | Linear Regression                 | House price prediction                           |
| 3    | Support Vector Machine            | Classification using SVM                         |
| 4    | K-Means Clustering                | Customer segmentation                            |
| 5    | K-Nearest Neighbors               | Classification using KNN                         |
| 6    | Decision Tree                     | Classification with decision trees               |
| 7    | Ensemble Learning                 | Random Forest & Gradient Boosting                |

## 🚀 Quick Start

### Prerequisites

Install required packages:

```bash
pip install pandas numpy scikit-learn scipy
```

### Datasets

Most experiments use built-in sklearn datasets, but for some experiments, you'll need to download datasets from Kaggle:

1. **Mall Customers Dataset** (Experiments 1a, 4)

   - URL: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
   - File: `Mall_Customers.csv`

2. **Real Estate Dataset** (Experiment 1b)

   - URL: https://www.kaggle.com/datasets/quantbruce/real-estate-price-prediction
   - File: `Real_estate.csv`

3. **Iris Dataset** (Experiments 3, 5, 6, 7)
   - Built-in with scikit-learn (no download needed)

### Running the Experiments

Place the downloaded CSV files in the same directory as the Python scripts, then run:

```bash
# Example: Run experiment 1(a)
python 1a_dependent_independent_variables.py

# Example: Run experiment 3 (SVM)
python 3_svm.py
```

## 📁 File Structure

```
ML/
├── 1a_dependent_independent_variables.py
├── 1b_missing_values.py
├── 1c_label_encoding.py
├── 1d_feature_scaling.py
├── 2a_outlier_detection.py
├── 2b_linear_regression.py
├── 3_svm.py
├── 4_kmeans_clustering.py
├── 5_knn.py
├── 6_decision_tree.py
├── 7_ensemble_learning.py
└── README.md
```

## 📊 Experiment Details

### 1(a) - Dependent & Independent Variables

Loads Mall Customers dataset and identifies:

- Independent variables (X): Gender, Age, Annual Income
- Dependent variable (y): Spending Score

### 1(b) - Missing Values

Analyzes Real Estate dataset for missing values and calculates percentages.

### 1(c) - Label Encoding

Demonstrates encoding categorical variables (Gender, City, Education) to numerical values.

### 1(d) - Feature Scaling

Shows two scaling techniques:

- Standardization (StandardScaler)
- Normalization (MinMaxScaler)

### 2(a) - Outlier Detection

Implements two methods:

- IQR (Interquartile Range) method
- Z-score method (threshold = 3)

### 2(b) - Linear Regression

Predicts house prices using features like size, bedrooms, and age.

### 3 - Support Vector Machine (SVM)

Classifies Iris flowers using SVM with RBF kernel.

### 4 - K-Means Clustering

Segments customers into clusters using K-Means algorithm with elbow method.

### 5 - K-Nearest Neighbors (KNN)

Classifies Iris flowers using KNN with different K values.

### 6 - Decision Tree

Builds a decision tree classifier and shows feature importance.

### 7 - Ensemble Learning

Implements three ensemble methods:

- Random Forest
- Gradient Boosting
- Voting Classifier

## 🔧 Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
scipy>=1.7.0
```

## 📝 Notes

- All code is kept minimal and simple for educational purposes
- Each script is self-contained and can run independently
- Datasets from Kaggle need to be downloaded manually
- Some experiments use sklearn's built-in datasets (Iris)

## 🎯 Learning Objectives

- Understand data preprocessing techniques
- Learn various ML algorithms
- Practice feature engineering
- Implement classification and clustering
- Evaluate model performance

## 📧 Usage

1. Clone or download this repository
2. Install dependencies: `pip install pandas numpy scikit-learn scipy`
3. Download required datasets from Kaggle
4. Run individual Python scripts

Enjoy learning Machine Learning! 🎓
# ML
