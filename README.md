# Machine Learning Course

This repository contains assignments for the Introduction to Machine Learning course.

## Task 1: K-Nearest Neighbor Classification

Gender classification using KNN algorithm with height and weight data.

### Files
- `Task1/knn_model.py` - Main Python code
- `Task1/boy-kilo.txt` - Dataset
- `Task1/REPORT.md` - Assignment report

### How to Run
```bash
cd Task1
python knn_model.py
```

### Results
- Best k value: 1
- Accuracy: 72%
- Misclassified: 14/50 samples

---

## Task 2: Decision Tree & Random Forest

Multi-class classification on real estate data using CART Decision Tree and Random Forest (Random Subspace Method), implemented from scratch without any ML libraries.

### Files
- `Task2/decision_tree.py` - CART Decision Tree implementation (Part A)
- `Task2/random_forest.py` - Random Forest implementation (Part B)
- `Task2/report_part_a.txt` - Part A performance report (Train & Test)
- `Task2/report_part_b.txt` - Part B performance report (Test only)
- `Task2/decision_tree.png` - Decision tree visualization
- `Task2/X_train.xlsx` - Training data (501 instances)
- `Task2/X_test.xlsx` - Test data (126 instances)

### Dataset
- **Features (4):** Neighborhood (nominal), Price (TRY), Age (Years), Net Square Meters (m²)
- **Classes (4):** low, medium, high, very high

### How to Run
```bash
cd Task2
python decision_tree.py    # Part A - CART Decision Tree
python random_forest.py    # Part B - Random Forest
```

### Results

| Metric | Decision Tree (Train) | Decision Tree (Test) | Random Forest (Test) |
|---|---|---|---|
| Accuracy | 1.000 | 0.706 | 0.738 |
| TP Rate (Recall) | 1.000 | 0.737 | 0.737 |
| TN Rate | 1.000 | 0.895 | 0.903 |
| Precision | 1.000 | 0.735 | 0.763 |
| F-Score | 1.000 | 0.736 | 0.749 |

---

## Midterm Project: MLP & K-Means

Multi-Layer Perceptron (Back-Propagation and SGD) and K-Means Clustering algorithms implemented from scratch without ML libraries.

### Files
- `midterm/part_a_mlp.py` - MLP Regression implementation (Part A)
- `midterm/part_b_kmeans.py` - K-Means Clustering implementation (Part B)
- `midterm/report_part_a.txt` - Part A performance report (Train & Test)
- `midterm/result.txt` - Part B clustering results and performance scores
- `midterm/cluster_visualization_*.png` - Interactive cluster visualization examples
- `midterm/midtermProject-part1-*.xlsx` - Part A datasets
- `midterm/midtermProject-part2-data.xlsx` - Part B dataset

### Details
- **Part A:** 3 features and a price attribute. Predicts house prices using an MLP Neural Network.
- **Part B:** 3 numeric features for clustering. Dynamically assigns `k` clusters based on user input. 

### How to Run
```bash
cd midterm
python part_a_mlp.py       # Part A - MLP
python part_b_kmeans.py    # Part B - K-Means
```

---

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```
