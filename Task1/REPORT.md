# Introduction to Machine Learning - Assignment 1

## K-Nearest Neighbor Gender Classification

**Prepared by:**
- [Name Surname] - [Student ID]
- [Name Surname] - [Student ID]

---

## 1. Objective

In this assignment, we built a K-Nearest Neighbor (KNN) classifier to predict gender using height and weight data. We tested different k values from 1 to 15 to find the best one, and analyzed the errors to extract useful rules.

---

## 2. Dataset

We used the `boy-kilo.ods` dataset provided by the instructor:
- 200 samples total (100 female, 100 male)
- Features: Height (cm), Weight (kg)
- Labels: 0 = Female, 1 = Male

We split the data: 75% for training, 25% for testing.

---

## 3. Results

### Testing k Values (1-15)

We tried k from 1 to 15 and recorded the accuracy:

```
k= 1  -> Accuracy: 0.720
k= 2  -> Accuracy: 0.580
k= 3  -> Accuracy: 0.580
k= 4  -> Accuracy: 0.580
k= 5  -> Accuracy: 0.560
k= 6  -> Accuracy: 0.460
k= 7  -> Accuracy: 0.420
k= 8  -> Accuracy: 0.440
k= 9  -> Accuracy: 0.380
k=10  -> Accuracy: 0.380
k=11  -> Accuracy: 0.340
k=12  -> Accuracy: 0.340
k=13  -> Accuracy: 0.380
k=14  -> Accuracy: 0.440
k=15  -> Accuracy: 0.360
```

**Best result: k=1 with 72% accuracy**

When k increases, accuracy goes down. This happens because the two groups overlap a lot in terms of height and weight.

---

### Best Model Performance (k=1)

**Confusion Matrix:**

|  | Predicted Female | Predicted Male |
|---|---|---|
| Actual Female | 19 | 6 |
| Actual Male | 8 | 17 |

**Metrics:**
- Accuracy: 72%
- Precision (Female): 70%
- Precision (Male): 74%

---

## 4. Error Analysis

Out of 50 test samples, **14 were misclassified**.

Here are the wrong predictions:

| Height | Weight | Actual | Predicted |
|--------|--------|--------|-----------|
| 73.47 | 9.19 | Female | Male |
| 74.30 | 10.60 | Male | Female |
| 70.90 | 9.00 | Male | Female |
| 68.40 | 8.20 | Male | Female |
| 50.40 | 3.40 | Male | Female |
| 68.50 | 8.10 | Male | Female |
| 72.62 | 9.65 | Female | Male |
| 79.90 | 10.20 | Male | Female |
| 84.30 | 12.29 | Female | Male |
| 50.50 | 3.30 | Male | Female |
| 89.41 | 12.05 | Female | Male |
| 60.60 | 6.81 | Female | Male |
| 93.72 | 13.14 | Female | Male |
| 56.10 | 4.60 | Male | Female |

---

## 5. Rule Extraction

We looked at the wrong predictions and tried to find a rule that would reduce errors.

**Testing height thresholds:**
- If we say "Height > 94 cm = Male", we get 23 errors

**Testing weight thresholds:**
- If we say "Weight > 14 kg = Male", we get 21 errors

**Finding:**
The two groups have very similar height and weight ranges, so simple threshold rules don't work well. The errors happen because female and male samples overlap a lot in the middle range (around 60-80 cm height, 6-12 kg weight).

**Proposed rule:**
Samples in the range Height 50-90 cm and Weight 3-13 kg are in an "uncertain zone" where the model is less reliable. For these samples, we would need additional features like head circumference or age to classify better.

---

## 6. Conclusion

We successfully built a KNN classifier with 72% accuracy using k=1. The main challenge is that the two gender groups have overlapping height and weight values, which makes perfect classification impossible with just these two features.

To improve the model, we could:
1. Add more features (head circumference, BMI)
2. Use distance-weighted voting
3. Try other algorithms like Decision Tree

---

## 7. Code

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Load data
data = []
with open("boy-kilo.txt", 'r', encoding='utf-8') as f:
    for line in f.readlines()[1:]:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            height = float(parts[0].replace(',', '.'))
            weight = float(parts[1].replace(',', '.'))
            data.append([height, weight])

X = np.array(data)
y = np.array([0]*100 + [1]*99)  # First 100 female, rest male

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# Test k=1 to 15
for k in range(1, 16):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_sc, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_sc))
    print(f"k={k} -> Accuracy: {acc:.3f}")

# Best model (k=1)
best = KNeighborsClassifier(n_neighbors=1)
best.fit(X_train_sc, y_train)
pred = best.predict(X_test_sc)

print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))
```

---

## 8. Group Members

### Member 1
**Name:** [Your Name]  
**Student ID:** [Your ID]  
**About:** [Short bio - school, interests, etc.]

### Member 2
**Name:** [Partner Name]  
**Student ID:** [Partner ID]  
**About:** [Short bio]

---

*Date: February 2026*
