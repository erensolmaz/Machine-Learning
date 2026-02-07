# -*- coding: utf-8 -*-
"""
K-NN Cinsiyet Siniflandirma Modeli
Makine Ogrenmesine Giris - Odev 1
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# ===================== 1. VERI YUKLEME =====================
print("=" * 50)
print("K-NN CINSIYET SINIFLANDIRMA")
print("=" * 50)

# Veriyi oku
data = []
with open("boy-kilo.txt", 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for line in lines[1:]:
        line = line.strip()
        if line:
            parts = line.split('\t')
            if len(parts) >= 2:
                boy = float(parts[0].replace(',', '.'))
                kilo = float(parts[1].replace(',', '.'))
                data.append([boy, kilo])

X = np.array(data)
n = len(X)
y = np.array([0]*(n//2) + [1]*(n - n//2))  # Ilk yarisı: Grup A, Son yarisı: Grup B

print(f"Veri: {X.shape[0]} ornek, {X.shape[1]} ozellik")

# ===================== 2. TRAIN/TEST AYIRMA =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Olceklendirme
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

print(f"Egitim: {len(X_train)}, Test: {len(X_test)}")

# ===================== 3. K DEGERI TESTI (1-15) =====================
print("\n" + "-" * 50)
print("K DEGERI TESTI")
print("-" * 50)

results = {}
for k in range(1, 16):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_sc, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_sc))
    results[k] = acc
    print(f"k={k:2d} -> Accuracy: {acc:.3f}")

best_k = max(results, key=results.get)
print(f"\nEN IYI: k={best_k}, Accuracy={results[best_k]:.3f}")

# ===================== 4. EN IYI MODEL =====================
print("\n" + "-" * 50)
print(f"EN IYI MODEL (k={best_k})")
print("-" * 50)

best_model = KNeighborsClassifier(n_neighbors=best_k)
best_model.fit(X_train_sc, y_train)
y_pred = best_model.predict(X_test_sc)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"              Tahmin A  Tahmin B")
print(f"Gercek A         {cm[0,0]:3d}       {cm[0,1]:3d}")
print(f"Gercek B         {cm[1,0]:3d}       {cm[1,1]:3d}")

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Grup A", "Grup B"]))

# ===================== 5. YANLIS SINIFLANDIRMALAR =====================
print("-" * 50)
print("YANLIS SINIFLANDIRMALAR")
print("-" * 50)

wrong = y_pred != y_test
wrong_X = X_test[wrong]
wrong_true = y_test[wrong]
wrong_pred = y_pred[wrong]

print(f"\nYanlis sayisi: {sum(wrong)} / {len(y_test)}")
print("\n   Boy      Kilo    Gercek  Tahmin")
for i in range(len(wrong_X)):
    print(f"{wrong_X[i,0]:7.2f}  {wrong_X[i,1]:7.2f}       {wrong_true[i]}       {wrong_pred[i]}")

# ===================== 6. KURAL CIKARIMI =====================
print("\n" + "-" * 50)
print("KURAL CIKARIMI")
print("-" * 50)

# Boy kurali
best_boy = 50
min_err_boy = 50
for t in range(50, 100, 2):
    err = sum((X_test[:,0] > t).astype(int) != y_test)
    if err < min_err_boy:
        min_err_boy = err
        best_boy = t

# Kilo kurali
best_kilo = 3.0
min_err_kilo = 50
for t in np.arange(3, 16, 0.5):
    err = sum((X_test[:,1] > t).astype(int) != y_test)
    if err < min_err_kilo:
        min_err_kilo = err
        best_kilo = t

print(f"Boy kurali: Boy > {best_boy} cm ise Grup B -> Hata: {min_err_boy}/50")
print(f"Kilo kurali: Kilo > {best_kilo} kg ise Grup B -> Hata: {min_err_kilo}/50")

# ===================== 7. YENI VERI ILE TEST =====================
print("\n" + "=" * 50)
print("YENI VERI ILE TEST")
print("=" * 50)

def tahmin_et(boy, kilo):
    """Yeni bir ornek icin tahmin yap"""
    yeni = scaler.transform([[boy, kilo]])
    sonuc = best_model.predict(yeni)[0]
    return "Grup A (0)" if sonuc == 0 else "Grup B (1)"

# Ornek tahminler
print("\nOrnek Tahminler:")
print(f"  Boy=60, Kilo=5   -> {tahmin_et(60, 5)}")
print(f"  Boy=80, Kilo=10  -> {tahmin_et(80, 10)}")
print(f"  Boy=95, Kilo=15  -> {tahmin_et(95, 15)}")

print("\n" + "=" * 50)
print("TAMAMLANDI")
print("=" * 50)
