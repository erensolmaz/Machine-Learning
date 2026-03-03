# COMP4350 - Odev Part B
# Random Forest - Random Subspace Method kullanarak
# Part A'daki CART agacini temel alarak
# Eren Solmaz

import numpy as np
import pandas as pd
from decision_tree import (
    build_tree, predict, calculate_metrics, print_metrics
)


# random forest sinifi
class RandomForest:
    
    def __init__(self, n_trees=50, max_features=None, random_state=42):
        # odevde en az 15 en fazla 100 agac deniyor
        if n_trees < 15:
            n_trees = 15
            print(f"Warning: n_trees increased to minimum of 15")
        if n_trees > 100:
            n_trees = 100
            print(f"Warning: n_trees decreased to maximum of 100")
        
        self.n_trees = n_trees
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_subsets = []
        self.feature_indices = []
        self.nominal_features = set()
        self.feature_names = []
    
    # random forest egitimi
    # her agac icin rastgele feature alt kumesi sec (random subspace)
    # o alt kumede CART agaci olustur
    def fit(self, X, y, feature_names, nominal_features):
        self.feature_names = feature_names
        self.nominal_features = nominal_features
        n_features = len(feature_names)
        
        # her agac icin kac feature kullanilacak
        if self.max_features is None:
            # varsayilan: sqrt(n_features), en az 2
            self.max_features = max(2, int(np.ceil(np.sqrt(n_features))))
        
        self.max_features = min(self.max_features, n_features)
        
        print(f"\nRandom Forest Configuration:")
        print(f"  Number of trees: {self.n_trees}")
        print(f"  Features per tree: {self.max_features} out of {n_features}")
        print(f"  Random seed: {self.random_state}")
        
        rng = np.random.RandomState(self.random_state)
        
        self.trees = []
        self.feature_subsets = []
        self.feature_indices = []
        
        for i in range(self.n_trees):
            # rastgele feature indexleri sec
            selected_indices = sorted(rng.choice(
                n_features, size=self.max_features, replace=False
            ))
            
            selected_names = [feature_names[idx] for idx in selected_indices]
            selected_nominal = nominal_features.intersection(set(selected_names))
            
            # sadece secilen featurelarla alt uzay olustur
            X_subspace = X[:, selected_indices]
            
            # bu alt uzayda karar agaci olustur
            tree = build_tree(X_subspace, y, selected_names, selected_nominal)
            
            self.trees.append(tree)
            self.feature_subsets.append(selected_names)
            self.feature_indices.append(selected_indices)
            
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  Tree {i + 1}/{self.n_trees} trained "
                      f"(features: {selected_names})")
        
        print(f"\nRandom Forest training complete! ({self.n_trees} trees)")
    
    # tahmin - her agacin oyunu al, cogunluk oyu ile karar ver
    def predict(self, X):
        n_samples = X.shape[0]
        all_predictions = []
        
        for i, tree in enumerate(self.trees):
            # bu agacin kullandigi featurelari al
            X_subspace = X[:, self.feature_indices[i]]
            selected_names = self.feature_subsets[i]
            
            preds = predict(tree, X_subspace, selected_names)
            all_predictions.append(preds)
        
        # cogunluk oyu (majority voting)
        all_predictions = np.array(all_predictions)
        final_predictions = []
        
        for j in range(n_samples):
            votes = all_predictions[:, j]
            unique_classes, counts = np.unique(votes, return_counts=True)
            majority_class = unique_classes[np.argmax(counts)]
            final_predictions.append(majority_class)
        
        return np.array(final_predictions)


# ============ ANA PROGRAM ============
if __name__ == "__main__":
    print("=" * 60)
    print("COMP4350 - Part B: Random Forest (Random Subspace Method)")
    print("=" * 60)
    
    # verileri oku
    train_df = pd.read_excel("X_train.xlsx")
    test_df = pd.read_excel("X_test.xlsx")
    
    print(f"\nTraining data: {train_df.shape[0]} instances")
    print(f"Test data: {test_df.shape[0]} instances")
    
    target_col = "Sınıf"
    feature_cols = [col for col in train_df.columns if col != target_col]
    
    # kategorik featurelari belirle
    nominal_features = set()
    for col in feature_cols:
        if train_df[col].dtype == 'object':
            nominal_features.add(col)
    
    print(f"Features: {feature_cols}")
    print(f"Nominal features: {nominal_features}")
    
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    # 50 agacli random forest olustur
    # her agac 4 featuredan 3 tanesini rastgele seciyor
    rf = RandomForest(n_trees=50, max_features=3, random_state=42)
    rf.fit(X_train, y_train, feature_cols, nominal_features)
    
    # sadece test sonuclari (odevde oyle isteniyor)
    print("\n" + "=" * 60)
    print("Performance Evaluation (Test Set Only)")
    print("=" * 60)
    
    y_test_pred = rf.predict(X_test)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    print_metrics(test_metrics, "Test Results")
    
    # raporu dosyaya kaydet
    report_lines = [
        "=" * 60,
        "COMP4350 - Part B: Random Forest Report",
        "=" * 60,
        "",
        f"Algorithm: Random Forest with Random Subspace Method",
        f"Base classifier: CART Decision Tree (Gini Index)",
        f"Number of trees: {rf.n_trees}",
        f"Features per tree: {rf.max_features} out of {len(feature_cols)}",
        f"Training instances: {len(y_train)}",
        f"Test instances: {len(y_test)}",
        "",
        "Feature subsets used by each tree:",
    ]
    
    for i, subset in enumerate(rf.feature_subsets):
        report_lines.append(f"  Tree {i + 1}: {subset}")
    
    report_lines.extend([
        "",
        "Test Results:",
        f"  Accuracy: {test_metrics['Accuracy']}",
        f"  TP Rate (Recall): {test_metrics['TP Rate (Recall)']}",
        f"  TN Rate: {test_metrics['TN Rate']}",
        f"  Precision: {test_metrics['Precision']}",
        f"  F-Score: {test_metrics['F-Score']}",
        f"  Total Number of TP: {test_metrics['Total Number of TP']}",
        f"  Total Number of TN: {test_metrics['Total Number of TN']}",
        "",
        "Note: Metrics are macro-averaged across all classes (One-vs-Rest).",
        "Note: Final predictions are determined by majority voting across all trees."
    ])
    
    with open("report_part_b.txt", "w") as f:
        f.write("\n".join(report_lines))
    
    print(f"\nReport saved to: report_part_b.txt")
    print("\nPart B completed successfully!")
