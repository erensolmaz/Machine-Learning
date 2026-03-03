"""
COMP4350 - Assignment: Part B
Random Forest Implementation (using Random Subspace Method)
Author: Eren Solmaz
Description:
    This module implements a Random Forest algorithm from scratch,
    using the CART decision tree from Part A.
    The Random Subspace Method is used: each tree is trained on a 
    random subset of features (not all features).
    Only numpy and pandas are used (no sklearn, etc.).
"""

import numpy as np
import pandas as pd
from decision_tree import (
    build_tree, predict, calculate_metrics, print_metrics
)


# =============================================================================
# Random Forest Implementation
# =============================================================================
class RandomForest:
    """
    Random Forest classifier using Random Subspace Method.
    
    Each tree in the forest is trained on a random subset of features
    (random subspace), and the final prediction is made by majority voting.
    
    Attributes:
        n_trees: Number of decision trees in the forest
        max_features: Number of features to randomly select for each tree
        trees: List of trained decision trees
        feature_subsets: List of feature subsets used by each tree
        nominal_features: Set of nominal (categorical) feature names
        feature_names: List of all feature names
    """
    
    def __init__(self, n_trees=50, max_features=None, random_state=42):
        """
        Initialize the Random Forest.
        
        Args:
            n_trees: Number of trees (must be between 15 and 100)
            max_features: Number of features to select for each tree.
                          If None, defaults to sqrt(n_features) rounded up.
            random_state: Random seed for reproducibility
        """
        # Enforce the constraint: at least 15, at most 100 trees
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
    
    def fit(self, X, y, feature_names, nominal_features):
        """
        Train the random forest by building multiple decision trees,
        each on a random subspace of features.
        
        Random Subspace Method:
            1. For each tree, randomly select a subset of features
            2. Train the tree using only those features
            3. Store the tree and the feature subset
        
        Args:
            X: Training feature matrix (numpy array)
            y: Training target labels (numpy array)
            feature_names: List of feature names
            nominal_features: Set of nominal feature names
        """
        self.feature_names = feature_names
        self.nominal_features = nominal_features
        n_features = len(feature_names)
        
        # Determine number of features per tree
        if self.max_features is None:
            # Default: use sqrt(n_features), at least 2 features
            self.max_features = max(2, int(np.ceil(np.sqrt(n_features))))
        
        # Ensure max_features doesn't exceed total features
        self.max_features = min(self.max_features, n_features)
        
        print(f"\nRandom Forest Configuration:")
        print(f"  Number of trees: {self.n_trees}")
        print(f"  Features per tree: {self.max_features} out of {n_features}")
        print(f"  Random seed: {self.random_state}")
        
        # Set random seed for reproducibility
        rng = np.random.RandomState(self.random_state)
        
        self.trees = []
        self.feature_subsets = []
        self.feature_indices = []
        
        for i in range(self.n_trees):
            # Step 1: Randomly select a subset of feature indices
            selected_indices = sorted(rng.choice(
                n_features, size=self.max_features, replace=False
            ))
            
            # Get the names and nominal status of selected features
            selected_names = [feature_names[idx] for idx in selected_indices]
            selected_nominal = nominal_features.intersection(set(selected_names))
            
            # Step 2: Extract the subspace (only selected features)
            X_subspace = X[:, selected_indices]
            
            # Step 3: Build a decision tree on this subspace
            tree = build_tree(X_subspace, y, selected_names, selected_nominal)
            
            self.trees.append(tree)
            self.feature_subsets.append(selected_names)
            self.feature_indices.append(selected_indices)
            
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  Tree {i + 1}/{self.n_trees} trained "
                      f"(features: {selected_names})")
        
        print(f"\nRandom Forest training complete! ({self.n_trees} trees)")
    
    def predict(self, X):
        """
        Predict classes using majority voting across all trees.
        
        For each sample:
            1. Each tree predicts using its own feature subspace
            2. The final class is determined by majority vote
        
        Args:
            X: Feature matrix (numpy array, all features)
        
        Returns:
            Array of predicted class labels
        """
        n_samples = X.shape[0]
        all_predictions = []
        
        # Get predictions from each tree
        for i, tree in enumerate(self.trees):
            # Extract only the features used by this tree
            X_subspace = X[:, self.feature_indices[i]]
            selected_names = self.feature_subsets[i]
            
            # Get predictions from this tree
            preds = predict(tree, X_subspace, selected_names)
            all_predictions.append(preds)
        
        # Majority voting
        all_predictions = np.array(all_predictions)  # shape: (n_trees, n_samples)
        final_predictions = []
        
        for j in range(n_samples):
            # Get all votes for this sample
            votes = all_predictions[:, j]
            
            # Find the class with the most votes
            unique_classes, counts = np.unique(votes, return_counts=True)
            majority_class = unique_classes[np.argmax(counts)]
            final_predictions.append(majority_class)
        
        return np.array(final_predictions)


# =============================================================================
# Main Execution
# =============================================================================
if __name__ == "__main__":
    # ---- Load Data ----
    print("=" * 60)
    print("COMP4350 - Part B: Random Forest (Random Subspace Method)")
    print("=" * 60)
    
    train_df = pd.read_excel("X_train.xlsx")
    test_df = pd.read_excel("X_test.xlsx")
    
    print(f"\nTraining data: {train_df.shape[0]} instances")
    print(f"Test data: {test_df.shape[0]} instances")
    
    # ---- Prepare Data ----
    target_col = "Sınıf"
    feature_cols = [col for col in train_df.columns if col != target_col]
    
    # Identify nominal features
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
    
    # ---- Build Random Forest ----
    # Using 50 trees with random subspace method
    # max_features = 3 (out of 4) -> each tree gets 3 random features
    rf = RandomForest(n_trees=50, max_features=3, random_state=42)
    rf.fit(X_train, y_train, feature_cols, nominal_features)
    
    # ---- Test Predictions ----
    print("\n" + "=" * 60)
    print("Performance Evaluation (Test Set Only)")
    print("=" * 60)
    
    y_test_pred = rf.predict(X_test)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    print_metrics(test_metrics, "Test Results")
    
    # ---- Save Report ----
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
