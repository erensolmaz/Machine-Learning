"""
COMP4350 - Assignment: Part A
CART (Classification and Regression Trees) Decision Tree Implementation
Author: Eren Solmaz
Description:
    This module implements the CART decision tree algorithm from scratch.
    It uses the Gini Index as the splitting criterion.
    Only numpy and pandas are used for data handling (no sklearn, etc.).
"""

import numpy as np
import pandas as pd


# =============================================================================
# CART Decision Tree Node
# =============================================================================
class TreeNode:
    """
    Represents a single node in the decision tree.
    
    Attributes:
        feature_index: Index of the feature used for splitting (None for leaf)
        feature_name: Name of the feature used for splitting
        threshold: Threshold value for numerical features
        categories_left: Set of categories that go to the left branch (for nominal features)
        left: Left child node
        right: Right child node
        is_leaf: Whether this node is a leaf node
        predicted_class: The predicted class label for this node (majority class)
        class_distribution: Distribution of classes at this node
        is_nominal: Whether the split feature is nominal
        samples: Number of samples at this node
    """
    def __init__(self):
        self.feature_index = None
        self.feature_name = None
        self.threshold = None
        self.categories_left = None
        self.left = None
        self.right = None
        self.is_leaf = False
        self.predicted_class = None
        self.class_distribution = None
        self.is_nominal = False
        self.samples = 0


# =============================================================================
# Gini Index Calculation
# =============================================================================
def gini_index(groups, classes):
    """
    Calculate the Gini Index for a split.
    
    Gini = sum(p_i * (1 - p_i)) for all classes
    Weighted Gini = sum( (n_group / n_total) * gini_group ) for all groups
    
    Args:
        groups: List of groups (each group is an array of class labels)
        classes: List of unique class labels
    
    Returns:
        Weighted Gini Index value (lower is better)
    """
    # Count total number of instances
    n_total = sum(len(group) for group in groups)
    if n_total == 0:
        return 1.0
    
    gini = 0.0
    for group in groups:
        size = len(group)
        if size == 0:
            continue
        
        score = 0.0
        for cls in classes:
            # Proportion of class c in the group
            proportion = np.sum(group == cls) / size
            score += proportion * proportion
        
        # Weight the group score by its relative size
        gini += (1.0 - score) * (size / n_total)
    
    return gini


# =============================================================================
# Finding the Best Split
# =============================================================================
def find_best_split(X, y, feature_names, nominal_features):
    """
    Find the best split point across all features using Gini Index (CART).
    
    For numerical features: finds the best threshold (binary split: <= threshold vs > threshold)
    For nominal features: finds the best binary partition of categories
    
    Args:
        X: Feature matrix (numpy array)
        y: Target labels (numpy array)
        feature_names: List of feature names
        nominal_features: Set of feature names that are nominal (categorical)
    
    Returns:
        Dictionary with best split information, or None if no valid split found
    """
    n_samples, n_features = X.shape
    classes = np.unique(y)
    
    # If only one class remains, no split needed
    if len(classes) == 1:
        return None
    
    best_gini = 1.0  # Worst possible Gini
    best_split = None
    
    for feature_idx in range(n_features):
        feature_name = feature_names[feature_idx]
        feature_values = X[:, feature_idx]
        
        if feature_name in nominal_features:
            # ---- Nominal Feature: Binary partition of categories ----
            unique_categories = np.unique(feature_values)
            
            if len(unique_categories) <= 1:
                continue  # Can't split on a single category
            
            # For a small number of categories, try all possible binary partitions
            # For larger sets, use a greedy approach
            if len(unique_categories) <= 10:
                # Try all possible binary partitions (2^(n-1) - 1 combinations)
                n_cats = len(unique_categories)
                for i in range(1, 2**(n_cats - 1)):
                    left_cats = set()
                    for j in range(n_cats):
                        if i & (1 << j):
                            left_cats.add(unique_categories[j])
                    
                    # Create left and right groups
                    left_mask = np.array([val in left_cats for val in feature_values])
                    right_mask = ~left_mask
                    
                    if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                        continue
                    
                    left_y = y[left_mask]
                    right_y = y[right_mask]
                    
                    # Calculate Gini index for this split
                    g = gini_index([left_y, right_y], classes)
                    
                    if g < best_gini:
                        best_gini = g
                        best_split = {
                            'feature_index': feature_idx,
                            'feature_name': feature_name,
                            'is_nominal': True,
                            'categories_left': left_cats,
                            'threshold': None,
                            'gini': g
                        }
            else:
                # Greedy approach for many categories:
                # Sort categories by proportion of the most frequent class
                # Then try splits along this ordering
                cat_class_proportions = []
                for cat in unique_categories:
                    mask = feature_values == cat
                    if np.sum(mask) > 0:
                        # Use proportion of first class as sorting key
                        prop = np.sum(y[mask] == classes[0]) / np.sum(mask)
                        cat_class_proportions.append((cat, prop))
                
                # Sort by proportion
                cat_class_proportions.sort(key=lambda x: x[1])
                sorted_cats = [c[0] for c in cat_class_proportions]
                
                for split_point in range(1, len(sorted_cats)):
                    left_cats = set(sorted_cats[:split_point])
                    
                    left_mask = np.array([val in left_cats for val in feature_values])
                    right_mask = ~left_mask
                    
                    if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                        continue
                    
                    left_y = y[left_mask]
                    right_y = y[right_mask]
                    
                    g = gini_index([left_y, right_y], classes)
                    
                    if g < best_gini:
                        best_gini = g
                        best_split = {
                            'feature_index': feature_idx,
                            'feature_name': feature_name,
                            'is_nominal': True,
                            'categories_left': left_cats,
                            'threshold': None,
                            'gini': g
                        }
        else:
            # ---- Numerical Feature: Find best threshold ----
            # Sort unique values and try midpoints as thresholds
            unique_values = np.unique(feature_values)
            
            if len(unique_values) <= 1:
                continue
            
            # Try midpoints between consecutive sorted unique values
            for i in range(len(unique_values) - 1):
                threshold = (unique_values[i] + unique_values[i + 1]) / 2.0
                
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                
                left_y = y[left_mask]
                right_y = y[right_mask]
                
                g = gini_index([left_y, right_y], classes)
                
                if g < best_gini:
                    best_gini = g
                    best_split = {
                        'feature_index': feature_idx,
                        'feature_name': feature_name,
                        'is_nominal': False,
                        'categories_left': None,
                        'threshold': threshold,
                        'gini': g
                    }
    
    return best_split


# =============================================================================
# Building the Decision Tree (Recursive)
# =============================================================================
def build_tree(X, y, feature_names, nominal_features, depth=0, max_depth=None):
    """
    Recursively build a CART decision tree.
    
    Stops splitting when:
        - All samples belong to the same class (pure node)
        - No valid split can be found
        - Maximum depth is reached (if specified)
    
    Args:
        X: Feature matrix
        y: Target labels
        feature_names: List of feature names
        nominal_features: Set of nominal feature names
        depth: Current depth of the tree
        max_depth: Maximum allowed depth (None = unlimited)
    
    Returns:
        TreeNode: Root node of the (sub)tree
    """
    node = TreeNode()
    node.samples = len(y)
    
    # Calculate class distribution at this node
    classes, counts = np.unique(y, return_counts=True)
    node.class_distribution = dict(zip(classes, counts))
    
    # Predicted class = majority class
    node.predicted_class = classes[np.argmax(counts)]
    
    # Check stopping conditions
    # 1. All samples belong to one class
    if len(classes) == 1:
        node.is_leaf = True
        return node
    
    # 2. Maximum depth reached
    if max_depth is not None and depth >= max_depth:
        node.is_leaf = True
        return node
    
    # 3. No samples left
    if len(y) == 0:
        node.is_leaf = True
        return node
    
    # Find the best split
    best_split = find_best_split(X, y, feature_names, nominal_features)
    
    # 4. No valid split found
    if best_split is None:
        node.is_leaf = True
        return node
    
    # Apply the best split
    node.feature_index = best_split['feature_index']
    node.feature_name = best_split['feature_name']
    node.is_nominal = best_split['is_nominal']
    node.threshold = best_split['threshold']
    node.categories_left = best_split['categories_left']
    
    feature_values = X[:, node.feature_index]
    
    if node.is_nominal:
        left_mask = np.array([val in node.categories_left for val in feature_values])
    else:
        left_mask = feature_values <= node.threshold
    
    right_mask = ~left_mask
    
    # Recursively build left and right subtrees
    node.left = build_tree(X[left_mask], y[left_mask], feature_names, nominal_features, depth + 1, max_depth)
    node.right = build_tree(X[right_mask], y[right_mask], feature_names, nominal_features, depth + 1, max_depth)
    
    return node


# =============================================================================
# Prediction
# =============================================================================
def predict_single(node, sample, feature_names):
    """
    Predict the class for a single sample by traversing the tree.
    
    Args:
        node: Current node in the tree
        sample: Feature values for a single instance
        feature_names: List of feature names
    
    Returns:
        Predicted class label
    """
    # If we've reached a leaf, return the predicted class
    if node.is_leaf:
        return node.predicted_class
    
    # Get the value of the splitting feature
    feature_val = sample[node.feature_index]
    
    # Determine which branch to follow
    if node.is_nominal:
        if feature_val in node.categories_left:
            return predict_single(node.left, sample, feature_names)
        else:
            return predict_single(node.right, sample, feature_names)
    else:
        if feature_val <= node.threshold:
            return predict_single(node.left, sample, feature_names)
        else:
            return predict_single(node.right, sample, feature_names)


def predict(node, X, feature_names):
    """
    Predict classes for multiple samples.
    
    Args:
        node: Root node of the decision tree
        X: Feature matrix (numpy array)
        feature_names: List of feature names
    
    Returns:
        Array of predicted class labels
    """
    predictions = []
    for i in range(len(X)):
        pred = predict_single(node, X[i], feature_names)
        predictions.append(pred)
    return np.array(predictions)


# =============================================================================
# Performance Metrics (Multi-class: macro-averaged, one-vs-rest)
# =============================================================================
def calculate_metrics(y_true, y_pred):
    """
    Calculate performance metrics for multi-class classification.
    Uses One-vs-Rest (OvR) approach and macro averaging.
    
    Metrics computed:
        - Accuracy
        - TP Rate (Recall) - macro averaged
        - TN Rate (Specificity) - macro averaged
        - Precision - macro averaged
        - F-Score - macro averaged
        - Total TP and TN counts
    
    Args:
        y_true: True class labels
        y_pred: Predicted class labels
    
    Returns:
        Dictionary of metric names to values
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n = len(y_true)
    
    # Overall accuracy
    accuracy = np.sum(y_true == y_pred) / n
    
    # Per-class metrics using One-vs-Rest
    total_tp = 0
    total_tn = 0
    recall_list = []
    tn_rate_list = []
    precision_list = []
    
    for cls in classes:
        # True Positives: predicted as cls and actually cls
        tp = np.sum((y_pred == cls) & (y_true == cls))
        # True Negatives: predicted as NOT cls and actually NOT cls
        tn = np.sum((y_pred != cls) & (y_true != cls))
        # False Positives: predicted as cls but actually NOT cls
        fp = np.sum((y_pred == cls) & (y_true != cls))
        # False Negatives: predicted as NOT cls but actually cls
        fn = np.sum((y_pred != cls) & (y_true == cls))
        
        total_tp += tp
        total_tn += tn
        
        # Recall (TP Rate) = TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recall_list.append(recall)
        
        # TN Rate (Specificity) = TN / (TN + FP)
        tn_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        tn_rate_list.append(tn_rate)
        
        # Precision = TP / (TP + FP)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        precision_list.append(prec)
    
    # Macro-averaged metrics
    avg_recall = np.mean(recall_list)
    avg_tn_rate = np.mean(tn_rate_list)
    avg_precision = np.mean(precision_list)
    
    # F-Score (macro-averaged)
    f_score = (2 * avg_precision * avg_recall / (avg_precision + avg_recall)
               if (avg_precision + avg_recall) > 0 else 0.0)
    
    return {
        'Accuracy': round(accuracy, 3),
        'TP Rate (Recall)': round(avg_recall, 3),
        'TN Rate': round(avg_tn_rate, 3),
        'Precision': round(avg_precision, 3),
        'F-Score': round(f_score, 3),
        'Total Number of TP': int(total_tp),
        'Total Number of TN': int(total_tn)
    }


def print_metrics(metrics, title="Results"):
    """Print formatted performance metrics."""
    print(f"\n{title}:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


# =============================================================================
# Tree Visualization (Text-based + Graphical)
# =============================================================================
def print_tree(node, indent="", is_left=True, condition="Root"):
    """
    Print a text-based representation of the decision tree.
    
    Args:
        node: Current tree node
        indent: Current indentation string
        is_left: Whether this is a left child
        condition: Description of the condition leading to this node
    """
    if node is None:
        return
    
    connector = "├── " if is_left else "└── "
    
    if node.is_leaf:
        print(f"{indent}{connector}[{condition}] → Class: {node.predicted_class} "
              f"(samples={node.samples}, dist={node.class_distribution})")
    else:
        print(f"{indent}{connector}[{condition}]")
        
        if node.is_nominal:
            # Show which categories go left
            left_cats_str = ", ".join(str(c) for c in sorted(node.categories_left))
            left_cond = f"{node.feature_name} in {{{left_cats_str}}}"
            right_cond = f"{node.feature_name} NOT in {{{left_cats_str}}}"
        else:
            left_cond = f"{node.feature_name} <= {node.threshold}"
            right_cond = f"{node.feature_name} > {node.threshold}"
        
        new_indent = indent + ("│   " if is_left else "    ")
        print_tree(node.left, new_indent, True, left_cond)
        print_tree(node.right, new_indent, False, right_cond)


def get_tree_depth(node):
    """Calculate the maximum depth of the tree."""
    if node is None or node.is_leaf:
        return 0
    return 1 + max(get_tree_depth(node.left), get_tree_depth(node.right))


def count_nodes(node):
    """Count total number of nodes in the tree."""
    if node is None:
        return 0
    if node.is_leaf:
        return 1
    return 1 + count_nodes(node.left) + count_nodes(node.right)


def draw_tree(node, filename="decision_tree.png"):
    """
    Draw the decision tree graphically using matplotlib and save as image.
    Uses a horizontal layout for better readability with deep trees.
    
    Args:
        node: Root node of the decision tree
        filename: Output filename for the image
    """
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    # Collect all node positions using a layout algorithm
    positions = {}
    labels = {}
    edges = []
    edge_labels = {}
    node_colors = {}
    node_id_counter = [0]
    
    # Color mapping for classes
    class_colors = {
        'low': '#66c2a5',
        'medium': '#fc8d62',
        'high': '#8da0cb',
        'very high': '#e78ac3'
    }
    
    def assign_positions(tree_node, depth=0, pos_counter=[0]):
        """Assign positions to each node using in-order traversal."""
        if tree_node is None:
            return
        
        current_id = node_id_counter[0]
        node_id_counter[0] += 1
        
        # Process left subtree first
        left_id = None
        right_id = None
        
        if not tree_node.is_leaf and tree_node.left is not None:
            left_id = node_id_counter[0]
            assign_positions(tree_node.left, depth + 1, pos_counter)
        
        # Assign position to current node (in-order)
        x_pos = pos_counter[0]
        pos_counter[0] += 1
        positions[current_id] = (x_pos, -depth)
        
        # Create label
        if tree_node.is_leaf:
            labels[current_id] = f"{tree_node.predicted_class}\n(n={tree_node.samples})"
            node_colors[current_id] = class_colors.get(tree_node.predicted_class, '#cccccc')
        else:
            if tree_node.is_nominal:
                labels[current_id] = f"{tree_node.feature_name}\n(n={tree_node.samples})"
            else:
                labels[current_id] = f"{tree_node.feature_name}\n≤ {tree_node.threshold}\n(n={tree_node.samples})"
            node_colors[current_id] = '#ffffff'
        
        # Process right subtree
        if not tree_node.is_leaf and tree_node.right is not None:
            right_id = node_id_counter[0]
            assign_positions(tree_node.right, depth + 1, pos_counter)
        
        # Add edges
        if left_id is not None:
            edges.append((current_id, left_id))
            if tree_node.is_nominal:
                cats = sorted(tree_node.categories_left)
                if len(cats) > 3:
                    edge_labels[(current_id, left_id)] = f"in {{{cats[0]},...}}"
                else:
                    edge_labels[(current_id, left_id)] = f"in {{{', '.join(str(c) for c in cats)}}}"
            else:
                edge_labels[(current_id, left_id)] = "Yes"
        if right_id is not None:
            edges.append((current_id, right_id))
            if tree_node.is_nominal:
                edge_labels[(current_id, right_id)] = "No"
            else:
                edge_labels[(current_id, right_id)] = "No"
    
    assign_positions(node)
    
    # Calculate figure size based on tree dimensions
    n_nodes = len(positions)
    tree_depth = get_tree_depth(node)
    
    fig_width = max(20, n_nodes * 1.2)
    fig_height = max(10, tree_depth * 2.5)
    
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
    
    # Draw edges
    for (parent_id, child_id) in edges:
        px, py = positions[parent_id]
        cx, cy = positions[child_id]
        ax.plot([px, cx], [py, cy], 'k-', linewidth=0.8, alpha=0.6)
        
        # Edge label
        if (parent_id, child_id) in edge_labels:
            mid_x = (px + cx) / 2
            mid_y = (py + cy) / 2
            ax.text(mid_x, mid_y, edge_labels[(parent_id, child_id)],
                    fontsize=5, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8))
    
    # Draw nodes
    for nid, (x, y) in positions.items():
        color = node_colors.get(nid, '#ffffff')
        is_leaf = color != '#ffffff'
        
        bbox_props = dict(
            boxstyle='round,pad=0.4',
            facecolor=color,
            edgecolor='black',
            linewidth=1.5 if is_leaf else 0.8,
            alpha=0.9
        )
        
        ax.text(x, y, labels[nid],
                fontsize=5, ha='center', va='center',
                bbox=bbox_props)
    
    # Legend
    legend_patches = [mpatches.Patch(color=color, label=cls) 
                      for cls, color in class_colors.items()]
    ax.legend(handles=legend_patches, loc='upper left', fontsize=10, title='Classes')
    
    ax.set_xlim(-1, max(x for x, y in positions.values()) + 1)
    ax.set_ylim(min(y for x, y in positions.values()) - 1, 1)
    ax.axis('off')
    ax.set_title('CART Decision Tree (Fully Grown)', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nDecision tree graph saved to: {filename}")


# =============================================================================
# Main Execution
# =============================================================================
if __name__ == "__main__":
    # ---- Load Data ----
    print("=" * 60)
    print("COMP4350 - Part A: CART Decision Tree")
    print("=" * 60)
    
    train_df = pd.read_excel("X_train.xlsx")
    test_df = pd.read_excel("X_test.xlsx")
    
    print(f"\nTraining data: {train_df.shape[0]} instances, {train_df.shape[1] - 1} features")
    print(f"Test data: {test_df.shape[0]} instances")
    
    # ---- Prepare Data ----
    # Identify the target column
    target_col = "Sınıf"  # Class column in the dataset
    feature_cols = [col for col in train_df.columns if col != target_col]
    
    print(f"Features: {feature_cols}")
    print(f"Target: {target_col}")
    print(f"Classes: {train_df[target_col].unique()}")
    
    # Identify nominal (categorical) features
    # 'Neighborhood' is nominal; the others are numerical
    nominal_features = set()
    for col in feature_cols:
        if train_df[col].dtype == 'object':
            nominal_features.add(col)
    
    print(f"Nominal features: {nominal_features}")
    print(f"Numerical features: {set(feature_cols) - nominal_features}")
    
    # Convert to numpy arrays
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    # ---- Build the Decision Tree ----
    print("\nBuilding CART Decision Tree...")
    tree_root = build_tree(X_train, y_train, feature_cols, nominal_features)
    
    tree_depth = get_tree_depth(tree_root)
    n_nodes = count_nodes(tree_root)
    print(f"Tree depth: {tree_depth}")
    print(f"Total nodes: {n_nodes}")
    
    # ---- Print Tree Structure (first few levels) ----
    print("\n" + "=" * 60)
    print("Decision Tree Structure:")
    print("=" * 60)
    print_tree(tree_root, condition="Root")
    
    # ---- Predictions ----
    print("\n" + "=" * 60)
    print("Performance Evaluation")
    print("=" * 60)
    
    # Train predictions
    y_train_pred = predict(tree_root, X_train, feature_cols)
    train_metrics = calculate_metrics(y_train, y_train_pred)
    
    # Test predictions
    y_test_pred = predict(tree_root, X_test, feature_cols)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    
    # ---- Print Results ----
    print_metrics(train_metrics, "Train Results")
    print_metrics(test_metrics, "Test Results")
    
    # ---- Draw Tree ----
    print("\nDrawing decision tree graph...")
    draw_tree(tree_root, "decision_tree.png")
    
    # ---- Save Report ----
    report_lines = [
        "=" * 60,
        "COMP4350 - Part A: CART Decision Tree Report",
        "=" * 60,
        "",
        f"Algorithm: CART (Gini Index)",
        f"Training instances: {len(y_train)}",
        f"Test instances: {len(y_test)}",
        f"Number of features: {len(feature_cols)}",
        f"Features: {', '.join(feature_cols)}",
        f"Classes: {', '.join(np.unique(y_train))}",
        f"Tree depth: {tree_depth}",
        f"Total nodes: {n_nodes}",
        "",
        "Train Results:",
        f"  Accuracy: {train_metrics['Accuracy']}",
        f"  TP Rate (Recall): {train_metrics['TP Rate (Recall)']}",
        f"  TN Rate: {train_metrics['TN Rate']}",
        f"  Precision: {train_metrics['Precision']}",
        f"  F-Score: {train_metrics['F-Score']}",
        f"  Total Number of TP: {train_metrics['Total Number of TP']}",
        f"  Total Number of TN: {train_metrics['Total Number of TN']}",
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
        "Decision tree graph saved as: decision_tree.png"
    ]
    
    with open("report_part_a.txt", "w") as f:
        f.write("\n".join(report_lines))
    
    print("\nReport saved to: report_part_a.txt")
    print("\nPart A completed successfully!")
