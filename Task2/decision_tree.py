# COMP4350 - Odev Part A
# CART Decision Tree - Gini Index kullanarak
# Eren Solmaz

import numpy as np
import pandas as pd


# agac dugumu icin class
class TreeNode:
    def __init__(self):
        self.feature_index = None
        self.feature_name = None
        self.threshold = None          # sayisal feature icin esik deger
        self.categories_left = None    # kategorik feature icin sol dala gidecek kategoriler
        self.left = None
        self.right = None
        self.is_leaf = False
        self.predicted_class = None
        self.class_distribution = None
        self.is_nominal = False
        self.samples = 0


# gini index hesaplama
# gini = toplam(p_i * (1 - p_i)) her sinif icin
# agirlikli gini = her grup icin (grup_boyutu / toplam) * gini_grup
def gini_index(groups, classes):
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
            proportion = np.sum(group == cls) / size
            score += proportion * proportion
        
        # grubun agirligini ekle
        gini += (1.0 - score) * (size / n_total)
    
    return gini


# en iyi bolme noktasini bul
# sayisal featurelar icin: en iyi threshold (esik degeri) bul
# kategorik featurelar icin: en iyi ikili ayrim bul
def find_best_split(X, y, feature_names, nominal_features):
    n_samples, n_features = X.shape
    classes = np.unique(y)
    
    # tek sinif kaldiysa bolmeye gerek yok
    if len(classes) == 1:
        return None
    
    best_gini = 1.0
    best_split = None
    
    for feature_idx in range(n_features):
        feature_name = feature_names[feature_idx]
        feature_values = X[:, feature_idx]
        
        if feature_name in nominal_features:
            # kategorik feature icin ikili ayrim yap
            unique_categories = np.unique(feature_values)
            
            if len(unique_categories) <= 1:
                continue
            
            # az kategori varsa tum kombinasyonlari dene
            if len(unique_categories) <= 10:
                n_cats = len(unique_categories)
                # 2^(n-1) - 1 tane kombinasyon var
                for i in range(1, 2**(n_cats - 1)):
                    left_cats = set()
                    for j in range(n_cats):
                        if i & (1 << j):
                            left_cats.add(unique_categories[j])
                    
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
                # cok fazla kategori varsa greedy yaklasim kullan
                # kategorileri ilk sinifin oranina gore sirala
                cat_class_proportions = []
                for cat in unique_categories:
                    mask = feature_values == cat
                    if np.sum(mask) > 0:
                        prop = np.sum(y[mask] == classes[0]) / np.sum(mask)
                        cat_class_proportions.append((cat, prop))
                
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
            # sayisal feature icin en iyi esik degerini bul
            unique_values = np.unique(feature_values)
            
            if len(unique_values) <= 1:
                continue
            
            # ardisik degerler arasindaki orta noktalari dene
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


# agaci recursive olarak olustur
# durma kosullari: tum ornekler ayni sinifta, gecerli bolme yok, max derinlige ulasildi
def build_tree(X, y, feature_names, nominal_features, depth=0, max_depth=None):
    node = TreeNode()
    node.samples = len(y)
    
    # bu dugumde sinif dagilimi
    classes, counts = np.unique(y, return_counts=True)
    node.class_distribution = dict(zip(classes, counts))
    
    # cogunluk sinifi tahmin olarak atanir
    node.predicted_class = classes[np.argmax(counts)]
    
    # durma kosulu 1: tek sinif kaldi
    if len(classes) == 1:
        node.is_leaf = True
        return node
    
    # durma kosulu 2: max derinlik
    if max_depth is not None and depth >= max_depth:
        node.is_leaf = True
        return node
    
    # durma kosulu 3: ornek kalmadi
    if len(y) == 0:
        node.is_leaf = True
        return node
    
    # en iyi bolmeyi bul
    best_split = find_best_split(X, y, feature_names, nominal_features)
    
    # durma kosulu 4: gecerli bolme yok
    if best_split is None:
        node.is_leaf = True
        return node
    
    # bolmeyi uygula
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
    
    # sol ve sag alt agaclari olustur
    node.left = build_tree(X[left_mask], y[left_mask], feature_names, nominal_features, depth + 1, max_depth)
    node.right = build_tree(X[right_mask], y[right_mask], feature_names, nominal_features, depth + 1, max_depth)
    
    return node


# tek bir ornek icin tahmin yap - agacta asagiya dogru ilerle
def predict_single(node, sample, feature_names):
    if node.is_leaf:
        return node.predicted_class
    
    feature_val = sample[node.feature_index]
    
    # hangi dala gidecegimize karar ver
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


# birden fazla ornek icin tahmin
def predict(node, X, feature_names):
    predictions = []
    for i in range(len(X)):
        pred = predict_single(node, X[i], feature_names)
        predictions.append(pred)
    return np.array(predictions)


# performans metrikleri hesapla
# multi-class oldugu icin one-vs-rest yaklasimi ile macro ortalama aliyoruz
def calculate_metrics(y_true, y_pred):
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n = len(y_true)
    
    accuracy = np.sum(y_true == y_pred) / n
    
    total_tp = 0
    total_tn = 0
    recall_list = []
    tn_rate_list = []
    precision_list = []
    
    for cls in classes:
        tp = np.sum((y_pred == cls) & (y_true == cls))
        tn = np.sum((y_pred != cls) & (y_true != cls))
        fp = np.sum((y_pred == cls) & (y_true != cls))
        fn = np.sum((y_pred != cls) & (y_true == cls))
        
        total_tp += tp
        total_tn += tn
        
        # recall = TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recall_list.append(recall)
        
        # specificity = TN / (TN + FP)
        tn_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        tn_rate_list.append(tn_rate)
        
        # precision = TP / (TP + FP)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        precision_list.append(prec)
    
    # macro ortalama al
    avg_recall = np.mean(recall_list)
    avg_tn_rate = np.mean(tn_rate_list)
    avg_precision = np.mean(precision_list)
    
    # f-score hesapla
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
    print(f"\n{title}:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


# agaci text olarak yazdir
def print_tree(node, indent="", is_left=True, condition="Root"):
    if node is None:
        return
    
    connector = "├── " if is_left else "└── "
    
    if node.is_leaf:
        print(f"{indent}{connector}[{condition}] → Class: {node.predicted_class} "
              f"(samples={node.samples}, dist={node.class_distribution})")
    else:
        print(f"{indent}{connector}[{condition}]")
        
        if node.is_nominal:
            left_cats_str = ", ".join(str(c) for c in sorted(node.categories_left))
            left_cond = f"{node.feature_name} in {{{left_cats_str}}}"
            right_cond = f"{node.feature_name} NOT in {{{left_cats_str}}}"
        else:
            left_cond = f"{node.feature_name} <= {node.threshold}"
            right_cond = f"{node.feature_name} > {node.threshold}"
        
        new_indent = indent + ("│   " if is_left else "    ")
        print_tree(node.left, new_indent, True, left_cond)
        print_tree(node.right, new_indent, False, right_cond)


# agac derinligini hesapla
def get_tree_depth(node):
    if node is None or node.is_leaf:
        return 0
    return 1 + max(get_tree_depth(node.left), get_tree_depth(node.right))


# toplam dugum sayisi
def count_nodes(node):
    if node is None:
        return 0
    if node.is_leaf:
        return 1
    return 1 + count_nodes(node.left) + count_nodes(node.right)


# agaci gorsel olarak ciz ve kaydet
# matplotlib kullanarak png formatinda kaydediyor
def draw_tree(node, filename="decision_tree.png"):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    positions = {}
    labels = {}
    edges = []
    edge_labels = {}
    node_colors = {}
    node_id_counter = [0]
    
    # her sinif icin renk belirle
    class_colors = {
        'low': '#66c2a5',
        'medium': '#fc8d62',
        'high': '#8da0cb',
        'very high': '#e78ac3'
    }
    
    # dugumlere pozisyon ata (in-order traversal ile)
    def assign_positions(tree_node, depth=0, pos_counter=[0]):
        if tree_node is None:
            return
        
        current_id = node_id_counter[0]
        node_id_counter[0] += 1
        
        left_id = None
        right_id = None
        
        # once sol alt agaci isle
        if not tree_node.is_leaf and tree_node.left is not None:
            left_id = node_id_counter[0]
            assign_positions(tree_node.left, depth + 1, pos_counter)
        
        # simdiki dugumun pozisyonu
        x_pos = pos_counter[0]
        pos_counter[0] += 1
        positions[current_id] = (x_pos, -depth)
        
        # dugum etiketi
        if tree_node.is_leaf:
            labels[current_id] = f"{tree_node.predicted_class}\n(n={tree_node.samples})"
            node_colors[current_id] = class_colors.get(tree_node.predicted_class, '#cccccc')
        else:
            if tree_node.is_nominal:
                labels[current_id] = f"{tree_node.feature_name}\n(n={tree_node.samples})"
            else:
                labels[current_id] = f"{tree_node.feature_name}\n≤ {tree_node.threshold}\n(n={tree_node.samples})"
            node_colors[current_id] = '#ffffff'
        
        # sonra sag alt agaci isle
        if not tree_node.is_leaf and tree_node.right is not None:
            right_id = node_id_counter[0]
            assign_positions(tree_node.right, depth + 1, pos_counter)
        
        # kenar (edge) bilgilerini ekle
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
    
    # figur boyutunu agac boyutuna gore ayarla
    n_nodes = len(positions)
    tree_depth = get_tree_depth(node)
    
    fig_width = max(20, n_nodes * 1.2)
    fig_height = max(10, tree_depth * 2.5)
    
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
    
    # kenarlari ciz
    for (parent_id, child_id) in edges:
        px, py = positions[parent_id]
        cx, cy = positions[child_id]
        ax.plot([px, cx], [py, cy], 'k-', linewidth=0.8, alpha=0.6)
        
        if (parent_id, child_id) in edge_labels:
            mid_x = (px + cx) / 2
            mid_y = (py + cy) / 2
            ax.text(mid_x, mid_y, edge_labels[(parent_id, child_id)],
                    fontsize=5, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8))
    
    # dugumleri ciz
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
    
    # sinif renkleri icin legend ekle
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


# ============ ANA PROGRAM ============
if __name__ == "__main__":
    print("=" * 60)
    print("COMP4350 - Part A: CART Decision Tree")
    print("=" * 60)
    
    # verileri oku
    train_df = pd.read_excel("X_train.xlsx")
    test_df = pd.read_excel("X_test.xlsx")
    
    print(f"\nTraining data: {train_df.shape[0]} instances, {train_df.shape[1] - 1} features")
    print(f"Test data: {test_df.shape[0]} instances")
    
    # hedef sutun ve feature sutunlarini ayir
    target_col = "Sınıf"
    feature_cols = [col for col in train_df.columns if col != target_col]
    
    print(f"Features: {feature_cols}")
    print(f"Target: {target_col}")
    print(f"Classes: {train_df[target_col].unique()}")
    
    # kategorik (nominal) featurelari bul
    # Neighborhood kategorik, digerler sayisal
    nominal_features = set()
    for col in feature_cols:
        if train_df[col].dtype == 'object':
            nominal_features.add(col)
    
    print(f"Nominal features: {nominal_features}")
    print(f"Numerical features: {set(feature_cols) - nominal_features}")
    
    # numpy arraye cevir
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    # agaci olustur
    print("\nBuilding CART Decision Tree...")
    tree_root = build_tree(X_train, y_train, feature_cols, nominal_features)
    
    tree_depth = get_tree_depth(tree_root)
    n_nodes = count_nodes(tree_root)
    print(f"Tree depth: {tree_depth}")
    print(f"Total nodes: {n_nodes}")
    
    # agac yapisini yazdir
    print("\n" + "=" * 60)
    print("Decision Tree Structure:")
    print("=" * 60)
    print_tree(tree_root, condition="Root")
    
    # tahminler
    print("\n" + "=" * 60)
    print("Performance Evaluation")
    print("=" * 60)
    
    # train tahminleri
    y_train_pred = predict(tree_root, X_train, feature_cols)
    train_metrics = calculate_metrics(y_train, y_train_pred)
    
    # test tahminleri
    y_test_pred = predict(tree_root, X_test, feature_cols)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    
    print_metrics(train_metrics, "Train Results")
    print_metrics(test_metrics, "Test Results")
    
    # agaci ciz ve kaydet
    print("\nDrawing decision tree graph...")
    draw_tree(tree_root, "decision_tree.png")
    
    # raporu dosyaya yaz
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
