"""
Part B: K-Means Clustering Algorithm
=====================================
Clustering analysis with user-defined k value.
Only numpy and pandas are used for the K-Means algorithm.
matplotlib is used for visualization.
scipy is used for Dunn Index calculation support.

Author: Eren Solmaz
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

# ========================
# Set random seed for reproducibility
# ========================
np.random.seed(42)


# ====================================================
# Data Loading and Normalization
# ====================================================
def load_data(file_path):
    """Load data from an Excel file."""
    df = pd.read_excel(file_path)
    return df

def normalize_data(data):
    """
    Min-Max normalization to [0, 1] range.
    Returns normalized data, min values, and max values.
    """
    data_min = data.min(axis=0)
    data_max = data.max(axis=0)
    data_range = data_max - data_min
    data_range[data_range == 0] = 1  # Avoid division by zero
    
    normalized = (data - data_min) / data_range
    return normalized, data_min, data_max


# ====================================================
# K-Means Clustering (from scratch)
# ====================================================
def euclidean_distance(a, b):
    """Calculate Euclidean distance between two points."""
    return np.sqrt(np.sum((a - b) ** 2))

def initialize_centroids(data, k):
    """Randomly select k data points as initial centroids."""
    n_samples = data.shape[0]
    indices = np.random.choice(n_samples, k, replace=False)
    centroids = data[indices].copy()
    return centroids

def assign_clusters(data, centroids):
    """Assign each data point to the nearest centroid."""
    n_samples = data.shape[0]
    k = centroids.shape[0]
    labels = np.zeros(n_samples, dtype=int)
    
    for i in range(n_samples):
        min_dist = float('inf')
        for j in range(k):
            dist = euclidean_distance(data[i], centroids[j])
            if dist < min_dist:
                min_dist = dist
                labels[i] = j
    
    return labels

def update_centroids(data, labels, k):
    """
    Update centroids as the mean of all data points assigned to each cluster.
    Returns new centroids.
    """
    n_features = data.shape[1]
    centroids = np.zeros((k, n_features))
    
    for j in range(k):
        cluster_points = data[labels == j]
        if len(cluster_points) > 0:
            centroids[j] = cluster_points.mean(axis=0)
        else:
            # If a cluster is empty, reinitialize its centroid randomly
            centroids[j] = data[np.random.randint(0, data.shape[0])]
    
    return centroids

def kmeans(data, k, max_iterations=300, tolerance=1e-6):
    """
    K-Means clustering algorithm.
    
    Parameters:
    -----------
    data : numpy array of shape (n_samples, n_features)
    k : int, number of clusters
    max_iterations : int, maximum number of iterations
    tolerance : float, minimum centroid movement to continue
    
    Returns:
    --------
    labels : numpy array, cluster assignments for each data point
    centroids : numpy array, final centroid positions
    iterations : int, number of iterations performed
    """
    # Initialize centroids
    centroids = initialize_centroids(data, k)
    
    for iteration in range(max_iterations):
        # Assign clusters
        labels = assign_clusters(data, centroids)
        
        # Update centroids
        new_centroids = update_centroids(data, labels, k)
        
        # Check convergence
        centroid_shift = np.sum(np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1)))
        centroids = new_centroids
        
        if centroid_shift < tolerance:
            print(f"  K-Means converged at iteration {iteration + 1}")
            break
    else:
        print(f"  K-Means reached maximum iterations ({max_iterations})")
    
    return labels, centroids, iteration + 1


# ====================================================
# Performance Metrics
# ====================================================
def calculate_wcss(data, labels, centroids, k):
    """
    Calculate Within Cluster Sum of Squares (WCSS).
    Sum of squared distances of each point to its assigned centroid.
    """
    wcss = 0.0
    for j in range(k):
        cluster_points = data[labels == j]
        for point in cluster_points:
            wcss += np.sum((point - centroids[j]) ** 2)
    return wcss

def calculate_bcss(data, labels, centroids, k):
    """
    Calculate Between Cluster Sum of Squares (BCSS).
    Sum of (n_j * ||c_j - global_mean||^2) for each cluster j.
    """
    global_mean = data.mean(axis=0)
    bcss = 0.0
    for j in range(k):
        n_j = np.sum(labels == j)
        bcss += n_j * np.sum((centroids[j] - global_mean) ** 2)
    return bcss

def calculate_dunn_index(data, labels, k):
    """
    Calculate Dunn Index.
    Dunn = min(inter-cluster distance) / max(intra-cluster diameter)
    
    Inter-cluster distance: minimum distance between points in different clusters.
    Intra-cluster diameter: maximum distance between points in the same cluster.
    """
    # Calculate intra-cluster diameters
    max_intra_diameter = 0.0
    for j in range(k):
        cluster_points = data[labels == j]
        if len(cluster_points) > 1:
            for i in range(len(cluster_points)):
                for l in range(i + 1, len(cluster_points)):
                    dist = euclidean_distance(cluster_points[i], cluster_points[l])
                    if dist > max_intra_diameter:
                        max_intra_diameter = dist
    
    if max_intra_diameter == 0:
        return 0.0
    
    # Calculate inter-cluster distances
    min_inter_distance = float('inf')
    for c1, c2 in combinations(range(k), 2):
        points_c1 = data[labels == c1]
        points_c2 = data[labels == c2]
        for p1 in points_c1:
            for p2 in points_c2:
                dist = euclidean_distance(p1, p2)
                if dist < min_inter_distance:
                    min_inter_distance = dist
    
    dunn_index = min_inter_distance / max_intra_diameter
    return dunn_index


# ====================================================
# Save Results to result.txt
# ====================================================
def save_results(labels, k, wcss, bcss, dunn_index, output_path='result.txt'):
    """Save cluster assignments and metrics to result.txt."""
    with open(output_path, 'w') as f:
        # Record assignments
        for i in range(len(labels)):
            f.write(f"Record {i + 1}: Cluster {labels[i] + 1}\n")
        
        f.write("\n")
        
        # Cluster sizes
        for j in range(k):
            count = np.sum(labels == j)
            f.write(f"Cluster {j + 1}: {count} records\n")
        
        f.write("\n")
        
        # Metrics
        f.write(f"WCSS: {wcss:.2f}\n")
        f.write(f"BCSS: {bcss:.2f}\n")
        f.write(f"Dunn Index: {dunn_index:.4f}\n")
    
    print(f"  Results saved to '{output_path}'")


# ====================================================
# Visualization
# ====================================================
def visualize_clusters(data, labels, centroids, k, column_names, x_idx, y_idx, save_path=None):
    """
    Visualize clusters with selected x and y axes.
    
    Parameters:
    -----------
    data : numpy array, the data points
    labels : numpy array, cluster assignments
    centroids : numpy array, cluster centers
    k : int, number of clusters
    column_names : list of str, names of the columns
    x_idx : int, index of the column for x-axis
    y_idx : int, index of the column for y-axis
    save_path : str, optional path to save the plot
    """
    colors = plt.cm.Set1(np.linspace(0, 1, max(k, 3)))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '*']
    
    plt.figure(figsize=(10, 7))
    
    for j in range(k):
        cluster_points = data[labels == j]
        plt.scatter(
            cluster_points[:, x_idx],
            cluster_points[:, y_idx],
            c=[colors[j]],
            marker=markers[j % len(markers)],
            label=f'Cluster {j + 1} ({np.sum(labels == j)} records)',
            alpha=0.7,
            edgecolors='black',
            linewidths=0.5,
            s=60
        )
    
    # Plot centroids
    for j in range(k):
        plt.scatter(
            centroids[j, x_idx],
            centroids[j, y_idx],
            c='black',
            marker='X',
            s=200,
            edgecolors='white',
            linewidths=2,
            zorder=5
        )
    
    plt.xlabel(column_names[x_idx], fontsize=12)
    plt.ylabel(column_names[y_idx], fontsize=12)
    plt.title(f'K-Means Clustering (k={k}) - {column_names[x_idx]} vs {column_names[y_idx]}', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Visualization saved to '{save_path}'")
    
    plt.show()


def visualization_menu(data, labels, centroids, k, column_names):
    """
    Interactive menu for cluster visualization.
    User selects which variables to place on x and y axes.
    """
    while True:
        print("\n" + "=" * 50)
        print("DATA / CLUSTER VISUALIZATION")
        print("=" * 50)
        print("\nAvailable variables:")
        for i, name in enumerate(column_names):
            print(f"  {i + 1}. {name}")
        
        print(f"\n  0. Exit visualization")
        
        try:
            x_choice = int(input("\nSelect variable for X-axis (1-3, 0 to exit): "))
            if x_choice == 0:
                break
            if x_choice < 1 or x_choice > len(column_names):
                print("  Invalid choice. Please try again.")
                continue
            
            y_choice = int(input("Select variable for Y-axis (1-3): "))
            if y_choice < 1 or y_choice > len(column_names):
                print("  Invalid choice. Please try again.")
                continue
            
            if x_choice == y_choice:
                print("  X and Y axes must be different variables. Please try again.")
                continue
            
            x_idx = x_choice - 1
            y_idx = y_choice - 1
            
            # Generate save filename
            save_name = f"cluster_visualization_k{k}_{column_names[x_idx]}_{column_names[y_idx]}.png"
            save_name = save_name.replace(" ", "_").replace("/", "_")
            
            visualize_clusters(data, labels, centroids, k, column_names, x_idx, y_idx, save_path=save_name)
            
        except ValueError:
            print("  Please enter a valid number.")
        except (KeyboardInterrupt, EOFError):
            print("\n  Exiting visualization...")
            break


# ====================================================
# Main Execution
# ====================================================
def main():
    print("=" * 60)
    print("Part B: K-Means Clustering Algorithm")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1] Loading data...")
    df = load_data('midtermProject-part2-data.xlsx')
    column_names = df.columns.tolist()
    data_original = df.values.astype(float)
    print(f"  Loaded {data_original.shape[0]} records with {data_original.shape[1]} features")
    print(f"  Features: {column_names}")
    
    # 2. Normalize data
    print("\n[2] Normalizing data (Min-Max to [0, 1])...")
    data_normalized, data_min, data_max = normalize_data(data_original)
    
    # 3. Get k from user
    while True:
        try:
            k = int(input("\n[3] Enter the number of clusters (k): "))
            if k < 2:
                print("  k must be at least 2. Please try again.")
                continue
            if k > data_original.shape[0]:
                print(f"  k cannot exceed the number of records ({data_original.shape[0]}). Please try again.")
                continue
            break
        except ValueError:
            print("  Please enter a valid integer.")
    
    # 4. Run K-Means
    print(f"\n[4] Running K-Means with k={k}...")
    labels, centroids, iterations = kmeans(data_normalized, k)
    print(f"  Completed in {iterations} iterations")
    
    # Print cluster sizes
    print("\n  Cluster assignments:")
    for j in range(k):
        count = np.sum(labels == j)
        print(f"    Cluster {j + 1}: {count} records")
    
    # 5. Calculate metrics
    print("\n[5] Calculating performance metrics...")
    wcss = calculate_wcss(data_normalized, labels, centroids, k)
    bcss = calculate_bcss(data_normalized, labels, centroids, k)
    dunn_index = calculate_dunn_index(data_normalized, labels, k)
    
    print(f"  WCSS: {wcss:.2f}")
    print(f"  BCSS: {bcss:.2f}")
    print(f"  Dunn Index: {dunn_index:.4f}")
    
    # 6. Save results
    print("\n[6] Saving results...")
    save_results(labels, k, wcss, bcss, dunn_index)
    
    # 7. Auto-generate all cluster visualizations for the report
    print("\n[7] Generating sample cluster visualizations for report...")
    pairs = list(combinations(range(len(column_names)), 2))
    for x_idx, y_idx in pairs:
        save_name = f"cluster_visualization_k{k}_{column_names[x_idx]}_{column_names[y_idx]}.png"
        save_name = save_name.replace(" ", "_").replace("/", "_")
        visualize_clusters(data_normalized, labels, centroids, k, column_names, x_idx, y_idx, save_path=save_name)
    
    # 8. Interactive visualization menu
    print("\n[8] Interactive visualization...")
    visualization_menu(data_normalized, labels, centroids, k, column_names)
    
    print("\n" + "=" * 60)
    print("Part B Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
