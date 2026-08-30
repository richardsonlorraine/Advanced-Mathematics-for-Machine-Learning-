import numpy as np
def compute_pairwise_distances(X):
    # Efficient calculation of squared Euclidean distance matrix: ||a - b||^2 = ||a||^2 + ||b||^2 - 2ab^T
    sum_sq = np.sum(X2, axis=1, keepdims=True)
    dists = sum_sq + sum_sq.T - 2 * np.dot(X, X.T)
    return np.maximum(dists, 0.0) # Numerical stability guard
# Example Usage:
data = np.random.randn(50, 10) # 50 samples, 10 dimensions
dist_matrix = compute_pairwise_distances(data)
print(f"Distance matrix shape: {dist_matrix.shape}")
print(f"Sample distance value: {dist_matrix[0, 1]:.4f}")