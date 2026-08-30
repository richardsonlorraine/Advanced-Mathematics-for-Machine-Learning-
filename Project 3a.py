import numpy as np
from sklearn.neighbors import NearestNeighbors
def compute_tangent_space_distances(X, k=15, n_components=2):
    """Approximates local tangent spaces via local PCA and computes manifold-respecting distances."""
    n_samples = X.shape[0] # Step 1: Find k-nearest neighbors in ambient space
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(X)
    distances, indices = nbrs.kneighbors(X)
    tangent_distances = np.zeros((n_samples, n_samples))    
    for i in range(n_samples): # Extract local neighborhood points
        neighbors_idx = indices[i]
        local_points = X[neighbors_idx] # Step 2: Center the neighborhood to construct the local tangent space
        mean_vec = np.mean(local_points, axis=0)
        centered_neighborhood = local_points - mean_vec # Step 3: Use SVD / Local PCA to find the tangent space basis (components)
        # U: left singular values, S: singular values, Vt: right singular vectors (basis)
        U, S, Vt = np.linalg.svd(centered_neighborhood, full_matrices=False)  # Retain top components defining the local tangent plane
        tangent_basis = Vt[:n_components] # Shape: (n_components, D) # Step 4: Project local neighbors onto the tangent space
        # Coordinates in the local tangent vector space
        tangent_coords = centered_neighborhood @ tangent_basis.T # Step 5: Compute Euclidean distance *within* the local tangent space
        # This preserves local geodesic structure rather than ambient shortcuts
        diff = tangent_coords[0] - tangent_coords  # reference point i is at index 0
        local_tangent_dists = np.sqrt(np.sum(diff2, axis=1)) # Store back into the global pairwise tangent distance matrix
        tangent_distances[i, neighbors_idx] = local_tangent_dists        
    return tangent_distances # --- Example Usage ---
# Generate synthetic manifold data (e.g., 2D points on a grid)
np.random.seed(42)
X_dummy = np.random.rand(100, 5) 
tangent_dist_matrix = compute_tangent_space_distances(X_dummy, k=10, n_components=2)
print("Tangent Space Distance Matrix Shape:", tangent_dist_matrix.shape)
print("Sample local tangent distances from point 0:", tangent_dist_matrix[0, :10])