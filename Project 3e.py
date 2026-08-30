import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
class RiemannianManifoldLearner:
    def __init__(self, n_neighbors=15, n_components=2, reg=1e-3):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.reg = reg  # Regularization for numerical stability in tangent spaces
    def fit_transform(self, X):
        n_samples, n_features = X.shape
        # 1. Compute global pairwise Euclidean distances
        dists = euclidean_distances(X, X)
        # Initialize Riemannian adjacency matrix
        riemannian_graph = np.zeros((n_samples, n_samples))
        tangent_spaces = []
        print(f"Constructing Riemannian tangent spaces for {n_samples} samples...")
        for i in range(n_samples):
            # Find local neighborhood indices
            neighbor_indices = np.argsort(dists[i])[:self.n_neighbors]
            local_neighborhood = X[neighbor_indices]
            # 2. Approximate Local Tangent Space via Centering
            local_mean = np.mean(local_neighborhood, axis=0)
            centered_neighborhood = local_neighborhood - local_mean
            # 3. Compute Local Covariance and Tangent Basis (PCA style)
            cov_matrix = np.dot(centered_neighborhood.T, centered_neighborhood) / (self.n_neighbors - 1)
            cov_matrix += self.reg * np.eye(n_features) # Regularization safeguard
            # Eigen-decomposition to find local tangent directions (Riemannian frame)
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            # Sort eigenvectors descending by variance
            idx = np.argsort(eigenvalues)[::-1]
            local_basis = eigenvectors[:, idx[:self.n_components]]
            tangent_spaces.append((local_mean, local_basis))
            # 4. Compute Geodesic-Approximated Weights across Tangent Coordinates
            # Project local neighbors onto the tangent space coordinates
            projected_coords = np.dot(centered_neighborhood, local_basis)
            # Measure local distances along the curved Riemannian manifold approximation
            tangent_dists = np.sqrt(np.sum(projected_coords2, axis=1))
            # Apply adaptive exponential kernel (Gaussian affinity over tangent space)
            sigma = np.mean(tangent_dists) + 1e-8
            weights = np.exp(-(tangent_dists  2) / (2 * (sigma  2)))
            weights /= np.sum(weights) + 1e-8
            riemannian_graph[i, neighbor_indices] = weights
        # Make the graph symmetric (Undirected Riemannian adjacency)
        riemannian_graph = np.maximum(riemannian_graph, riemannian_graph.T)
        return riemannian_graph, tangent_spaces
# --- Execution Example ---
np.random.seed(42)
# Generate synthetic non-linear manifold data (e.g., Swiss Roll style projection)
t = np.random.uniform(1.5 * np.pi, 4.5 * np.pi, size=150)
height = np.random.uniform(0, 10, size=150)
X_manifold = np.column_stack([t * np.cos(t), height, t * np.sin(t)])
# Initialize and run Riemannian learner
manifold_learner = RiemannianManifoldLearner(n_neighbors=12, n_components=2)
adjacency_matrix, estimated_tangents = manifold_learner.fit_transform(X_manifold)
print(f"\n--- Manifold Transformation Results ---")
print(f"Original Ambient Shape:    {X_manifold.shape}")
print(f"Riemannian Graph Shape:    {adjacency_matrix.shape}")
print(f"Total Active Graph Edges:  {np.count_nonzero(adjacency_matrix)}")
print(f"Extracted Tangent Spaces:  {len(estimated_tangents)} local bases computed")