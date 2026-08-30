init__(self, n_neighbors=15, sigma=1.0):
        self.n_neighbors = n_neighbors
        self.sigma = sigma
    def fit_transform(self, X):
        # 1. Compute pairwise Euclidean distance matrix
        dists = euclidean_distances(X, X)
        # 2. Sort distances to find local neighborhoods (tangent space approximations)
        n_samples = X.shape[0]
        affinity_matrix = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            # Find indices of nearest neighbors
            neighbors = np.argsort(dists[i])[:self.n_neighbors]
            # Apply Gaussian kernel to local neighborhood distances (Riemannian-style weighting)
            local_dists = dists[i, neighbors]
            weights = np.exp(- (local_dists  2) / (2 * self.sigma  2))
            # Normalize weights locally
            weights /= np.sum(weights) + 1e-8
            affinity_matrix[i, neighbors] = weights
        return affinity_matrix
# --- Execution Example ---
np.random.seed(42)
manifold_data = np.random.randn(100, 20)  # 100 points in 20D space
manifold_builder = LocalManifoldGraph(n_neighbors=10, sigma=2.0)
adjacency_weights = manifold_builder.fit_transform(manifold_data)
print(f"Data Shape:              {manifold_data.shape}")
print(f"Affinity Matrix Shape:   {adjacency_weights.shape}")
print(f"Non-zero Graph Edges:    {np.count_nonzero(adjacency_weights)}")