Project 3: Manifold Learning & Riemannian Geometry: 

Real-world high-dimensional data frequently resides on low-dimensional non-linear manifolds embedded within larger ambient spaces.

 * Tangent Spaces: Approximating local geometry using linear vector spaces to preserve geodesic distances rather than standard Euclidean distances (utilized in algorithms like t-SNE and UMAP).

Mathematical Formulation: In manifold learning algorithms like t-SNE and UMAP, high-dimensional ambient distances can be misleading when data lies on a lower-dimensional, non-linear manifold (e.g., the Swiss roll). Instead of standard Euclidean distances d(xi,xj)=|{}xi-xj|{}2, local geometry is approximated using tangent spaces TxiM at each point xi.

Local Riemannian Metric and Tangent Coordinates: Let M subset RD be a Riemannian manifold. For a point xi, its k-nearest neighbors define a local neighborhood patch. The tangent space TxiM is a local linear vector space spanned by the principal components (via local PCA) or estimated via local metrics.

The squared geodesic distance along the tangent space approximation, weighted by a local precision/metric tensor Gi = 1/2σi2I (where σi is determined by the local perplexity or neighbor distance), is formulated as:

d2tangent(xi,xj) = (Xj-xi)TPi(xj-xi)

Where Pi is the projection matrix onto the local tangent plane (or inverse local covariance matrix) at point xi, ensuring distances are measured along the surface manifold rather than cutting through ambient space.

Python Implementation: The following Python script demonstrates how to compute local tangent space approximations using local PCA and calculate geodesic-preserving local distances for neighborhood embedding algorithms.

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

 * Riemannian Metrics: Defining inner products on tangent spaces to measure lengths and angles along curved latent spaces during deep metric learning.
 
Mathematical Formulation: In a Riemannian manifold M, a Riemannian metric g is a smooth assignment of an inner product to the tangent space TzM at every point z in the latent space.

For two tangent vectors u, v in TzM, the inner product is defined using a symmetric positive-definite metric tensor G(z): <u,v>g2=UTG(z)v

Pull-back Metrics in Deep Metric Learning: 

In deep learning, the latent space is often mapped to an ambient data space via a neural network decoder f:Z to X. The Riemannian metric on the latent space Z is typically induced as a pull-back metric from the ambient Euclidean space: G(z)=J(z)TJ(z)

where J(z) = ∂f/∂z is the Jacobian matrix of the decoder at latent code z.

The length of a curve γ(t) parameterized from t = a to b in the curved latent space is then measured as: L(γ)=ƒba√γ(t)TG(γ(t))γ(t)dt

Python Implementation: Here is a Python implementation using PyTorch that defines a latent space metric tensor using a neural network's Jacobian (pull-back metric), computes tangent vector inner products, and calculates the Riemannian length of a path.

	import torch

	import torch.nn as nn

	class DecoderMetricSpace(nn.Module):

	    def __init__(self, latent_dim=2, ambient_dim=5):

	        super().__init__() # Simulating a deep decoder network mapping latent space -> ambient space

	        self.decoder = nn.Sequential(nn.Linear(latent_dim, 16), nn.Tanh(), nn.Linear(16, ambient_dim))      
  
	    def forward(self, z):

	        return self.decoder(z)

	    def compute_metric_tensor(self, z):

	        """Computes the pull-back metric tensor G(z) = J^T * J at point z."""

	        z = z.clone().detach().requires_grad_(True)

	        x = self.forward(z)       

	        ambient_dim = x.shape[1]

	        latent_dim = z.shape[1] # Compute Jacobian J via autograd

	        J = torch.zeros(ambient_dim, latent_dim)

	        for i in range(ambient_dim):

	            grad_outputs = torch.zeros_like(x)

			         grad_outputs[0, i] = 1.0

	            grads = torch.autograd.grad(x, z, grad_outputs=grad_outputs, retain_graph=True)[0]

	            J[i, :] = grads[0] # Pull-back metric tensor G = J^T * J

	        G = J.T @ J

	        return G # --- Example Usage ---

	torch.manual_seed(42)

	model = DecoderMetricSpace(latent_dim=2, ambient_dim=4) # Latent point z

	z_point = torch.tensor([[0.5, -0.5]], dtype=torch.float32) # 1. Compute Riemannian Metric Tensor at z_point

	G_z = model.compute_metric_tensor(z_point)

	print("Riemannian Metric Tensor G(z):\n", G_z.detach().numpy()) # 2. Define two tangent vectors u and v at T_z(M)

	u = torch.tensor([1.0, 0.5], dtype=torch.float32)

	v = torch.tensor([0.2, 1.0], dtype=torch.float32) # 3. Compute inner product <u, v>_g = u^T * G(z) * v

	inner_product = u @ G_z @ v

	print(f"Riemannian Inner Product <u, v>_g: {inner_product.item():.4f}")

Pairwise Distance & Manifold Metric Construction: Manifold learning algorithms like UMAP and t-SNE transform Euclidean distances into conditional probabilities representing neighborhood similarities. Below is a snippet computing pairwise squared Euclidean distances as a precursor to manifold graph construction.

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

Manifold Learning & Riemannian Geometry

The Concept: Real-world high-dimensional data frequently resides on a lower-dimensional, non-linear Riemannian manifold embedded within ambient space. Algorithms like t-SNE, UMAP, and Riemannian metric learning map Euclidean distances into local probability distributions over tangent spaces, preserving local neighborhood structures rather than global Euclidean geometry.

Python Implementation: This script constructs a local neighborhood affinity matrix (mimicking the precursor step to manifold learning algorithms like UMAP) by converting Euclidean distances into exponential kernel weights over local tangent neighborhoods.

	import numpy as np

	from sklearn.metrics.pairwise import euclidean_distances

	class LocalManifoldGraph:

	    def __init__(self, n_neighbors=15, sigma=1.0):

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

Extended Implementation: Riemannian Metric Learning & Local Geodesic Tangent Spaces: This extended implementation builds a custom Riemannian Manifold Learner from scratch using NumPy. It goes beyond simple neighborhood weighting by:

 1. Constructing a local tangent space for each data point via Principal Component Analysis (Local PCA).
 2. Estimating Riemannian distance metrics along the curved manifold surface rather than relying strictly on flat Euclidean distances.
 3. Building an adjacency graph weighted by exponential exponential geodesic kernels suitable for low-dimensional embedding (similar to the foundational mechanics of UMAP and Isomap).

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

Key Enhancements in This Version:

1. Local Tangent Space Estimation: Centers neighborhood points and computes empirical covariance matrices to derive localized linear approximations of a curved geometry.
2. Riemannian Coordinate Projections: Projects local neighborhood points onto the dominant eigenvector basis to evaluate distances along the curved manifold surface rather than raw ambient space.
3. Adaptive Kernel Weighting: Normalizes connectivity weights using localized bandwidths (σ), establishing a robust foundation for downstream non-linear dimensionality reduction algorithms like UMAP or Laplacian Eigenmaps.