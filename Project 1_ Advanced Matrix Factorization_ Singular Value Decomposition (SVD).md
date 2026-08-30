Project 1: Advanced Matrix Factorization: Singular Value Decomposition (SVD): 

Dimensionality reduction and latent semantic analysis rely heavily on matrix factorization. SVD breaks down any matrix A in Rm*n into orthogonal components: A=UΣvT
* U(m*m): Orthogonal matrix containing the left-singular vectors (eigenvectors of A AT), representing row space relationships.
* Σ(m*n): Diagonal matrix containing non-negative singular values that quantify the variance captured by each principal axis.
* VT(n*n): Orthogonal matrix containing the right-singular vectors (eigenvectors of ATA), vital for projecting features into lower-dimensional subspaces.

Advanced Matrix Factorization: Singular Value Decomposition (SVD)

The Concept: SVD factorizes a matrix A in Rm*n into orthogonal rotation matrices and scaling singular values: A = UσVT. In machine learning, truncated SVD is the mathematical engine behind Latent Semantic Analysis (LSA) and principal component approximations, allowing us to drop noisy dimensions while retaining maximum variance.

Python Implementation: This implementation builds a custom truncated SVD pipeline from scratch using NumPy, projects high-dimensional data into a low-rank subspace, and reconstructs the approximation.

	import numpy as np

	class AdvancedTruncatedSVD:

		   def __init__(self, n_components):

	        self.n_components = n_components

	        self.mean = None

	        self.U_reduced = None

	        self.S_reduced = None

	        self.Vt_reduced = None

	    def fit_transform(self, X): # 1. Center the data (subtract mean across features)
	        self.mean = np.mean(X, axis=0)

	        X_centered = X - self.mean # 2. Compute full SVD

	        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False) # 3. Truncate to top k components

	        self.U_reduced = U[:, :self.n_components]

	        self.S_reduced = S[:self.n_components]

	        self.Vt_reduced = Vt[:self.n_components, :] # 4. Project data into latent space (scores)

	        X_projected = self.U_reduced * self.S_reduced

	        return X_projected

	    def reconstruct(self, X_projected): # Reconstruct approximation from latent projection and right-singular vectors

	        return np.dot(X_projected, self.Vt_reduced) + self.mean # --- Execution Example ---

	np.random.seed(42)

	X_data = np.random.randn(200, 50)  # 200 samples, 50 features

	svd = AdvancedTruncatedSVD(n_components=5)

	X_latent = svd.fit_transform(X_data)

	X_reconstructed = svd.reconstruct(X_latent)

	print(f"Original Shape:      {X_data.shape}")

	print(f"Latent Space Shape:  {X_latent.shape}")

	print(f"Reconstruction MSE:  {np.mean((X_data - X_reconstructed)2):.6f}")

Extended Implementation: Randomized SVD & Low-Rank Matrix Completion: This extended implementation builds a high-performance Randomized SVD and Matrix Completion pipeline entirely from scratch using NumPy.

Exact SVD becomes computationally prohibitive O(min(m2n, mn2)) on massive enterprise datasets. This version implements:

1. Randomized SVD (Halko et al. algorithm): Uses random projection sketches to capture the range space of large matrices rapidly, drastically reducing time complexity.
2. Iterative Soft-Thresholding Matrix Completion: Solves missing-data problems (akin to recommender systems or sparse sensor arrays) by alternately projecting onto low-rank SVD subspaces.

	import numpy as np

	class AdvancedMatrixFactorizationSVD:

	    def __init__(self, n_components, n_oversamples=10, n_iter=2):

	        self.n_components = n_components

	        self.n_oversamples = n_oversamples

	        self.n_iter = n_iter  # Subspace iterations for accuracy refinement

	        self.U = None

	        self.S = None

	        self.Vt = None

	        self.mean = None

	    def fit_randomized_svd(self, X):

	        """Computes Truncated SVD using Randomized Projections (Halko et al.). Ideal for high-dimensional matrices where exact SVD is too slow."""

	        m, n = X.shape

	        self.mean = np.mean(X, axis=0)

	        X_centered = X - self.mean

	        target_rank = min(self.n_components + self.n_oversamples, min(m, n)) # 1. Draw a random Gaussian sketching matrix Omega

	        Omega = np.random.randn(n, target_rank) # 2. Form sample matrix Y = X * Omega and run power iterations for numerical stability

	        Y = np.dot(X_centered, Omega)

	        for _ in range(self.n_iter):

	            Y = np.dot(X_centered, np.dot(X_centered.T, Y)) # 3. Orthogonalize Y using QR decomposition to get range basis Q

	        Q, _ = np.linalg.qr(Y) # 4. Project original matrix into smaller subspace: B = Q^T * X

	        B = np.dot(Q.T, X_centered) # 5. Compute standard SVD on the much smaller projected matrix B

	        U_tilde, S, Vt = np.linalg.svd(B, full_matrices=False) # 6. Map left-singular vectors back to original ambient space

	        U = np.dot(Q, U_tilde) # 7. Truncate to desired final component rank

	        self.U = U[:, :self.n_components]

	        self.S = S[:self.n_components]

	        self.Vt = Vt[:self.n_components, :]

	        return self.U * self.S

	    def complete_missing_data(self, X_incomplete, mask, max_epochs=50, lr=1e-2):

	        """Performs Low-Rank Matrix Completion on incomplete data (where mask == 1 for observed entries and 0 for missing) using iterative SVD low-rank approximations."""

	        X_filled = np.copy(X_incomplete) # Initialize missing entries with column means

	        col_means = np.sum(X_incomplete * mask, axis=0) / (np.sum(mask, axis=0) + 1e-8)

	        for j in range(X_incomplete.shape[1]):

	            X_filled[mask[:, j] == 0, j] = col_means[j]

	        print("Running iterative low-rank matrix completion via SVD projections...")

	        for epoch in range(max_epochs): # Fit randomized SVD on current estimation

	            self.fit_randomized_svd(X_filled) # Reconstruct low-rank approximation: 	A_approx = U * S * Vt + mean

	            X_low_rank = np.dot(self.U * self.S, self.Vt) + self.mean # Enforce known values: keep original observed entries, update missing ones

	            prev_filled = np.copy(X_filled)

	            X_filled = mask * X_incomplete + (1 - mask) * X_low_rank # Check convergence delta

	            diff = np.linalg.norm(X_filled - prev_filled) / (np.linalg.norm(X_filled) + 1e-8)

	            if diff < 1e-5:

	                print(f"Matrix completion converged at epoch {epoch} (Delta: {diff:.2e})")

	                break

	        return X_filled # --- Execution Example ---

	np.random.seed(42) # Generate a synthetic low-rank ground truth matrix (e.g., 300 samples, 40 features)

	latent_factors = np.random.randn(300, 5)

	loadings = np.random.randn(5, 40)

	X_ground_truth = np.dot(latent_factors, loadings) + np.random.randn(300, 40) * 0.1 # Introduce 25% missing data (mask: 1 = observed, 0 = missing)

	mask = np.random.binomial(1, 0.75, size=X_ground_truth.shape)

	X_missing = X_ground_truth * mask # Instantiate factorization class and complete missing entries

	mf_engine = AdvancedMatrixFactorizationSVD(n_components=5)

	X_completed = mf_engine.complete_missing_data(X_missing, mask, max_epochs=30) # Evaluate imputation error on missing entries only

	missing_idx = (mask == 0)

	rmse = np.sqrt(np.mean((X_ground_truth[missing_idx] - X_completed[missing_idx])2))

	print(f"\n--- Matrix Factorization Results ---")

	print(f"Original Matrix Shape:     {X_ground_truth.shape}")

	print(f"Imputed Missing Entries:   {np.sum(1 - mask)} cells")

	print(f"Reconstruction RMSE (Missing): {rmse:.4f}")

Key Enhancements in This Version:
1. Randomized Subspace Iterations: Uses random sketch matrices Ω and QR decomposition to bypass the heavy computational bottlenecks of standard SVD, scaling efficiently to massive matrices.

Mathematical Formulation

Given a large matrix A in Rm*n, we want to find its rank-k approximation using a target rank k and an oversampling parameter p (so the sketch size is ℒ=k+p).

Step 1: Subspace Iteration: To capture the dominant singular subspaces more accurately, especially when singular values decay slowly, we apply alternating powers of A and AT:
 1. Draw a standard Gaussian random matrix Ω in Rn*ℒ.
 2. Initialize the subspace matrix Y0=AΩ.
 3. Compute the QR decomposition: Y0=Q0R0.
 4. For q iterations (power iterations, where typically q=1or2:
   * Compute Zj =ATQj-1
   * Compute QR decomposition: Zj=QjRj'
   * Compute Yj=AQj
   * Compute QR decomposition: Yj=Qj+1Rj+1
   
At the end of q steps, the orthonormal matrix Q=Qq+1 captures the range of A (size m*ℒ).

Step 2: Project to Lower Dimension and Compute SVD

 1. Form the smaller matrix B=QTA in Rℒ*n.
 2. Compute the standard SVD of the small matrix B: B=UΣVT  
 3. Recover the left singular vectors of the original matrix A: V=QU

The final rank-k approximation is given by A approx UkΣkVkT, where we keep the top k components.

2. Python Implementation: Here is a clean, efficient implementation using NumPy and SciPy:

	import numpy as np

	from scipy.linalg import qr

	def randomized_subspace_iteration(A, k, q=1, p=10):

	    """Computes the randomized SVD of matrix A using subspace iteration.

	    Parameters:

	    - A: Input matrix of shape (m, n)
	    
	    - k: Target rank
	    
	    - q: Number of power iterations (improves accuracy for slow singular value decay)
	    
	    - p: Oversampling parameter (typically 5 to 10)    
	   
	    Returns:

	    - U: Left singular vectors of shape (m, k)
	    
	    - S: Singular values of shape (k,)
	   
	    - Vt: Right singular vectors of shape (k, n)"""
	   
	m, n = A.shape

	    ell = k + p  # Sketched dimension

	    # 1. Initialize random Gaussian sketch matrix

	    Omega = np.random.randn(n, ell) # 2. Form initial subspace Y = A * Omega

	    Y = A @ Omega # 3. Subspace Iteration (Power Iterations) # This sharpens the dominant singular spaces

	    Q, _ = qr(Y, mode='economic')

	    for _ in range(q): # Multiply by A^T and re-orthogonalize

	        Z = A.T @ Q

	        Q, _ = qr(Z, mode='economic') # Multiply by A and re-orthogonalize

	        Y = A @ Q

	        Q, _ = qr(Y, mode='economic') # Q now forms an orthonormal basis for the range of A (size m x ell)  
  
	    # 4. Project matrix A down to a much smaller matrix B (size ell x n)

	    B = Q.T @ A # 5. Compute standard SVD on the small matrix B

	    U_tilde, S, Vt = np.linalg.svd(B, full_matrices=False) # 6. Map left singular vectors back to the original dimension

	    U = Q @ U_tilde # 7. Truncate to the desired target rank k

	    return U[:, :k], S[:k], Vt[:k, :] 

	# ==========================================

	# Example Usage:

	# ==========================================

	if __name__ == "__main__": # Create a synthetic low-rank matrix with some noise

	    m, n = 2000, 1000

	    true_rank = 50

	    print(f"Generating synthetic matrix of size {m}x{n}...")

	    np.random.seed(42)

	    L = np.random.randn(m, true_rank)

	    R = np.random.randn(true_rank, n)

    A = L @ R + 0.01 * np.random.randn(m, n) # Apply Randomized Subspace Iteration for rank k = 50 

	    k = 50

	    print(f"Running Randomized Subspace Iteration (k={k}, q=2)...")

	    U, S, Vt = randomized_subspace_iteration(A, k, q=2, p=10)

	    print("Computed Shapes:")

	    print(f"U: {U.shape}")

	    print(f"S: {S.shape}")

	    print(f"Vt: {Vt.shape}")

2. Matrix Completion via Alternating Projections: Solves incomplete datasets by iteratively filling missing entries using low-rank SVD reconstructions combined with observation masks.

Mathematical Formulation

Let M in Rm*n be a partially observed matrix. Let Ω be the set of indices (i, j) where entries are known.

We define the observation projection operator PΩ(X) as: [PΩ(X)]ij={Xij, (i,j)EΩ
								          																													{0i (i,j)∉Ω		

Its complement PΩ⊥(X) handles the unobserved entries: [P1/Ω(X)]ij= {0 (i,j)EΩ
								          																												  {Xij, (i,j)∉Ω
The Alternating Projections Algorithm: To find a low-rank matrix X of rank r that matches the known entries, we alternate between enforcing the low-rank constraint and enforcing the known data constraints:

1. Initialization: Initialize X0 by filling missing entries with zeros or the mean of the observed values.
2. Low-Rank Projection: Compute the truncated Singular Value Decomposition (SVD) of the current estimate Xt to project it onto the set of rank-r matrices: ℋr(Xr)=UrΣrVrT 
3. Data Consistency Projection: Replace the entries corresponding to the known observations with the true data M, while keeping the low-rank estimates for the missing entries: Xt+1=PΩ(M)+P1/Ω(ℋr(Xr))
4. Repeat steps 2 and 3 until convergence.

Python Implementation: Here is a clean, efficient implementation using NumPy:

	import numpy as np

	def matrix_completion_alt_projections(M, mask, r, max_iters=100, tol=1e-4):

	    """Completes a partially observed matrix using alternating projections.

	    Parameters:

	    - M: Input matrix of shape (m, n) with zeros or placeholders at missing entries.

	    - mask: Boolean matrix of shape (m, n), True where entries are observed.

	    - r: Target low-rank constraint.

	    - max_iters: Maximum number of iterations.
	   
	    - tol: Convergence tolerance threshold.
	    
	    Returns:

	    - X: Completed matrix of shape (m, n).""" # Initialize X by filling missing entries with the mean of observed values
	    
	    observed_vals = M[mask]

	    fill_value = np.mean(observed_vals) if observed_vals.size > 0 else 0.0

	    X = np.copy(M)

	    X[~mask] = fill_value

	    for iteration in range(max_iters):

	        X_old = np.copy(X) # 1. Low-Rank Projection via Truncated SVD

	        U, S, Vt = np.linalg.svd(X, full_matrices=False) # Keep top r singular components

	        U_r = U[:, :r]
	
	        S_r = np.diag(S[:r])

	        Vt_r = Vt[:r, :]

	        X_low_rank = U_r @ S_r @ Vt_r # 2. Data Consistency Projection (Enforce known observations)

	        X = M * mask + X_low_rank * (~mask) # Check for convergence (relative change in Frobenius norm)

	        diff = np.linalg.norm(X - X_old) / (np.linalg.norm(X_old) + 1e- térmica)

	        if diff < tol:

	            print(f"Converged at iteration {iteration+1}")

	            break

	    return X

	# ==========================================

	# Example Usage:

	# ==========================================

	if __name__ == "__main__":

	    np.random.seed(42)

	    m, n, r_true = 100, 100, 5 # Generate a synthetic low-rank matrix

	    L = np.random.randn(m, r_true)

	    R = np.random.randn(r_true, n)

	    M_true = L @ R # Create a random observation mask (e.g., 50% observed)

	    mask = np.random.rand(m, n) < 0.5

	    M_observed = M_true * mask # Run matrix completion for rank r = 5

	    print("Running Matrix Completion via Alternating Projections...")

	    M_completed = matrix_completion_alt_projections(M_observed, mask, r=5) # Evaluate reconstruction error on missing entries

	    error = np.linalg.norm(M_true[~mask] - M_completed[~mask]) / np.linalg.norm(M_true[~mask])

	    print(f"Relative error on missing entries: {error:.4f}")

Note: For massive datasets, standard full SVD inside the loop can become a bottleneck; replacing np.linalg.svd with randomized SVD speeds up each iteration significantly.

3. Subspace Stability Safeguards: Incorporates power iterations during the randomized projection step to ensure accuracy even when singular values decay gradually.

Mathematical Formulation: 

When computing a low-rank approximation of a matrix A in R̃m*n, a standard single-pass random sketch 

Y = AΩ can struggle if the singular values σi decay very gradually (i.e., σk+1 is close in magnitude to σk). This causes the subspace to capture unwanted high-frequency noise from the tail.

The Subspace Stability Safeguard (Power Iteration): To artificially widen the gap between the target singular values and the tail, we apply the operator (A AT)q A to the random matrix Ω. In practice, this is implemented stably via alternating multiplications with A and AT interspersed with QR decompositions to prevent numerical overflow:

 1. Initial random sketch: Yo=AΩ
 2. For q power iterations (j = 1, 2,..., q):
   * Orthonormalize current basis: Qj-1, R = qr(Yj-1)
   * Form transpose product: Zj = ATQ_{j-1}
   * Orthonormalize: Q̃j,R̃ = qr(Zj).   
   * Form forward product: Yj = A˜Qj
   
Spectral Effect on Error Bounds: Mathematically, applying q power iterations transforms the effective singular values of the matrix from σj to σj2q+1. The theoretical approximation error bound is thus improved from a factor dependent on σk+1/σk to: (σk+1/σk)2q+1

Because 2q+1 grows quickly (e.g., for q=2, the power is 5), even a small number of power iterations drastically suppresses the relative weight of the tail singular values, ensuring robust subspace stability.

Python Implementation: Here is a focused implementation emphasizing the stabilization loop via alternating power iterations and QR stabilization:

	import numpy as np

	from scipy.linalg import qr

	def stabilized_subspace_iteration(A, k, q=2, p=10):

	    """Computes a randomized range approximation with power iteration safeguards.    
    Parameters:

	    - A: Input matrix of shape (m, n)

	    - k: Target rank
	    
	    - q: Number of power iterations (safeguard for slow singular value decay)

	    - p: Oversampling parameter    

	    Returns:

	    - Q: Orthonormal basis matrix of shape (m, k + p) capturing the stable subspace"""

	    m, n = A.shape

	    ell = k + p  # Sketched dimension

	    # 1. Draw standard Gaussian random matrix

	    Omega = np.random.randn(n, ell) # 2. Initial random projection

	    Y = A @ Omega

	    Q, _ = qr(Y, mode='economic')  # 3. Power Iteration Safeguard Loop

	    # Alternating multiplication prevents numerical rank-deficiency/overflow

	    for _ in range(q): # Backward pass: project onto row space

	        Z = A.T @ Q

	        Q, _ = qr(Z, mode='economic') # Forward pass: project onto column space

	        Y = A @ Q

	        Q, _ = qr(Y, mode='economic')

	    return Q[:, :k]  # Return stable basis truncated to rank k

	# ==========================================

	# Example Usage:

	# ==========================================

	if __name__ == "__main__": # Create a matrix with slowly decaying singular values

	    m, n = 1000, 500

	    np.random.seed(42) # Construct matrix with a slow geometric decay in singular values

	    U_true, _ = qr(np.random.randn(m, m), mode='economic')

	    V_true, _ = qr(np.random.randn(n, n), mode='economic')

	    singular_values = np.logspace(0, -3, n) # Slow decay

	    A = U_true[:, :n] @ np.diag(singular_values) @ V_true

	    k = 30

	    print(f"Extracting rank-{k} stable subspace with q=3 power iterations...")

	    Q_stable = stabilized_subspace_iteration(A, k, q=3, p=10)

	    print(f"Stable subspace basis shape: {Q_stable.shape}")