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
            self.fit_randomized_svd(X_filled) # Reconstruct low-rank approximation: A_approx = U * S * Vt + mean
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