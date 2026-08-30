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