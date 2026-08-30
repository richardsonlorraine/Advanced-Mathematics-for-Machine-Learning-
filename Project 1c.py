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
    Y = A @ Omega # 3. Subspace Iteration (Power Iterations)
    # This sharpens the dominant singular spaces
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