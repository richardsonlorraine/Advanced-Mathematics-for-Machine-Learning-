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