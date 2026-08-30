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