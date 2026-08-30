import numpy as np
from scipy.special import rel_entr
def kl_divergence_discrete(P, Q):
    """Computes the discrete Kullback-Leibler divergence D_KL(P || Q).    
    Parameters:
    - P: Array-like representing target probability distribution (sums to 1).
    - Q: Array-like representing reference probability distribution (sums to 1).    
    Returns:
    - kl_div: Scalar KL divergence value."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float) # Use scipy's rel_entr for numerical stability and element-wise calculation
    # rel_entr(p, q) computes p * log(p / q)
    # Handle edge cases where P or Q might have zeros safely via masking
    return np.sum(np.where(P != 0, P * np.log(P / Q), 0))
def kl_divergence_gaussians(mu_p, sigma_p, mu_q, sigma_q):
    """Computes analytical KL divergence between two univariate Gaussian distributions:
    P = N(mu_p, sigma_p^2) and Q = N(mu_q, sigma_q^2)."""
    variance_ratio = (sigma_p  2) / (sigma_q  2)
    diff_means_sq = (mu_q - mu_p)  2    
    kl = 0.5 * (variance_ratio + diff_means_sq / (sigma_q  2) - 1.0 - np.log(variance_ratio))
    return kl
# ==========================================
# Example Usage:
# ==========================================
if __name__ == "__main__": # 1. Discrete distributions example
    P_dist = [0.36, 0.48, 0.16]
    Q_dist = [0.33, 0.33, 0.34]    
    kl_discrete = kl_divergence_discrete(P_dist, Q_dist)
    print(f"Discrete KL Divergence D_KL(P || Q): {kl_discrete:.4f}") # Verify asymmetry
    kl_discrete_reverse = kl_divergence_discrete(Q_dist, P_dist)
    print(f"Discrete KL Divergence D_KL(Q || P): {kl_discrete_reverse:.4f} (Asymmetric!)") # 2. Gaussian distributions example (Common in VAEs)
    mu_p, sigma_p = 1.0, 2.0
    mu_q, sigma_q = 0.0, 1.0    
    kl_gaussian = kl_divergence_gaussians(mu_p, sigma_p, mu_q, sigma_q)
    print(f"\nGaussian KL Divergence: {kl_gaussian:.4f}")