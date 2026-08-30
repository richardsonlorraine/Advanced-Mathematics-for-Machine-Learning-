import torch
import torch.nn.functional as F
def calculate_gaussian_kl_divergence(mu, log_var):
    """Computes analytical KL divergence between a learned Gaussian parameterized by (mu, log_var) and a standard normal distribution N(0, I).""" # KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_element = 1 + log_var - mu.pow(2) - log_var.exp()
    kl_div = -0.5 * torch.sum(kl_element, dim=-1)
    return torch.mean(kl_div) # Example Usage:
batch_size, latent_dim = 32, 16
mu_q = torch.randn(batch_size, latent_dim, requires_grad=True)
log_var_q = torch.zeros(batch_size, latent_dim, requires_grad=True) # log(1) = 0
loss = calculate_gaussian_kl_divergence(mu_q, log_var_q)
print(f"Calculated KL Divergence Loss: {loss.item():.4f}")