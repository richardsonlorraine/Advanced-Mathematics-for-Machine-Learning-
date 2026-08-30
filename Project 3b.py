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