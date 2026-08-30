import numpy as np
class DampedNewtonOptimizer:
    def __init__(self, objective_fn, grad_fn, hessian_fn, lr=1.0, damping=1e-3, max_iter=50, tol=1e-6):
        self.objective_fn = objective_fn
        self.grad_fn = grad_fn
        self.hessian_fn = hessian_fn
        self.lr = lr
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol
        self.history = []
    def optimize(self, x_init):
        x = np.array(x_init, dtype=float)
        self.history = [x.copy()]
        for i in range(self.max_iter):
            grad = self.grad_fn(x) # Check convergence via gradient norm
            if np.linalg.norm(grad) < self.tol:
                print(f"Converged at iteration {i} (Gradient norm: {np.linalg.norm(grad):.2e})")
                break
            H = self.hessian_fn(x) # Apply Levenberg-Marquardt damping to handle non-convexity/negative eigenvalues
            # H_damped = H + lambda * I
            H_damped = H + self.damping * np.eye(len(x))
            try: # Solve linear system H_damped * delta = -grad instead of explicit inverse (more stable)
                # delta = - H_damped^(-1) * grad
                delta = np.linalg.solve(H_damped, -grad)
            except np.linalg.LinAlgError:
                print("Singular Hessian encountered; falling back to gradient descent step.")
                delta = -self.lr * grad # Parameter update with learning rate control
            x += self.lr * delta
            self.history.append(x.copy())
        return x, self.history # --- 1. Define Objective: Rosenbrock Function & Curvature Components ---
def rosenbrock(x):
    return (1 - x[0])2 + 100.0 * (x[1] - x[0]2)2
def rosenbrock_gradient(x): # First-order derivative (Gradient vector)
    dx0 = -2.0 * (1 - x[0]) - 400.0 * x[0] * (x[1] - x[0]2)
    dx1 = 200.0 * (x[1] - x[0]2)
    return np.array([dx0, dx1])
def rosenbrock_hessian(x): # Second-order derivative (Hessian matrix mapping local curvature)
    d2_dx0_2 = 2.0 - 400.0 * x[1] + 1200.0 * (x[0]2)
    d2_dx0_dx1 = -400.0 * x[0]
    d2_dx1_2 = 200.0
    return np.array([[d2_dx0_2, d2_dx0_dx1], [d2_dx0_dx1, d2_dx1_2]]) # 2. Execution & Trajectory Inspection 
initial_point = [-1.2, 1.0]
optimizer = DampedNewtonOptimizer(objective_fn=rosenbrock, grad_fn=rosenbrock_gradient, hessian_fn =rosenbrock_hessian, lr=0.8, damping=1e-2)
optimal_params, path = optimizer.optimize(initial_point)
print(f"\n--- Optimization Results ---")
print(f"Starting Point:       {initial_point}")
print(f"Optimal Parameters:   {optimal_params}")
print(f"Final Objective Loss: {rosenbrock(optimal_params):.2e}")
print(f"Total Steps Taken:    {len(path) - 1}")