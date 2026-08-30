import numpy as np
from scipy.optimize import minimize
def rosenbrock_function(x):
    """Non-convex Rosenbrock function (classic test bed for second-order optimizers)."""
    return (1 - x[0])**2 + 100.0 * (x[1] - x[0]**2)**2
def rosenbrock_gradient(x):
    """Analytical gradient of the Rosenbrock function."""
    dx0 = -2.0 * (1 - x[0]) - 400.0 * x[0] * (x[1] - x[0]**2)
    dx1 = 200.0 * (x[1] - x[0]**2)
    return np.array([dx0, dx1]) # --- Execution Example ---
initial_guess = [-1.2, 1.0 # L-BFGS-B approximates inverse Hessian behavior using gradient history
result = minimize(fun=rosenbrock_function, x0=initial_guess, jac=rosenbrock_gradient, method='L-BFGS-B',
options={'disp': True, 'maxiter': 100})
print(f"\nOptimization Success: {result.success}")
print(f"Optimal Parameters:   {result.x}")
print(f"Final Minimum Loss:   {result.fun:.6f}")