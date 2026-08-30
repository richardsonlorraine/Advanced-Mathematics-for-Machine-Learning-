import numpy as np
from scipy.optimize import minimize
def rosenbrock(x):
    """The Rosenbrock function (often used to test optimization performance on non-convex paths and narrow curved valleys).
    Global minimum is at x = [1, 1, ..., 1] with value 0."""
    return np.sum(100.0 * (x[1:] - x[:-1]2.0)2.0 + (1.0 - x[:-1])2.0)
def rosenbrock_deriv(x):
    """Analytical gradient of the Rosenbrock function."""
    xm = x[1:-1]
    xm_prev = x[:-2]
    xm_next = x[2:]   
    grad = np.zeros_like(x)
    grad[0] = -400.0 * x[0] * (x[1] - x[0]2.0) - 2.0 * (1.0 - x[0])
    grad[-1] = 200.0 * (x[-1] - x[-2]2.0)
    grad[1:-1] = (200.0 * (xm - xm_prev2.0) - 400.0 * xm * (xm_next - xm2.0) - 2.0 * (1.0 - xm))
    return grad
# ==========================================
# Example Usage:
# ==========================================
if __name__ == "__main__": # Dimension of the parameter space (e.g., 1000 parameters)
    d = 1000
    np.random.seed(42)
    initial_guess = np.random.uniform(-1.0, 1.0, d)    
    print(f"Running L-BFGS optimization on a {d}-dimensional Rosenbrock function...") # L-BFGS-B execution via SciPy
    result = minimize(fun=rosenbrock, x0=initial_guess, jac=rosenbrock_deriv, method='L-BFGS-B', options={'maxiter': 500, 'disp': True})    
    print("\nOptimization Results:")
    print(f"Success: {result.success}")
    print(f"Total iterations: {result.nit}")
    print(f"Final objective value: {result.fun:.6e}")
    print(f"First 5 parameters of optimal vector: {result.x[:5]}")