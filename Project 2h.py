import numpy as np
def objective_function(x): # Non-convex toy surface: Rosenbrock-style basin
    return (1 - x[0])2 + 100 * (x[1] - x[0]2)2
def gradient(x):
    df_dx0 = -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]2)
    df_dx1 = 200 * (x[1] - x[0]2)
    return np.array([df_dx0, df_dx1])
def optimize_with_momentum(starting_point, learning_rate=0.001, beta=0.9, steps=1000):
    x = np.array(starting_point, dtype=float)
    v = np.zeros_like(x)
    for _ in range(steps):
        grad = gradient(x) # Velocity update incorporating past gradients (momentum)
        v = beta * v + learning_rate * grad
        x -= v
    return x # Example Usage:
opt_point = optimize_with_momentum(starting_point=[-1.2, 1.0])
print(f"Optimized parameters: {opt_point}")
print(f"Final loss value:     {objective_function(opt_point):.6f}")