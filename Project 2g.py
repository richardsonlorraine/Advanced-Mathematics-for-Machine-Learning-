import numpy as np
def analytical_surface(x, y):
    """Example test surface: a combination of sine waves and paraboloids."""
    return np.sin(x) * np.cos(y) + 0.1 * (x2 + y2)
def compute_hessian_and_concavity(func_derivs, x_vals, y_vals):
    """Computes the 2x2 analytical Hessian matrix and evaluates concavity measures. func_derivs must return: f, f_xx, f_yy, f_xy"""
    X, Y = np.meshgrid(x_vals, y_vals) # Evaluate function and second-order partial derivatives analytically
    f, f_xx, f_yy, f_xy = func_derivs(X, Y) # Construct the 2x2 Hessian matrix components for every point
    # H = [[f_xx, f_xy], [f_xy, f_yy]] (assuming Clairaut's theorem f_xy == f_yx)
    determinant = (f_xx * f_yy) - (f_xy  2)
    trace = f_xx + f_yy # Compute eigenvalues of the 2x2 Hessian matrices efficiently
    # Trace/2 +/- sqrt((Trace/2)^2 - Determinant)
    term = np.sqrt(np.maximum(0, (trace / 2)2 - determinant))
    lambda_1 = (trace / 2) + term
    lambda_2 = (trace / 2) - term
    return {'X': X, 'Y': Y, 'Hessian_xx': f_xx, 'Hessian_yy': f_yy, 'Hessian_xy': f_xy, 'Determinant': determinant, 'Trace': trace, 'Max_Curvature': lambda_1, 'Min_Curvature': lambda_2} # --- Example Usage ---
# Analytical derivatives for f(x,y) = sin(x)*cos(y) + 0.1*(x^2 + y^2)
def sample_surface_derivs(x, y):
    f = np.sin(x) * np.cos(y) + 0.1 * (x2 + y2)
    f_xx = -np.sin(x) * np.cos(y) + 0.2
    f_yy = -np.sin(x) * np.cos(y) + 0.2
    f_xy = -np.cos(x) * np.sin(y)
    return f, f_xx, f_yy, f_xy # Define grid points
x = np.linspace(-3, 3, 50)
y = np.linspace(-3, 3, 50) # Run curvature mapping
mapping = compute_hessian_and_concavity(sample_surface_derivs, x, y)
print("Hessian Determinant shape:", mapping['Determinant'].shape)
print("Max Curvature range:", mapping['Max_Curvature'].min(), "to", mapping['Max_Curvature'].max())