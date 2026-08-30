Project 2: Second-Order Optimization & Hessian Landscapes: 

While standard gradient descent relies exclusively on first-order derivatives, advanced deep learning architectures and non-convex loss surfaces leverage second-order optimization methods that incorporate curvature information via the Hessian matrix H: Hij=∂2L/∂θi∂θj
* Newton-Raphson Updates: θt+1=θt-H-1f∂L(θt), which scales parameter updates by local surface curvature to bypass ravines and saddle points.

Mathematical Formulation: To find the minimum of a twice-differentiable scalar loss function L(θ) where θ in Rd, the standard gradient descent method uses only first-order gradients. However, when the loss surface features ill-conditioned ravines, sharp ridges, or saddle points, gradient descent oscillates wildly.

The Newton-Raphson method uses a second-order Taylor series approximation of the loss function around the current parameter vector θt: L(θ1 + Δθ)≈L(θ1)+∇L(θ1)TΔθ+1/2ΔθTH(θ1)Δθ
Where:

 * ∇L(θt) in Rd is the gradient vector (first derivative).
 * H(θt) = ∇2L(θt) in Rd*d is the Hessian matrix (second derivative representing local surface curvature).

To find the step Δθ that minimizes this quadratic approximation, we take the derivative with respect to Δθ and set it to zero: ∇L(θ1)+H(θt)Δθ=0=>Δθ=-H(θt)-1∇L(θt)

Thus, the parameter update rule becomes: θt+1=θ1-H(θt)-1∇L(θt)

Curvature Scaling Benefits

 * In Ravines: The Hessian normalizes directions of high curvature (steep walls) and low curvature (flat valley floor), preventing oscillations and speeding up progress along the minimum.
 * At Saddle Points: The inverse Hessian flips directions associated with negative curvature (saddle points or local maxima), actively repelling the optimizer away from unstable points where standard gradient descent stalls.

Python Implementation: Here is a clean implementation demonstrating Newton-Raphson optimization on a non-convex function (Booth function) that features challenging ravines and saddle points:

	import numpy as np

	def booth_function(theta):

	    """The Booth function: a classic test function with a steep ravine.

	    Global minimum is at (1, 3) with value 0."""

	    x, y = theta[0], theta[1]

	    return (x + 2*y - 7)2 + (2*x + y - 5)2

	def booth_gradient(theta):

	    """First derivative (Gradient vector of size 2)"""

	    x, y = theta[0], theta[1]

	    df_dx = 2 * (x + 2*y - 7) + 4 * (2*x + y - 5)

	    df_dy = 4 * (x + 2*y - 7) + 2 * (2*x + y - 5)

	    return np.array([df_dx, df_dy])

	def booth_hessian(theta):

	    """Second derivative (Hessian matrix of size 2x2)"""

	    # d2f/dx2 = 2 + 8 = 10

	    # d2f/dy2 = 8 + 2 = 10

	    # d2f/dxdy = 4 + 4 = 8

	    return np.array([[10.0, 8.0], [8.0, 10.0]])

	def newton_raphson_optimizer(grad_fn, hess_fn, init_theta, max_iters=50, tol=1e-6):

	    """Performs Newton-Raphson optimization."""

	    theta = np.array(init_theta, dtype=float)

	    history = [theta.copy()]

	    for i in range(max_iters):

	        grad = grad_fn(theta) # Check for convergence (gradient close to zero)

	        if np.linalg.norm(grad) < tol:

	            print(f"Converged successfully at iteration {i}")

	            break

	        hess = hess_fn(theta) # Solve H * delta_theta = grad instead of explicit inversion for numerical stability

	        delta_theta = np.linalg.solve(hess, grad) # Newton-Raphson Update Step

	        theta = theta - delta_theta

	        history.append(theta.copy())

	    return theta, history

	# ==========================================

		# Example Usage:

	# ==========================================

	if __name__ == "__main__": # Start far from the global minimum (1, 3)

	    initial_guess = [0.0, 0.0]

	    print(f"Starting Newton-Raphson optimization from {initial_guess}...")

	    optimal_theta, path = newton_raphson_optimizer(booth_gradient, booth_hessian, initial_guess)

	    print(f"Optimal parameters found: {optimal_theta}")

	    print(f"Minimum loss value: {booth_function(optimal_theta):.6f}")

	    print(f"Total iterations taken: {len(path) - 1}")

* Quasi-Newton (BFGS / L-BFGS): Approximates the inverse Hessian iteratively, circumventing the prohibitive O(d3) computational complexity of direct matrix inversion in high-dimensional parameter spaces.

Quasi-Newton optimization (BFGS and L-BFGS), which avoids the heavy O(d3) cost of explicit matrix inversion.

Mathematical Formulation: Instead of computing or inverting the full d*d Hessian matrix Ht at every iteration (which takes O(d3) time), Quasi-Newton methods iteratively build up an approximation of the inverse Hessian, denoted as Bt approx Ht-1, using only sequential gradient vectors.

The BFGS Update Rule: Let Δθt=θt+1-θt be the parameter step and Δgt = ∇L(θt+1)-∇L(θt) be the change in gradients. The inverse Hessian approximation Bt+1 is updated via the secant equation using the BFGS formula:

Bt+1=(I-ptΔθtΔgTt)Bt(I-ptΔgtΔθTt)+ptΔθtΔθTt

Where the scaling factor is: pt=1/ΔgTtΔθt

This formulation keeps computation down to O(d^2) per iteration.

The L-BFGS Adaptation (Limited-Memory): In high-dimensional spaces (e.g., millions of parameters), storing the full d*d matrix Bt requires too much memory (O(d2) space). L-BFGS solves this by only storing the last m vector pairs of Δθ and Δg (typically m in [5, 20]).

Using a two-loop recursion algorithm, L-BFGS computes the product Bt∇L(θt) implicitly on the fly, reducing memory complexity to O(md) and time complexity per step to O(md).

Python Implementation: In practice, high-performance L-BFGS and BFGS implementations are built into optimization libraries like SciPy. Here is how to use SciPy's minimize function with the L-BFGS-B solver for an unconstrained or bound-constrained multi-dimensional problem:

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

Information-Theoretic Divergences: Probabilistic modeling and generative frameworks (such as Variational Autoencoders) require rigorous measures of distributional distance rather than simple Euclidean metrics.

* Kullback-Leibler (KL) Divergence: Measures the asymmetry in how one probability distribution P diverges from a reference distribution Q:DKL(P||Q)=ƒ∞p(x)log(P(x)/q(x))dx

Mathematical Formulation

Continuous Distributions: For two continuous probability density functions p(x) and q(x) defined over a continuous variable x, the KL divergence from Q to P is defined as: DKL(P||Q)=ƒ∞p(x)log(P(x)/q(x))dx

Discrete Distributions: For discrete probability mass functions P and Q over the same probability space, the formula translates to a summation: DKL(P||Q)=∑i p(i)log(P(i)/Q(i)

Key Properties

 * Asymmetry: DKL(P||Q) ≠ DKL(Q||P). It is not a true distance metric because it lacks symmetry and the triangle inequality.
 * Non-Negativity (Gibbs' Inequality): DKL(P||Q)>=0, with equality holding if and only if P=Q almost everywhere.
 * Information Interpretation: It measures the expected excess surprise or extra bits required to code samples from P when using an optimal code based on Q instead of P.
 
Python Implementation: Here is how to compute KL divergence in Python using NumPy and SciPy. We look at both discrete distributions and the analytical formula for two 1D Gaussian distributions (frequently used in Variational Autoencoders):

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

 * Cross-Entropy Minimization: Optimizing cross-entropy loss directly minimizes KL divergence when the true data distribution P is fixed, serving as the universal foundation for classification objectives.
 
Mathematical Formulation: To understand why minimizing cross-entropy is equivalent to minimizing KL divergence, let's look at their mathematical relationship. The Kullback-Leibler divergence between the true (Edata distribution P and a model's predicted distribution Q is: DKL(P||Q)=ƒ∞p(x)log(P(x)/q(x))dx

Using logarithm properties, we can expand this into two parts: DKL(P||Q)=∑i p(i)log(P(i)/Q(i)

Rewriting this using expectation notation: DKL(P||Q)=ƒ∞p(x)log(P(x)/q(x))dx

Where:

 * H(P) = -∫p(x)log(p(x))dx is the Shannon entropy of the true distribution P.
 * H(P, Q) = -∫p(x)log(q(x))dx is the Cross-Entropy between P and Q.
 
The Optimization Insight: When training a machine learning model, the true data distribution P is fixed (it is defined by your dataset labels). Therefore, its entropy H(P) is a constant. Consequently, minimizing the cross-entropy H(P,Q) with respect to the model parameters directly minimizes the KL divergence DKL(P||Q), forcing the model's predicted distribution Q to match the true target distribution P.

Discrete Form for Classification: For a single multi-class data point where the true label is a one-hot vector y (where yc=1 for the correct class and 0 otherwise) and the model outputs predicted probabilities ŷ, the cross-entropy loss simplifies to: ℒCE=-∑cyclog(ŷc)=-log(ŷtrue-class)

Python Implementation: Here is how cross-entropy is computed and minimized in Python using NumPy and PyTorch (the standard deep learning framework for classification tasks):

	import numpy as np

	def cross_entropy_loss_np(y_true, y_pred, eps=1e-15):

	    """Computes categorical cross-entropy loss between true and predicted probabilities.    
    Parameters:

    - y_true: One-hot encoded true labels of shape (N, C)
    - y_pred: Predicted probability distributions of shape (N, C)
    - eps: Small constant for numerical stability against log(0)  
      
    Returns:
    - loss: Mean cross-entropy scalar"""
    
    y_pred = np.clip(y_pred, eps, 1.0 - eps) # Cross-entropy formula: - sum(y_true * log(y_pred)) / N

    return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

	# ==========================================

	# Example Usage (NumPy):

	# ==========================================

	if __name__ == "__main__": # 3 samples, 4 classes

	    # Sample 0 is class 1, Sample 1 is class 2, Sample 2 is class 0

	    y_true = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]) # Model predictions (e.g., outputs of a Softmax function)

	    # Model A: Confident and mostly correct predictions

	    y_pred_good = np.array([[0.05, 0.85, 0.05, 0.05], [0.10, 0.10, 0.70, 0.10], [0.80, 0.10, 0.05, 0.05]]) # Model B: Poor predictions

	    y_pred_bad = np.array([[0.40, 0.20, 0.20, 0.20], [0.10, 0.60, 0.20, 0.10], [0.20, 0.20, 0.40, 0.20]])    

	    loss_good = cross_entropy_loss_np(y_true, y_pred_good)

	    loss_bad = cross_entropy_loss_np(y_true, y_pred_bad)   
 
 		  print(f"Cross-Entropy Loss (Good Model): {loss_good:.4f}")

	   print(f"Cross-Entropy Loss (Bad Model):  {loss_bad:.4f}")

Second-Order Optimization & Hessian Landscapes

The Concept: First-order gradient descent only uses the slope ∇L, often struggling in ill-conditioned optimization landscapes (ravines, steep canyons, or saddle points).

Second-order optimization incorporates local curvature via the Hessian matrix Hij = ∂2L/∂θi∂θj. Because computing and inverting full Hessians is computationally prohibitive O(d3), advanced optimizers like L-BFGS approximate the inverse Hessian iteratively using a history of past gradients.

Python Implementation: This example demonstrates a custom Quasi-Newton optimization routine using SciPy's L-BFGS-B solver on a non-convex objective function, showcasing how second-order updates navigate difficult landscapes.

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

	result = minimize(fun=rosenbrock_function, x0=initial_guess, jac=rosenbrock_gradient, method='L-BFGS-B', options={'disp': True, 'maxiter': 100})

	print(f"\nOptimization Success: {result.success}")

	print(f"Optimal Parameters:   {result.x}")

	print(f"Final Minimum Loss:   {result.fun:.6f}")

Here is an extended, production-grade implementation of Second-Order Optimization. Instead of relying on a black-box library solver, this custom implementation builds a Damped Newton-Raphson Optimizer from scratch using explicit analytical Hessians and gradient vectors. It incorporates Levenberg-Marquardt damping λI to handle non-convex saddle points and ensure numerical stability when the Hessian matrix is ill-conditioned.

Extended Implementation: Custom Damped Newton-Raphson Optimizer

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

	                print(f"Converged at iteration {i} (Gradient norm:
 {np.linalg.norm(grad):.2e})")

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

Key Enhancements in This Version:

1. Explicit Curvature Mapping: Directly computes the 2*2 analytical Hessian matrix at every step to evaluate local surface concavity. To implement Explicit Curvature Mapping using the analytical Hessian matrix for local surface concavity, we need both the mathematical formulation and a practical Python implementation (using NumPy). Here is the complete guide.

1. Mathematical Formulation: Given a differentiable scalar function representing a surface z=f(x, y), the local surface concavity and curvature characteristics at any point (x, y) are determined by its Hessian matrix (H).

The 2x2 analytical Hessian matrix is composed of second-order partial derivatives:
H = [∂2f/∂x2 ∂2f/∂x∂y]
    [∂2f/∂y∂x ∂2f/∂y2]

To evaluate local surface concavity and principal curvatures from H:

 * Determinant det(H): det(H)=fxxfyy-(fxy)2. Determines if the point is elliptic det > 0, peak/pit, hyperbolic det < 0, saddle), or parabolic det = 0.
 * Trace tr(H): tr(H)=fxx+fyy. Related to the mean curvature. If negative at a critical point, it indicates local downward concavity (maxima).
 * Eigenvalues λ1, λ2: The eigenvalues of H give the maximum and minimum normal curvatures at that point.
 
2. Python Implementation: Here is a complete, vectorized Python script using NumPy that computes the 2x2 analytical Hessian matrix and evaluates surface concavity across a 2D grid for a given analytical function.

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

Note: If your surface is defined purely as discrete point cloud data (without an analytical formula), you would replace the analytical derivatives with finite-difference approximations or local quadratic surface fitting to estimate fxx, f_{yy}, and f_{xy}.

2. Levenberg-Marquardt Damping (damping * np.eye): Adds a diagonal shift to the Hessian to prevent divergence or matrix singularity when traversing saddle points or non-convex walls.
3. Numerical Stability via np.linalg.solve: Avoids expensive and numerically unstable direct matrix inversion (H-1) by solving the linear system Hδθ=-∇L directly.

Gradient Descent with Momentum (Simulating Hessian Awareness): While full second-order Hessian inversions are computationally expensive, momentum-based optimizers use velocity vectors to simulate second-order trajectory smoothing, helping models barrel through ravines and local saddles.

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

Kullback-Leibler (KL) Divergence in PyTorch: In probabilistic models like Variational Autoencoders (VAEs), KL divergence acts as a regularization term forcing the latent distribution to approximate a standard Gaussian N /0, I.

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