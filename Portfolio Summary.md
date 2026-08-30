Portfolio Summary

Project 1: Advanced Matrix Factorization & Singular Value Decomposition (SVD)
 * Exact & Truncated SVD Pipelines: Builds custom truncated SVD engines from scratch using NumPy to project high-dimensional data into low-rank latent subspaces while retaining maximum variance.
 * Randomized SVD & Sketching: Implements Halko et al.'s randomized SVD algorithm, utilizing Gaussian sketching matrices (Ω) and subspace power iterations to efficiently bypass the computational bottlenecks of exact SVD on massive datasets.
 * Matrix Completion via Alternating Projections: Resolves missing data challenges in partially observed matrices by iteratively alternating between low-rank SVD projections and data consistency constraints governed by observation masks.

Project 2: Second-Order Optimization & Hessian Landscapes
 * Curvature-Aware Optimization: Moves beyond standard first-order gradient descent by incorporating local surface curvature via analytical Hessian matrices and second-order Taylor series approximations.
 * Damped Newton-Raphson & Quasi-Newton Methods: Circumvents the O(d3) complexity of direct matrix inversion using L-BFGS and a custom Damped Newton-Raphson optimizer featuring Levenberg-Marquardt diagonal shifts (λI) to handle non-convex saddle points.
 * Information-Theoretic Divergences: Connects cross-entropy minimization directly to Kullback-Leibler divergence, providing robust theoretical foundations for probabilistic classification and generative modeling frameworks like Variational Autoencoders.

Project 3:  & Riemannian Geometry
 * Local Tangent Space Approximations: Overcomes the limitations of global Euclidean distances by constructing local tangent spaces through Principal Component Analysis (Local PCA) over k-nearest neighbor patches.
 * Riemannian Pull-Back Metrics: Formulates pull-back metric tensors (G(z) = JTJ) using neural network decoder Jacobians to accurately measure true lengths and angles along curved latent spaces.
 * Adaptive Kernel Weighting: Transforms tangent coordinate projections into exponential kernel affinities, establishing a rigorous mathematical precursor for non-linear dimensionality reduction algorithms.