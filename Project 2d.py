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