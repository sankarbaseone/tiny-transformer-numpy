"""
Optimizers for training the Transformer.

This module implements:
- SGD (Stochastic Gradient Descent)
- Adam (Adaptive Moment Estimation)
"""

import numpy as np


class SGD:
    """
    Stochastic Gradient Descent optimizer.
    
    Updates parameters using: param = param - learning_rate * gradient
    """
    
    def __init__(self, learning_rate=0.01):
        """
        Initialize SGD optimizer.
        
        Args:
            learning_rate: Learning rate for parameter updates
        """
        self.learning_rate = learning_rate
    
    def update(self, param, grad):
        """
        Update parameter using gradient.
        
        Args:
            param: Parameter array to update
            grad: Gradient w.r.t. parameter
            
        Returns:
            Updated parameter
        """
        return param - self.learning_rate * grad
    
    def __repr__(self):
        return f"SGD(lr={self.learning_rate})"


class Adam:
    """
    Adam optimizer (Adaptive Moment Estimation).
    
    Implements the Adam optimization algorithm with momentum and adaptive learning rates.
    """
    
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """
        Initialize Adam optimizer.
        
        Args:
            learning_rate: Learning rate
            beta1: Exponential decay rate for first moment estimates
            beta2: Exponential decay rate for second moment estimates
            epsilon: Small constant for numerical stability
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        # Moment estimates (initialized on first update)
        self.m = {}  # First moment (mean)
        self.v = {}  # Second moment (variance)
        self.t = 0   # Time step
    
    def step(self):
        """Increment time step."""
        self.t += 1
    
    def update(self, param, grad, param_id=None):
        """
        Update parameter using Adam algorithm.
        
        Args:
            param: Parameter array to update
            grad: Gradient w.r.t. parameter
            param_id: Unique identifier for this parameter (for storing moments)
            
        Returns:
            Updated parameter
        """
        if param_id is None:
            param_id = id(param)
        
        # Initialize moments if first time seeing this parameter
        if param_id not in self.m:
            self.m[param_id] = np.zeros_like(param)
            self.v[param_id] = np.zeros_like(param)
        
        # Update biased first moment estimate
        self.m[param_id] = self.beta1 * self.m[param_id] + (1 - self.beta1) * grad
        
        # Update biased second moment estimate
        self.v[param_id] = self.beta2 * self.v[param_id] + (1 - self.beta2) * (grad ** 2)
        
        # Compute bias-corrected first moment estimate
        m_hat = self.m[param_id] / (1 - self.beta1 ** self.t)
        
        # Compute bias-corrected second moment estimate
        v_hat = self.v[param_id] / (1 - self.beta2 ** self.t)
        
        # Update parameters
        update = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
        
        return param - update
    
    def reset(self):
        """Reset optimizer state."""
        self.m = {}
        self.v = {}
        self.t = 0
    
    def __repr__(self):
        return f"Adam(lr={self.learning_rate}, beta1={self.beta1}, beta2={self.beta2})"


class LearningRateScheduler:
    """
    Learning rate scheduler for warmup and decay.
    
    Implements the learning rate schedule from "Attention is All You Need":
    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
    """
    
    def __init__(self, d_model, warmup_steps=4000, factor=1.0):
        """
        Initialize learning rate scheduler.
        
        Args:
            d_model: Model dimension
            warmup_steps: Number of warmup steps
            factor: Scaling factor for learning rate
        """
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self.step = 0
    
    def get_lr(self):
        """
        Get current learning rate.
        
        Returns:
            Current learning rate
        """
        self.step += 1
        
        # Transformer learning rate schedule
        arg1 = self.step ** (-0.5)
        arg2 = self.step * (self.warmup_steps ** (-1.5))
        
        lr = self.factor * (self.d_model ** (-0.5)) * min(arg1, arg2)
        
        return lr
    
    def reset(self):
        """Reset scheduler."""
        self.step = 0
    
    def __repr__(self):
        return f"LRScheduler(d_model={self.d_model}, warmup={self.warmup_steps})"
