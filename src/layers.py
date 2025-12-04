"""
Core layers for Transformer architecture.

This module implements:
- Positional Encoding
- Feed-Forward Network
- Layer Normalization
"""

import numpy as np


class PositionalEncoding:
    """
    Adds positional information to input embeddings using sinusoidal functions.
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model, max_seq_len=5000):
        """
        Initialize Positional Encoding.
        
        Args:
            d_model: Model dimension (embedding size)
            max_seq_len: Maximum sequence length to support
        """
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Pre-compute positional encodings
        self.pe = self._create_positional_encoding()
    
    def _create_positional_encoding(self):
        """
        Create the positional encoding matrix.
        
        Returns:
            Positional encoding matrix of shape (max_seq_len, d_model)
        """
        pe = np.zeros((self.max_seq_len, self.d_model))
        
        # Create position indices
        position = np.arange(0, self.max_seq_len).reshape(-1, 1)
        
        # Create dimension indices
        div_term = np.exp(np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model))
        
        # Apply sine to even indices
        pe[:, 0::2] = np.sin(position * div_term)
        
        # Apply cosine to odd indices
        pe[:, 1::2] = np.cos(position * div_term)
        
        return pe
    
    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output tensor with positional encoding added
        """
        batch_size, seq_len, d_model = x.shape
        assert seq_len <= self.max_seq_len, f"Sequence length {seq_len} exceeds maximum {self.max_seq_len}"
        assert d_model == self.d_model, f"Model dimension mismatch: {d_model} vs {self.d_model}"
        
        # Add positional encoding to input
        # Broadcasting: (batch_size, seq_len, d_model) + (seq_len, d_model)
        return x + self.pe[:seq_len, :]
    
    def backward(self, grad_output):
        """
        Backward pass for positional encoding.
        
        Since PE is just added, gradient passes through unchanged.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        return grad_output
    
    def __call__(self, x):
        return self.forward(x)


class FeedForward:
    """
    Position-wise Feed-Forward Network.
    
    FFN(x) = max(0, xW1 + b1)W2 + b2
    
    Applies two linear transformations with a ReLU activation in between.
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Initialize Feed-Forward Network.
        
        Args:
            d_model: Model dimension (input/output size)
            d_ff: Hidden layer dimension
            dropout: Dropout rate
        """
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_p = dropout
        
        # Initialize weights using Xavier/Glorot initialization
        scale1 = np.sqrt(2.0 / (d_model + d_ff))
        scale2 = np.sqrt(2.0 / (d_ff + d_model))
        
        # First linear layer
        self.W1 = np.random.randn(d_model, d_ff) * scale1
        self.b1 = np.zeros(d_ff)
        
        # Second linear layer
        self.W2 = np.random.randn(d_ff, d_model) * scale2
        self.b2 = np.zeros(d_model)
        
        # Gradients
        self.dW1 = None
        self.db1 = None
        self.dW2 = None
        self.db2 = None
        
        # Cache for backward pass
        self.x = None
        self.hidden = None
        self.dropout_mask = None
    
    def relu(self, x):
        """ReLU activation function."""
        return np.maximum(0, x)
    
    def forward(self, x):
        """
        Forward pass through the feed-forward network.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        self.x = x
        
        # First linear transformation + ReLU
        # (batch_size, seq_len, d_model) @ (d_model, d_ff) -> (batch_size, seq_len, d_ff)
        self.hidden = self.relu(np.matmul(x, self.W1) + self.b1)
        
        # Second linear transformation
        # (batch_size, seq_len, d_ff) @ (d_ff, d_model) -> (batch_size, seq_len, d_model)
        output = np.matmul(self.hidden, self.W2) + self.b2
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass for feed-forward network.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        # Gradient for W2 and b2
        # grad_output: (batch, seq, d_model)
        # hidden: (batch, seq, d_ff)
        
        # Reshape for matrix multiplication
        grad_output_reshaped = grad_output.reshape(-1, self.d_model)
        hidden_reshaped = self.hidden.reshape(-1, self.d_ff)
        
        self.dW2 = np.matmul(hidden_reshaped.T, grad_output_reshaped)
        self.db2 = np.sum(grad_output_reshaped, axis=0)
        
        # Gradient w.r.t. hidden layer
        grad_hidden = np.matmul(grad_output, self.W2.T)
        
        # Gradient of ReLU
        grad_hidden[self.hidden <= 0] = 0
        
        # Gradient for W1 and b1
        x_reshaped = self.x.reshape(-1, self.d_model)
        grad_hidden_reshaped = grad_hidden.reshape(-1, self.d_ff)
        
        self.dW1 = np.matmul(x_reshaped.T, grad_hidden_reshaped)
        self.db1 = np.sum(grad_hidden_reshaped, axis=0)
        
        # Gradient w.r.t. input
        grad_input = np.matmul(grad_hidden, self.W1.T)
        
        return grad_input
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance (e.g., Adam)
        """
        self.W1 = optimizer.update(self.W1, self.dW1)
        self.b1 = optimizer.update(self.b1, self.db1)
        self.W2 = optimizer.update(self.W2, self.dW2)
        self.b2 = optimizer.update(self.b2, self.db2)
    
    def __call__(self, x):
        return self.forward(x)


class LayerNorm:
    """
    Layer Normalization.
    
    Normalizes the inputs across the features for each example in a batch.
    """
    
    def __init__(self, d_model, eps=1e-6):
        """
        Initialize Layer Normalization.
        
        Args:
            d_model: Model dimension
            eps: Small constant for numerical stability
        """
        self.d_model = d_model
        self.eps = eps
        
        # Learnable parameters
        self.gamma = np.ones(d_model)  # Scale parameter
        self.beta = np.zeros(d_model)  # Shift parameter
        
        # Gradients
        self.dgamma = None
        self.dbeta = None
        
        # Cache
        self.x_norm = None
        self.var = None
        self.mean = None
    
    def forward(self, x):
        """
        Apply layer normalization.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Normalized tensor of same shape
        """
        # Calculate mean and variance across the last dimension (d_model)
        self.mean = np.mean(x, axis=-1, keepdims=True)
        self.var = np.var(x, axis=-1, keepdims=True)
        
        # Normalize
        self.x_norm = (x - self.mean) / np.sqrt(self.var + self.eps)
        
        # Scale and shift
        output = self.gamma * self.x_norm + self.beta
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass for layer normalization.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        # Gradients for gamma and beta
        self.dgamma = np.sum(grad_output * self.x_norm, axis=(0, 1))
        self.dbeta = np.sum(grad_output, axis=(0, 1))
        
        # Gradient w.r.t. normalized input
        dx_norm = grad_output * self.gamma
        
        # Gradient w.r.t. input x
        # This derivation is standard for LayerNorm/BatchNorm
        N = self.d_model
        std = np.sqrt(self.var + self.eps)
        
        dx = (1 / N) / std * (
            N * dx_norm - 
            np.sum(dx_norm, axis=-1, keepdims=True) - 
            self.x_norm * np.sum(dx_norm * self.x_norm, axis=-1, keepdims=True)
        )
        
        return dx
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        self.gamma = optimizer.update(self.gamma, self.dgamma)
        self.beta = optimizer.update(self.beta, self.dbeta)
    
    def __call__(self, x):
        return self.forward(x)


class Dropout:
    """
    Dropout layer for regularization.
    """
    
    def __init__(self, p=0.1):
        """
        Initialize Dropout.
        
        Args:
            p: Dropout probability
        """
        self.p = p
        self.training = True
        self.mask = None
    
    def forward(self, x):
        """
        Apply dropout.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor with dropout applied
        """
        if not self.training or self.p == 0:
            return x
        
        # Create dropout mask
        self.mask = np.random.binomial(1, 1 - self.p, size=x.shape)
        
        # Apply mask and scale
        return x * self.mask / (1 - self.p)
    
    def backward(self, grad_output):
        """
        Backward pass for dropout.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        if not self.training or self.p == 0:
            return grad_output
            
        return grad_output * self.mask / (1 - self.p)
    
    def __call__(self, x):
        return self.forward(x)
