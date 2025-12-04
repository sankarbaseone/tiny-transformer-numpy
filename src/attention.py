"""
Self-Attention and Multi-Head Attention mechanisms for Transformer.

This module implements the core attention mechanisms used in Transformers:
- Scaled Dot-Product Attention
- Multi-Head Attention
"""

import numpy as np


def softmax(x, axis=-1):
    """
    Compute softmax values for array x along specified axis.
    
    Args:
        x: Input array
        axis: Axis along which to compute softmax
        
    Returns:
        Softmax probabilities
    """
    # Subtract max for numerical stability
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class ScaledDotProductAttention:
    """
    Scaled Dot-Product Attention mechanism.
    
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    """
    
    def __init__(self):
        self.attention_weights = None
        # Cache for backward pass
        self.Q = None
        self.K = None
        self.V = None
        self.scores = None
    
    def forward(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.
        
        Args:
            Q: Query matrix of shape (batch_size, seq_len_q, d_k)
            K: Key matrix of shape (batch_size, seq_len_k, d_k)
            V: Value matrix of shape (batch_size, seq_len_v, d_v)
            mask: Optional mask of shape (batch_size, seq_len_q, seq_len_k)
        
        Returns:
            output: Attention output of shape (batch_size, seq_len_q, d_v)
            attention_weights: Attention weights of shape (batch_size, seq_len_q, seq_len_k)
        """
        self.Q = Q
        self.K = K
        self.V = V
        
        d_k = Q.shape[-1]
        
        # Compute attention scores: QK^T / sqrt(d_k)
        # Shape: (batch_size, seq_len_q, seq_len_k)
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(d_k)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores + mask
        
        # Apply softmax to get attention weights
        attention_weights = softmax(scores, axis=-1)
        
        # Store attention weights
        self.attention_weights = attention_weights
        
        # Compute weighted sum of values
        output = np.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def backward(self, grad_output):
        """
        Backward pass for scaled dot-product attention.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            dQ, dK, dV: Gradients w.r.t. Q, K, V
        """
        d_k = self.Q.shape[-1]
        
        # Gradient w.r.t. V
        # dV = A^T * dO
        dV = np.matmul(self.attention_weights.transpose(0, 2, 1), grad_output)
        
        # Gradient w.r.t. Attention Weights (A)
        # dA = dO * V^T
        dAttention = np.matmul(grad_output, self.V.transpose(0, 2, 1))
        
        # Gradient w.r.t. Scores (S) (before softmax)
        # Backprop through softmax
        # dS = A * (dA - sum(dA * A, axis=-1))
        dScores = self.attention_weights * (dAttention - np.sum(dAttention * self.attention_weights, axis=-1, keepdims=True))
        
        # Gradient w.r.t. Q
        # dQ = dS * K / sqrt(d_k)
        dQ = np.matmul(dScores, self.K) / np.sqrt(d_k)
        
        # Gradient w.r.t. K
        # dK = dS^T * Q / sqrt(d_k)
        dK = np.matmul(dScores.transpose(0, 2, 1), self.Q) / np.sqrt(d_k)
        
        return dQ, dK, dV
    
    def __call__(self, Q, K, V, mask=None):
        return self.forward(Q, K, V, mask)


class MultiHeadAttention:
    """
    Multi-Head Attention mechanism.
    
    Splits the model dimension into multiple heads, applies attention in parallel,
    then concatenates and projects the results.
    """
    
    def __init__(self, d_model, num_heads):
        """
        Initialize Multi-Head Attention.
        
        Args:
            d_model: Model dimension (embedding size)
            num_heads: Number of attention heads
        """
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        
        # Initialize weight matrices
        scale = np.sqrt(2.0 / (d_model + d_model))
        
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale
        
        # Gradients
        self.dW_q = None
        self.dW_k = None
        self.dW_v = None
        self.dW_o = None
        
        self.attention = ScaledDotProductAttention()
        self.attention_weights = None
        
        # Cache
        self.Q_in = None
        self.K_in = None
        self.V_in = None
        self.attn_output_concat = None
    
    def split_heads(self, x):
        """Split the last dimension into (num_heads, d_k)."""
        batch_size, seq_len, d_model = x.shape
        x = x.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)
    
    def combine_heads(self, x):
        """Inverse of split_heads."""
        batch_size, num_heads, seq_len, d_k = x.shape
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(batch_size, seq_len, self.d_model)
    
    def forward(self, Q, K, V, mask=None):
        """Forward pass for Multi-Head Attention."""
        self.Q_in = Q
        self.K_in = K
        self.V_in = V
        
        batch_size = Q.shape[0]
        
        # Linear projections
        Q_proj = np.matmul(Q, self.W_q)
        K_proj = np.matmul(K, self.W_k)
        V_proj = np.matmul(V, self.W_v)
        
        # Split into multiple heads
        Q_split = self.split_heads(Q_proj)
        K_split = self.split_heads(K_proj)
        V_split = self.split_heads(V_proj)
        
        # Reshape for attention function
        Q_reshaped = Q_split.reshape(batch_size * self.num_heads, -1, self.d_k)
        K_reshaped = K_split.reshape(batch_size * self.num_heads, -1, self.d_k)
        V_reshaped = V_split.reshape(batch_size * self.num_heads, -1, self.d_k)
        
        # Adjust mask
        mask_reshaped = None
        if mask is not None:
            if mask.shape[0] == 1 and batch_size > 1:
                mask = np.broadcast_to(mask, (batch_size, mask.shape[1], mask.shape[2], mask.shape[3]))
            mask_expanded = np.repeat(mask, self.num_heads, axis=1)
            mask_reshaped = mask_expanded.reshape(batch_size * self.num_heads, mask_expanded.shape[2], mask_expanded.shape[3])
        
        # Apply scaled dot-product attention
        attn_output, attention_weights = self.attention(Q_reshaped, K_reshaped, V_reshaped, mask_reshaped)
        
        # Reshape back
        attn_output = attn_output.reshape(batch_size, self.num_heads, -1, self.d_k)
        
        # Store attention weights
        self.attention_weights = attention_weights.reshape(batch_size, self.num_heads, -1, attention_weights.shape[-1])
        
        # Combine heads
        self.attn_output_concat = self.combine_heads(attn_output)
        
        # Final linear projection
        output = np.matmul(self.attn_output_concat, self.W_o)
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass for Multi-Head Attention.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            dQ, dK, dV: Gradients w.r.t. inputs
        """
        batch_size = self.Q_in.shape[0]
        
        # Gradient for W_o
        # grad_output: (batch, seq_len, d_model)
        # attn_output_concat: (batch, seq_len, d_model)
        
        grad_output_reshaped = grad_output.reshape(-1, self.d_model)
        attn_output_concat_reshaped = self.attn_output_concat.reshape(-1, self.d_model)
        
        self.dW_o = np.matmul(attn_output_concat_reshaped.T, grad_output_reshaped)
        
        # Gradient w.r.t. concatenated attention output
        d_attn_output_concat = np.matmul(grad_output, self.W_o.T)
        
        # Split gradients into heads
        # (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        d_attn_output = self.split_heads(d_attn_output_concat)
        
        # Reshape for attention backward
        d_attn_output_reshaped = d_attn_output.reshape(batch_size * self.num_heads, -1, self.d_k)
        
        # Backward pass through scaled dot-product attention
        dQ_split, dK_split, dV_split = self.attention.backward(d_attn_output_reshaped)
        
        # Reshape back to (batch, num_heads, seq_len, d_k)
        dQ_split = dQ_split.reshape(batch_size, self.num_heads, -1, self.d_k)
        dK_split = dK_split.reshape(batch_size, self.num_heads, -1, self.d_k)
        dV_split = dV_split.reshape(batch_size, self.num_heads, -1, self.d_k)
        
        # Combine heads (inverse of split_heads)
        dQ_proj = self.combine_heads(dQ_split)
        dK_proj = self.combine_heads(dK_split)
        dV_proj = self.combine_heads(dV_split)
        
        # Gradients for W_q, W_k, W_v
        Q_in_reshaped = self.Q_in.reshape(-1, self.d_model)
        K_in_reshaped = self.K_in.reshape(-1, self.d_model)
        V_in_reshaped = self.V_in.reshape(-1, self.d_model)
        
        dQ_proj_reshaped = dQ_proj.reshape(-1, self.d_model)
        dK_proj_reshaped = dK_proj.reshape(-1, self.d_model)
        dV_proj_reshaped = dV_proj.reshape(-1, self.d_model)
        
        self.dW_q = np.matmul(Q_in_reshaped.T, dQ_proj_reshaped)
        self.dW_k = np.matmul(K_in_reshaped.T, dK_proj_reshaped)
        self.dW_v = np.matmul(V_in_reshaped.T, dV_proj_reshaped)
        
        # Gradients w.r.t. inputs Q, K, V
        dQ = np.matmul(dQ_proj, self.W_q.T)
        dK = np.matmul(dK_proj, self.W_k.T)
        dV = np.matmul(dV_proj, self.W_v.T)
        
        return dQ, dK, dV
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        self.W_q = optimizer.update(self.W_q, self.dW_q)
        self.W_k = optimizer.update(self.W_k, self.dW_k)
        self.W_v = optimizer.update(self.W_v, self.dW_v)
        self.W_o = optimizer.update(self.W_o, self.dW_o)
    
    def __call__(self, Q, K, V, mask=None):
        return self.forward(Q, K, V, mask)
