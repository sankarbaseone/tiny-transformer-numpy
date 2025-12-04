"""
Encoder and Decoder blocks for Transformer architecture.

This module implements:
- EncoderBlock: Self-attention + Feed-forward with residual connections
- DecoderBlock: Masked self-attention + Cross-attention + Feed-forward
"""

import numpy as np
from .attention import MultiHeadAttention
from .layers import FeedForward, LayerNorm, Dropout


class EncoderBlock:
    """
    Single Transformer Encoder Block.
    
    Architecture:
    1. Multi-Head Self-Attention
    2. Add & Norm (residual connection + layer norm)
    3. Feed-Forward Network
    4. Add & Norm (residual connection + layer norm)
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Encoder Block.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            dropout: Dropout rate
        """
        self.d_model = d_model
        
        # Multi-head self-attention
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        
        # Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        # Layer normalization
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        
        # Cache
        self.x_in = None
        self.attn_out = None
        self.norm1_out = None
        self.ff_out = None
    
    def forward(self, x, mask=None):
        """
        Forward pass through encoder block.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask of shape (batch_size, 1, seq_len, seq_len)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        self.x_in = x
        
        # Self-attention with residual connection and layer norm
        self.attn_out = self.self_attention(x, x, x, mask)
        attn_dropped = self.dropout1(self.attn_out)
        self.norm1_out = self.norm1(x + attn_dropped)  # Residual connection
        
        # Feed-forward with residual connection and layer norm
        self.ff_out = self.feed_forward(self.norm1_out)
        ff_dropped = self.dropout2(self.ff_out)
        output = self.norm2(self.norm1_out + ff_dropped)  # Residual connection
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass for encoder block.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        # 1. Backprop through norm2 (Add & Norm 2)
        d_norm2_in = self.norm2.backward(grad_output)
        
        # Split gradient: residual + feed_forward
        d_residual_2 = d_norm2_in
        d_ff_dropped = d_norm2_in
        
        # Backprop through dropout2
        d_ff_out = self.dropout2.backward(d_ff_dropped)
        
        # Backprop through feed_forward
        d_norm1_out_ff = self.feed_forward.backward(d_ff_out)
        
        # Combine gradients at norm1_out
        d_norm1_out = d_residual_2 + d_norm1_out_ff
        
        # 2. Backprop through norm1 (Add & Norm 1)
        d_norm1_in = self.norm1.backward(d_norm1_out)
        
        # Split gradient: residual + self_attention
        d_residual_1 = d_norm1_in
        d_attn_dropped = d_norm1_in
        
        # Backprop through dropout1
        d_attn_out = self.dropout1.backward(d_attn_dropped)
        
        # Backprop through self_attention
        # self_attention(x, x, x) -> dQ, dK, dV
        dQ, dK, dV = self.self_attention.backward(d_attn_out)
        
        # Combine gradients at input x
        # x is used as Q, K, V and residual
        dx = d_residual_1 + dQ + dK + dV
        
        return dx
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        self.self_attention.update_parameters(optimizer)
        self.feed_forward.update_parameters(optimizer)
        self.norm1.update_parameters(optimizer)
        self.norm2.update_parameters(optimizer)
    
    def __call__(self, x, mask=None):
        return self.forward(x, mask)


class DecoderBlock:
    """
    Single Transformer Decoder Block.
    
    Architecture:
    1. Masked Multi-Head Self-Attention
    2. Add & Norm
    3. Multi-Head Cross-Attention (with encoder output)
    4. Add & Norm
    5. Feed-Forward Network
    6. Add & Norm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Decoder Block.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            dropout: Dropout rate
        """
        self.d_model = d_model
        
        # Masked multi-head self-attention
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        
        # Multi-head cross-attention
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        
        # Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        # Layer normalization
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)
        
        # Cache
        self.x_in = None
        self.self_attn_out = None
        self.norm1_out = None
        self.cross_attn_out = None
        self.norm2_out = None
        self.ff_out = None
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Forward pass through decoder block.
        
        Args:
            x: Target input tensor of shape (batch_size, tgt_seq_len, d_model)
            encoder_output: Encoder output of shape (batch_size, src_seq_len, d_model)
            src_mask: Optional source mask for cross-attention
            tgt_mask: Optional target mask for self-attention (causal mask)
            
        Returns:
            Output tensor of shape (batch_size, tgt_seq_len, d_model)
        """
        self.x_in = x
        
        # Masked self-attention with residual connection and layer norm
        self.self_attn_out = self.self_attention(x, x, x, tgt_mask)
        self_attn_dropped = self.dropout1(self.self_attn_out)
        self.norm1_out = self.norm1(x + self_attn_dropped)  # Residual connection
        
        # Cross-attention with encoder output
        self.cross_attn_out = self.cross_attention(self.norm1_out, encoder_output, encoder_output, src_mask)
        cross_attn_dropped = self.dropout2(self.cross_attn_out)
        self.norm2_out = self.norm2(self.norm1_out + cross_attn_dropped)  # Residual connection
        
        # Feed-forward with residual connection and layer norm
        self.ff_out = self.feed_forward(self.norm2_out)
        ff_dropped = self.dropout3(self.ff_out)
        output = self.norm3(self.norm2_out + ff_dropped)  # Residual connection
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass for decoder block.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            dx: Gradient w.r.t. input x
            d_enc_out: Gradient w.r.t. encoder output
        """
        # 1. Backprop through norm3 (Add & Norm 3)
        d_norm3_in = self.norm3.backward(grad_output)
        
        d_residual_3 = d_norm3_in
        d_ff_dropped = d_norm3_in
        
        d_ff_out = self.dropout3.backward(d_ff_dropped)
        d_norm2_out_ff = self.feed_forward.backward(d_ff_out)
        
        d_norm2_out = d_residual_3 + d_norm2_out_ff
        
        # 2. Backprop through norm2 (Add & Norm 2)
        d_norm2_in = self.norm2.backward(d_norm2_out)
        
        d_residual_2 = d_norm2_in
        d_cross_attn_dropped = d_norm2_in
        
        d_cross_attn_out = self.dropout2.backward(d_cross_attn_dropped)
        
        # Cross-attention: Q=norm1_out, K=enc_out, V=enc_out
        dQ_cross, dK_cross, dV_cross = self.cross_attention.backward(d_cross_attn_out)
        
        d_norm1_out_cross = dQ_cross
        d_enc_out = dK_cross + dV_cross
        
        d_norm1_out = d_residual_2 + d_norm1_out_cross
        
        # 3. Backprop through norm1 (Add & Norm 1)
        d_norm1_in = self.norm1.backward(d_norm1_out)
        
        d_residual_1 = d_norm1_in
        d_self_attn_dropped = d_norm1_in
        
        d_self_attn_out = self.dropout1.backward(d_self_attn_dropped)
        
        # Self-attention: Q=x, K=x, V=x
        dQ_self, dK_self, dV_self = self.self_attention.backward(d_self_attn_out)
        
        dx = d_residual_1 + dQ_self + dK_self + dV_self
        
        return dx, d_enc_out
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        self.self_attention.update_parameters(optimizer)
        self.cross_attention.update_parameters(optimizer)
        self.feed_forward.update_parameters(optimizer)
        self.norm1.update_parameters(optimizer)
        self.norm2.update_parameters(optimizer)
        self.norm3.update_parameters(optimizer)
    
    def __call__(self, x, encoder_output, src_mask=None, tgt_mask=None):
        return self.forward(x, encoder_output, src_mask, tgt_mask)


def create_causal_mask(seq_len):
    """
    Create a causal mask for decoder self-attention.
    
    The mask prevents positions from attending to subsequent positions.
    
    Args:
        seq_len: Sequence length
        
    Returns:
        Causal mask of shape (1, 1, seq_len, seq_len)
        Values are 0 for allowed positions and -inf for masked positions
    """
    # Create lower triangular matrix
    mask = np.tril(np.ones((seq_len, seq_len)))
    
    # Convert to attention mask format (0 for attend, -inf for mask)
    mask = np.where(mask == 1, 0.0, -np.inf)
    
    # Add batch and head dimensions
    mask = mask[np.newaxis, np.newaxis, :, :]
    
    return mask


def create_padding_mask(seq, pad_idx=0):
    """
    Create padding mask from sequence.
    
    Args:
        seq: Input sequence of shape (batch_size, seq_len)
        pad_idx: Padding token index
        
    Returns:
        Padding mask of shape (batch_size, 1, 1, seq_len)
    """
    # Create mask where padding tokens are True
    mask = (seq == pad_idx).astype(np.float32)
    
    # Convert to attention mask format
    mask = np.where(mask == 1, -np.inf, 0.0)
    
    # Add dimensions for broadcasting
    mask = mask[:, np.newaxis, np.newaxis, :]
    
    return mask
