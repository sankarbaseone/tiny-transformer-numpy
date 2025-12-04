"""
Full Transformer model implementation.

This module implements the complete Transformer architecture with:
- Encoder stack
- Decoder stack
- Embedding layers
- Positional encoding
- Output linear layer
"""

import numpy as np
from .attention import MultiHeadAttention
from .layers import PositionalEncoding, FeedForward, LayerNorm, Dropout
from .blocks import EncoderBlock, DecoderBlock, create_causal_mask, create_padding_mask


class Encoder:
    """
    Transformer Encoder.
    
    Stack of N encoder blocks.
    """
    
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Encoder.
        
        Args:
            num_layers: Number of encoder blocks
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            dropout: Dropout rate
        """
        self.num_layers = num_layers
        self.d_model = d_model
        
        # Create stack of encoder blocks
        self.layers = [
            EncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]
        
        # Final layer normalization
        self.norm = LayerNorm(d_model)
    
    def forward(self, x, mask=None):
        """
        Forward pass through encoder.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            Encoded tensor of shape (batch_size, seq_len, d_model)
        """
        # Pass through each encoder block
        for layer in self.layers:
            x = layer(x, mask)
        
        # Final normalization
        x = self.norm(x)
        
        return x
    
    def backward(self, grad_output):
        """
        Backward pass for encoder.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            Gradient of loss w.r.t. input
        """
        # Backprop through final normalization
        dx = self.norm.backward(grad_output)
        
        # Backprop through layers in reverse order
        for layer in reversed(self.layers):
            dx = layer.backward(dx)
            
        return dx
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        for layer in self.layers:
            layer.update_parameters(optimizer)
        self.norm.update_parameters(optimizer)
    
    def __call__(self, x, mask=None):
        return self.forward(x, mask)


class Decoder:
    """
    Transformer Decoder.
    
    Stack of N decoder blocks.
    """
    
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize Decoder.
        
        Args:
            num_layers: Number of decoder blocks
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            dropout: Dropout rate
        """
        self.num_layers = num_layers
        self.d_model = d_model
        
        # Create stack of decoder blocks
        self.layers = [
            DecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]
        
        # Final layer normalization
        self.norm = LayerNorm(d_model)
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Forward pass through decoder.
        
        Args:
            x: Target input tensor of shape (batch_size, tgt_seq_len, d_model)
            encoder_output: Encoder output of shape (batch_size, src_seq_len, d_model)
            src_mask: Optional source mask for cross-attention
            tgt_mask: Optional target mask for self-attention
            
        Returns:
            Decoded tensor of shape (batch_size, tgt_seq_len, d_model)
        """
        # Pass through each decoder block
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        # Final normalization
        x = self.norm(x)
        
        return x
    
    def backward(self, grad_output):
        """
        Backward pass for decoder.
        
        Args:
            grad_output: Gradient of loss w.r.t. output
            
        Returns:
            dx: Gradient w.r.t. target input
            d_enc_out: Gradient w.r.t. encoder output
        """
        # Backprop through final normalization
        dx = self.norm.backward(grad_output)
        
        # Initialize gradient for encoder output
        # Shape matches encoder output: (batch, src_seq_len, d_model)
        # We need to get the shape from the first layer's cache or pass it in
        # Assuming all layers have seen the same encoder output shape
        d_enc_out_total = None
        
        # Backprop through layers in reverse order
        for layer in reversed(self.layers):
            dx, d_enc_out = layer.backward(dx)
            
            if d_enc_out_total is None:
                d_enc_out_total = d_enc_out
            else:
                d_enc_out_total += d_enc_out
                
        return dx, d_enc_out_total
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        for layer in self.layers:
            layer.update_parameters(optimizer)
        self.norm.update_parameters(optimizer)
    
    def __call__(self, x, encoder_output, src_mask=None, tgt_mask=None):
        return self.forward(x, encoder_output, src_mask, tgt_mask)


class Transformer:
    """
    Complete Transformer model.
    
    Combines encoder and decoder with embeddings and output projection.
    """
    
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        num_heads=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        d_ff=2048,
        max_seq_len=5000,
        dropout=0.1,
        pad_idx=0
    ):
        """
        Initialize Transformer.
        
        Args:
            src_vocab_size: Source vocabulary size
            tgt_vocab_size: Target vocabulary size
            d_model: Model dimension
            num_heads: Number of attention heads
            num_encoder_layers: Number of encoder blocks
            num_decoder_layers: Number of decoder blocks
            d_ff: Feed-forward hidden dimension
            max_seq_len: Maximum sequence length
            dropout: Dropout rate
            pad_idx: Padding token index
        """
        self.d_model = d_model
        self.pad_idx = pad_idx
        
        # Embedding layers
        scale = np.sqrt(1.0 / d_model)
        self.src_embedding = np.random.randn(src_vocab_size, d_model) * scale
        self.tgt_embedding = np.random.randn(tgt_vocab_size, d_model) * scale
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # Encoder and decoder
        self.encoder = Encoder(num_encoder_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, num_heads, d_ff, dropout)
        
        # Output projection
        self.output_projection = np.random.randn(d_model, tgt_vocab_size) * scale
        
        # Dropout
        self.dropout_src = Dropout(dropout)
        self.dropout_tgt = Dropout(dropout)
        
        # Gradients
        self.d_src_embedding = None
        self.d_tgt_embedding = None
        self.d_output_projection = None
        
        # Cache
        self.src = None
        self.tgt = None
        self.decoder_output = None
    
    def embed(self, x, embedding_matrix):
        """
        Convert token indices to embeddings.
        
        Args:
            x: Token indices of shape (batch_size, seq_len)
            embedding_matrix: Embedding matrix of shape (vocab_size, d_model)
            
        Returns:
            Embeddings of shape (batch_size, seq_len, d_model)
        """
        # Simple embedding lookup
        batch_size, seq_len = x.shape
        embeddings = np.zeros((batch_size, seq_len, self.d_model))
        
        for i in range(batch_size):
            for j in range(seq_len):
                embeddings[i, j] = embedding_matrix[x[i, j]]
        
        # Scale embeddings (as in original Transformer paper)
        embeddings = embeddings * np.sqrt(self.d_model)
        
        return embeddings
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Forward pass through transformer.
        
        Args:
            src: Source token indices of shape (batch_size, src_seq_len)
            tgt: Target token indices of shape (batch_size, tgt_seq_len)
            src_mask: Optional source mask
            tgt_mask: Optional target mask (causal mask for decoder)
            
        Returns:
            Output logits of shape (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        self.src = src
        self.tgt = tgt
        
        # Embed and add positional encoding
        src_embedded = self.embed(src, self.src_embedding)
        src_embedded = self.positional_encoding(src_embedded)
        src_embedded = self.dropout_src(src_embedded)
        
        tgt_embedded = self.embed(tgt, self.tgt_embedding)
        tgt_embedded = self.positional_encoding(tgt_embedded)
        tgt_embedded = self.dropout_tgt(tgt_embedded)
        
        # Encode
        encoder_output = self.encoder(src_embedded, src_mask)
        
        # Decode
        self.decoder_output = self.decoder(tgt_embedded, encoder_output, src_mask, tgt_mask)
        
        # Project to vocabulary
        output = np.matmul(self.decoder_output, self.output_projection)
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass for transformer.
        
        Args:
            grad_output: Gradient of loss w.r.t. logits
        """
        # 1. Output projection gradient
        # grad_output: (batch, tgt_seq_len, tgt_vocab)
        # decoder_output: (batch, tgt_seq_len, d_model)
        
        grad_output_reshaped = grad_output.reshape(-1, self.tgt_vocab_size)
        decoder_output_reshaped = self.decoder_output.reshape(-1, self.d_model)
        
        self.d_output_projection = np.matmul(decoder_output_reshaped.T, grad_output_reshaped)
        
        d_decoder_output = np.matmul(grad_output, self.output_projection.T)
        
        # 2. Decoder backward
        d_tgt_embedded, d_encoder_output = self.decoder.backward(d_decoder_output)
        
        # 3. Encoder backward
        d_src_embedded = self.encoder.backward(d_encoder_output)
        
        # 4. Embeddings backward
        # Target embeddings
        d_tgt_embedded = self.dropout_tgt.backward(d_tgt_embedded)
        d_tgt_embedded = self.positional_encoding.backward(d_tgt_embedded)
        # Remove scaling factor
        d_tgt_embedded = d_tgt_embedded * np.sqrt(self.d_model)
        
        self.d_tgt_embedding = np.zeros_like(self.tgt_embedding)
        batch_size, tgt_len = self.tgt.shape
        for i in range(batch_size):
            for j in range(tgt_len):
                self.d_tgt_embedding[self.tgt[i, j]] += d_tgt_embedded[i, j]
                
        # Source embeddings
        d_src_embedded = self.dropout_src.backward(d_src_embedded)
        d_src_embedded = self.positional_encoding.backward(d_src_embedded)
        # Remove scaling factor
        d_src_embedded = d_src_embedded * np.sqrt(self.d_model)
        
        self.d_src_embedding = np.zeros_like(self.src_embedding)
        batch_size, src_len = self.src.shape
        for i in range(batch_size):
            for j in range(src_len):
                self.d_src_embedding[self.src[i, j]] += d_src_embedded[i, j]
    
    def update_parameters(self, optimizer):
        """
        Update parameters using optimizer.
        
        Args:
            optimizer: Optimizer instance
        """
        # Update embeddings and output projection
        self.src_embedding = optimizer.update(self.src_embedding, self.d_src_embedding)
        self.tgt_embedding = optimizer.update(self.tgt_embedding, self.d_tgt_embedding)
        self.output_projection = optimizer.update(self.output_projection, self.d_output_projection)
        
        # Update encoder and decoder
        self.encoder.update_parameters(optimizer)
        self.decoder.update_parameters(optimizer)
    
    def __call__(self, src, tgt, src_mask=None, tgt_mask=None):
        return self.forward(src, tgt, src_mask, tgt_mask)
    
    def encode(self, src, src_mask=None):
        """
        Encode source sequence.
        
        Args:
            src: Source token indices of shape (batch_size, src_seq_len)
            src_mask: Optional source mask
            
        Returns:
            Encoder output of shape (batch_size, src_seq_len, d_model)
        """
        src_embedded = self.embed(src, self.src_embedding)
        src_embedded = self.positional_encoding(src_embedded)
        src_embedded = self.dropout_src(src_embedded)
        
        return self.encoder(src_embedded, src_mask)
    
    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        Decode target sequence.
        
        Args:
            tgt: Target token indices of shape (batch_size, tgt_seq_len)
            encoder_output: Encoder output of shape (batch_size, src_seq_len, d_model)
            src_mask: Optional source mask
            tgt_mask: Optional target mask
            
        Returns:
            Output logits of shape (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        tgt_embedded = self.embed(tgt, self.tgt_embedding)
        tgt_embedded = self.positional_encoding(tgt_embedded)
        tgt_embedded = self.dropout_tgt(tgt_embedded)
        
        decoder_output = self.decoder(tgt_embedded, encoder_output, src_mask, tgt_mask)
        
        output = np.matmul(decoder_output, self.output_projection)
        
        return output
