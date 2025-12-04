"""
Simple usage example for Tiny Transformer.

This script shows a minimal example of how to use the Transformer model.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import Transformer, create_causal_mask


def simple_example():
    """Simple example of using the Transformer."""
    
    print("="*60)
    print("SIMPLE TRANSFORMER EXAMPLE")
    print("="*60)
    
    # Model parameters
    vocab_size = 100  # Small vocabulary for demonstration
    d_model = 64      # Smaller model for quick execution
    num_heads = 4
    num_layers = 2
    
    print(f"\nCreating Transformer:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Model dimension: {d_model}")
    print(f"  Attention heads: {num_heads}")
    print(f"  Layers: {num_layers}")
    
    # Initialize model
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        d_ff=256
    )
    
    # Disable dropout for inference
    model.dropout.training = False
    for layer in model.encoder.layers + model.decoder.layers:
        layer.dropout1.training = False
        layer.dropout2.training = False
        if hasattr(layer, 'dropout3'):
            layer.dropout3.training = False
    
    # Create sample sequences
    # In practice, these would be tokenized text
    src_seq = np.array([[1, 5, 10, 15, 20, 2]])  # [BOS, word1, word2, ..., EOS]
    tgt_seq = np.array([[1, 7, 12, 17, 2]])      # [BOS, word1, word2, ..., EOS]
    
    print(f"\nInput sequences:")
    print(f"  Source: {src_seq[0]}")
    print(f"  Target: {tgt_seq[0]}")
    
    # Create causal mask for decoder (prevent looking at future tokens)
    tgt_mask = create_causal_mask(tgt_seq.shape[1])
    
    # Forward pass
    print(f"\nRunning forward pass...")
    output = model(src_seq, tgt_seq, tgt_mask=tgt_mask)
    
    print(f"\nOutput:")
    print(f"  Shape: {output.shape}")
    print(f"  (batch_size, seq_len, vocab_size)")
    
    # Get predictions (argmax over vocabulary)
    predictions = np.argmax(output, axis=-1)
    print(f"\nPredicted next tokens: {predictions[0]}")
    
    # Get probabilities for first position
    first_logits = output[0, 0]
    first_probs = np.exp(first_logits) / np.sum(np.exp(first_logits))
    top_3 = np.argsort(first_probs)[-3:][::-1]
    
    print(f"\nTop 3 predictions for position 0:")
    for i, token_id in enumerate(top_3, 1):
        print(f"  {i}. Token {token_id}: {first_probs[token_id]:.4f}")
    
    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    simple_example()
