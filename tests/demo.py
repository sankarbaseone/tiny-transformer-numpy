"""
Demo script for Tiny Transformer.

This script demonstrates a simple forward pass through the Transformer model
and shows how to use the various components.
"""

import numpy as np
import sys
import os

# Add parent directory to path to import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import Transformer, create_causal_mask, create_padding_mask


def demo_transformer():
    """Demonstrate a simple transformer forward pass."""
    print("\n" + "="*70)
    print("TINY TRANSFORMER DEMO - Forward Pass")
    print("="*70)
    
    # Model parameters
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 128
    num_heads = 4
    num_encoder_layers = 2
    num_decoder_layers = 2
    d_ff = 512
    max_seq_len = 100
    dropout = 0.1
    
    print("\nModel Configuration:")
    print(f"  • Source vocabulary size: {src_vocab_size}")
    print(f"  • Target vocabulary size: {tgt_vocab_size}")
    print(f"  • Model dimension (d_model): {d_model}")
    print(f"  • Number of attention heads: {num_heads}")
    print(f"  • Dimension per head: {d_model // num_heads}")
    print(f"  • Encoder layers: {num_encoder_layers}")
    print(f"  • Decoder layers: {num_decoder_layers}")
    print(f"  • Feed-forward dimension: {d_ff}")
    print(f"  • Max sequence length: {max_seq_len}")
    print(f"  • Dropout rate: {dropout}")
    
    # Initialize transformer
    print("\n" + "-"*70)
    print("Initializing Transformer...")
    transformer = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        dropout=dropout
    )
    print("✓ Transformer initialized successfully")
    
    # Create sample input sequences
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    
    # Random token indices (in practice, these would be actual tokens)
    src = np.random.randint(1, src_vocab_size, size=(batch_size, src_seq_len))
    tgt = np.random.randint(1, tgt_vocab_size, size=(batch_size, tgt_seq_len))
    
    print("\n" + "-"*70)
    print("Input Sequences:")
    print(f"  • Batch size: {batch_size}")
    print(f"  • Source sequence length: {src_seq_len}")
    print(f"  • Target sequence length: {tgt_seq_len}")
    print(f"\nSource tokens (first sequence): {src[0]}")
    print(f"Target tokens (first sequence): {tgt[0]}")
    
    # Create causal mask for decoder (prevent attending to future positions)
    tgt_mask = create_causal_mask(tgt_seq_len)
    
    print("\n" + "-"*70)
    print("Forward Pass...")
    
    # Disable dropout for inference
    transformer.dropout.training = False
    for layer in transformer.encoder.layers:
        layer.dropout1.training = False
        layer.dropout2.training = False
    for layer in transformer.decoder.layers:
        layer.dropout1.training = False
        layer.dropout2.training = False
        layer.dropout3.training = False
    
    # Forward pass
    output = transformer(src, tgt, src_mask=None, tgt_mask=tgt_mask)
    
    print(f"✓ Forward pass completed")
    print(f"\nOutput shape: {output.shape}")
    print(f"Expected shape: (batch_size={batch_size}, tgt_seq_len={tgt_seq_len}, tgt_vocab_size={tgt_vocab_size})")
    
    # Show output statistics
    print("\n" + "-"*70)
    print("Output Statistics (logits for next token prediction):")
    print(f"  • Mean: {np.mean(output):.4f}")
    print(f"  • Std: {np.std(output):.4f}")
    print(f"  • Min: {np.min(output):.4f}")
    print(f"  • Max: {np.max(output):.4f}")
    
    # Get predictions (argmax over vocabulary)
    predictions = np.argmax(output, axis=-1)
    print(f"\nPredicted tokens (first sequence): {predictions[0]}")
    
    # Show probabilities for first position
    first_pos_logits = output[0, 0, :]
    first_pos_probs = np.exp(first_pos_logits) / np.sum(np.exp(first_pos_logits))
    top_k = 5
    top_indices = np.argsort(first_pos_probs)[-top_k:][::-1]
    
    print(f"\nTop {top_k} predictions for first position (first sequence):")
    for i, idx in enumerate(top_indices):
        print(f"  {i+1}. Token {idx}: {first_pos_probs[idx]:.4f}")


def demo_encoder_only():
    """Demonstrate using only the encoder (like BERT)."""
    print("\n" + "="*70)
    print("ENCODER-ONLY DEMO (BERT-style)")
    print("="*70)
    
    src_vocab_size = 1000
    d_model = 128
    num_heads = 4
    num_encoder_layers = 3
    
    transformer = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=100,  # Not used in encoder-only mode
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=1,  # Not used
        d_ff=512
    )
    
    # Disable dropout
    transformer.dropout.training = False
    for layer in transformer.encoder.layers:
        layer.dropout1.training = False
        layer.dropout2.training = False
    
    batch_size = 2
    seq_len = 12
    src = np.random.randint(1, src_vocab_size, size=(batch_size, seq_len))
    
    print(f"\nInput shape: {src.shape}")
    print(f"Input tokens (first sequence): {src[0]}")
    
    # Encode only
    encoder_output = transformer.encode(src)
    
    print(f"\nEncoder output shape: {encoder_output.shape}")
    print(f"Expected: (batch_size={batch_size}, seq_len={seq_len}, d_model={d_model})")
    print("✓ Encoder-only mode works!")


def demo_attention_visualization():
    """Show attention weights for a simple example."""
    print("\n" + "="*70)
    print("ATTENTION VISUALIZATION DEMO")
    print("="*70)
    
    from src.attention import ScaledDotProductAttention
    
    # Simple example with known relationship
    batch_size = 1
    seq_len = 4
    d_k = 8
    
    # Create inputs
    Q = np.random.randn(batch_size, seq_len, d_k) * 0.1
    K = np.random.randn(batch_size, seq_len, d_k) * 0.1
    V = np.eye(seq_len, d_k)[np.newaxis, :, :]  # Each position returns its own index
    
    # Make specific relationships
    Q[0, 0] = K[0, 2]  # Query 0 should attend to Key 2
    Q[0, 1] = K[0, 3]  # Query 1 should attend to Key 3
    
    attention = ScaledDotProductAttention()
    output, weights = attention(Q, K, V)
    
    print("\nAttention Weight Matrix:")
    print("(rows = queries, columns = keys)")
    print(weights[0])
    
    print("\nInterpretation:")
    for i in range(seq_len):
        max_attn = np.argmax(weights[0, i])
        max_weight = weights[0, i, max_attn]
        print(f"  Query {i} attends most to Key {max_attn} (weight: {max_weight:.3f})")


def main():
    """Run all demos."""
    print("\n" + "#"*70)
    print("#")
    print("#  TINY TRANSFORMER - NumPy Implementation Demo")
    print("#  Self-Attention Mechanism from Scratch")
    print("#")
    print("#"*70)
    
    try:
        demo_transformer()
        demo_encoder_only()
        demo_attention_visualization()
        
        print("\n" + "="*70)
        print("✓ ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nNext Steps:")
        print("  1. Run tests: python tests/test_attention.py")
        print("  2. Explore the code in src/ directory")
        print("  3. Try modifying hyperparameters")
        print("  4. Implement training with real data")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}\n")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
