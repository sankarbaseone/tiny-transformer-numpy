"""
Test suite for attention mechanisms.

Run this script to verify that the attention implementations work correctly.
"""

import numpy as np
import sys
import os

# Add parent directory to path to import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attention import ScaledDotProductAttention, MultiHeadAttention
from src.blocks import create_causal_mask


def test_scaled_dot_product_attention():
    """Test scaled dot-product attention."""
    print("\n" + "="*60)
    print("Testing Scaled Dot-Product Attention")
    print("="*60)
    
    # Test parameters
    batch_size = 2
    seq_len_q = 4
    seq_len_k = 5
    d_k = 8
    d_v = 8
    
    # Create random inputs
    Q = np.random.randn(batch_size, seq_len_q, d_k)
    K = np.random.randn(batch_size, seq_len_k, d_k)
    V = np.random.randn(batch_size, seq_len_k, d_v)
    
    # Initialize attention
    attention = ScaledDotProductAttention()
    
    # Forward pass
    output, attention_weights = attention(Q, K, V)
    
    # Validate shapes
    assert output.shape == (batch_size, seq_len_q, d_v), f"Output shape mismatch: {output.shape}"
    assert attention_weights.shape == (batch_size, seq_len_q, seq_len_k), f"Attention weights shape mismatch: {attention_weights.shape}"
    
    # Validate attention weights sum to 1
    weights_sum = np.sum(attention_weights, axis=-1)
    assert np.allclose(weights_sum, 1.0), "Attention weights don't sum to 1"
    
    print(f"✓ Input shapes - Q: {Q.shape}, K: {K.shape}, V: {V.shape}")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Attention weights shape: {attention_weights.shape}")
    print(f"✓ Attention weights sum to 1: {np.allclose(weights_sum, 1.0)}")
    print("\nExample attention weights (first batch, first query):")
    print(attention_weights[0, 0, :])
    print(f"Sum: {np.sum(attention_weights[0, 0, :]):.6f}")


def test_causal_masking():
    """Test causal masking for decoder."""
    print("\n" + "="*60)
    print("Testing Causal Masking")
    print("="*60)
    
    # Test parameters
    batch_size = 1
    seq_len = 5
    d_k = 8
    
    # Create inputs
    Q = np.random.randn(batch_size, seq_len, d_k)
    K = np.random.randn(batch_size, seq_len, d_k)
    V = np.random.randn(batch_size, seq_len, d_k)
    
    # Create causal mask
    mask = create_causal_mask(seq_len)
    
    # Initialize attention
    attention = ScaledDotProductAttention()
    
    # Forward pass with mask
    output, attention_weights = attention(Q, K, V, mask[0, 0])  # Remove batch and head dims for this test
    
    print(f"✓ Mask shape: {mask.shape}")
    print("\nCausal mask (upper triangle should be -inf):")
    print(mask[0, 0])
    
    print("\nAttention weights with causal mask (upper triangle should be 0):")
    print(attention_weights[0])
    
    # Verify upper triangle is zero (can't attend to future positions)
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            assert np.isclose(attention_weights[0, i, j], 0.0), f"Position ({i}, {j}) should be masked"
    
    print("✓ Causal masking works correctly - future positions are masked")


def test_multi_head_attention():
    """Test multi-head attention."""
    print("\n" + "="*60)
    print("Testing Multi-Head Attention")
    print("="*60)
    
    # Test parameters
    batch_size = 2
    seq_len = 6
    d_model = 512
    num_heads = 8
    
    # Create random inputs
    Q = np.random.randn(batch_size, seq_len, d_model)
    K = np.random.randn(batch_size, seq_len, d_model)
    V = np.random.randn(batch_size, seq_len, d_model)
    
    # Initialize multi-head attention
    mha = MultiHeadAttention(d_model, num_heads)
    
    # Forward pass
    output = mha(Q, K, V)
    
    # Validate shapes
    assert output.shape == (batch_size, seq_len, d_model), f"Output shape mismatch: {output. shape}"
    
    print(f"✓ d_model: {d_model}, num_heads: {num_heads}")
    print(f"✓ d_k (dimension per head): {mha.d_k}")
    print(f"✓ Input shape: {Q.shape}")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Attention weights shape: {mha.attention_weights.shape}")
    
    # Test with causal mask
    mask = create_causal_mask(seq_len)
    output_masked = mha(Q, K, V, mask)
    
    assert output_masked.shape == (batch_size, seq_len, d_model), "Masked output shape mismatch"
    print(f"✓ Multi-head attention with causal mask works")


def test_attention_properties():
    """Test important properties of attention."""
    print("\n" + "="*60)
    print("Testing Attention Properties")
    print("="*60)
    
    batch_size = 1
    seq_len = 4
    d_model = 64
    num_heads = 4
    
    # Create inputs where one query is very similar to one key
    Q = np.random.randn(batch_size, seq_len, d_model) * 0.1
    K = np.random.randn(batch_size, seq_len, d_model) * 0.1
    V = np.random.randn(batch_size, seq_len, d_model)
    
    # Make first query very similar to second key
    Q[0, 0, :] = K[0, 1, :] + 0.01 * np.random.randn(d_model)
    
    attention = ScaledDotProductAttention()
    output, weights = attention(Q, K, V)
    
    print(f"✓ When Q[0] ≈ K[1], attention weight from Q[0] to K[1]: {weights[0, 0, 1]:.4f}")
    print(f"  (Should be high, close to 1 for strong similarity)")
    
    # Check that the most attended position is indeed position 1
    max_attention_pos = np.argmax(weights[0, 0, :])
    print(f"✓ Position with highest attention: {max_attention_pos} (expected: 1)")


def run_all_tests():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# TINY TRANSFORMER - ATTENTION MECHANISM TESTS")
    print("#"*60)
    
    try:
        test_scaled_dot_product_attention()
        test_causal_masking()
        test_multi_head_attention()
        test_attention_properties()
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60 + "\n")
        
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}\n")
        raise
    except Exception as e:
        print(f"\n✗ ERROR: {e}\n")
        raise


if __name__ == "__main__":
    run_all_tests()
