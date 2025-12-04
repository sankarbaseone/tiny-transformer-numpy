"""
Demo script showing attention visualization examples.

Run this to see various attention visualizations using matplotlib.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import Transformer, MultiHeadAttention, create_causal_mask
from src.attention import ScaledDotProductAttention
from visualize_attention import (
    plot_attention_heatmap,
    plot_multihead_attention,
    plot_attention_graph,
    compare_attention_heads
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def demo_basic_attention():
    """Demonstrate basic attention visualization."""
    print("="*70)
    print("1. SCALED DOT-PRODUCT ATTENTION VISUALIZATION")
    print("="*70)
    
    # Create sample data
    seq_len, d_k = 6, 8
    Q = np.random.randn(1, seq_len, d_k)
    K = np.random.randn(1, seq_len, d_k)
    V = np.random.randn(1, seq_len, d_k)
    
    # Compute attention
    attention = ScaledDotProductAttention()
    output, weights = attention(Q, K, V)
    
    print(f"\nInput shapes: Q={Q.shape}, K={K.shape}, V={V.shape}")
    print(f"Attention weights shape: {weights.shape}")
    
    # Visualize
    tokens = ['The', 'cat', 'sat', 'on', 'the', 'mat']
    fig, ax = plot_attention_heatmap(
        weights[0],
        tokens=tokens,
        title="Scaled Dot-Product Attention",
        save_path="attention_basic.png"
    )
    
    print("\n✓ Saved visualization to 'attention_basic.png'")
    plt.show()


def demo_multihead_attention():
    """Demonstrate multi-head attention visualization."""
    print("\n" + "="*70)
    print("2. MULTI-HEAD ATTENTION VISUALIZATION")
    print("="*70)
    
    # Configuration
    d_model, num_heads = 64, 4
    seq_len = 8
    
    # Create inputs
    Q = np.random.randn(1, seq_len, d_model)
    K = np.random.randn(1, seq_len, d_model)
    V = np.random.randn(1, seq_len, d_model)
    
    # Multi-head attention
    mha = MultiHeadAttention(d_model, num_heads)
    output = mha(Q, K, V)
    
    print(f"\nModel dimension: {d_model}")
    print(f"Number of heads: {num_heads}")
    print(f"Dimension per head: {d_model // num_heads}")
    print(f"Attention weights shape: {mha.attention_weights.shape}")
    
    # Visualize all heads
    tokens = ['I', 'love', 'deep', 'learning', 'with', 'transformers', 'a', 'lot']
    fig, axes = plot_multihead_attention(
        mha.attention_weights[0],
        num_heads=num_heads,
        tokens=tokens,
        save_path="attention_multihead.png"
    )
    
    print("\n✓ Saved visualization to 'attention_multihead.png'")
    plt.show()


def demo_causal_attention():
    """Demonstrate causal (masked) attention."""
    print("\n" + "="*70)
    print("3. CAUSAL ATTENTION VISUALIZATION")
    print("="*70)
    
    seq_len = 7
    Q = np.random.randn(1, seq_len, 16)
    K = np.random.randn(1, seq_len, 16)
    V = np.random.randn(1, seq_len, 16)
    
    # Create causal mask
    mask = create_causal_mask(seq_len)
    
    # Compute attention with mask
    attention = ScaledDotProductAttention()
    output, weights = attention(Q, K, V, mask[0, 0])
    
    print(f"\nCausal mask applied - prevents attending to future positions")
    print(f"Upper triangle should be zero (no attention to future)")
    
    # Visualize
    tokens = ['Once', 'upon', 'a', 'time', 'there', 'was', '...']
    fig, ax = plot_attention_heatmap(
        weights[0],
        tokens=tokens,
        title="Causal Attention (Decoder Self-Attention)",
        save_path="attention_causal.png"
    )
    
    print("\n✓ Saved visualization to 'attention_causal.png'")
    print("  Notice the triangular pattern - positions can only attend to past")
    plt.show()


def demo_attention_graph():
    """Demonstrate attention as a graph."""
    print("\n" + "="*70)
    print("4. ATTENTION FLOW GRAPH VISUALIZATION")
    print("="*70)
    
    # Create sample attention with clear patterns
    seq_len = 5
    attention_weights = np.array([
        [0.7, 0.1, 0.1, 0.05, 0.05],
        [0.2, 0.6, 0.1, 0.05, 0.05],
        [0.1, 0.3, 0.5, 0.05, 0.05],
        [0.05, 0.1, 0.3, 0.5, 0.05],
        [0.05, 0.05, 0.1, 0.3, 0.5]
    ])
    
    tokens = ['The', 'quick', 'brown', 'fox', 'jumps']
    
    print(f"\nShowing attention flows above threshold 0.1")
    print("Arrow opacity/thickness represents attention strength")
    
    fig, ax = plot_attention_graph(
        attention_weights,
        tokens=tokens,
        threshold=0.15,
        save_path="attention_graph.png"
    )
    
    print("\n✓ Saved visualization to 'attention_graph.png'")
    plt.show()


def demo_head_comparison():
    """Compare different attention heads."""
    print("\n" + "="*70)
    print("5. ATTENTION HEAD COMPARISON")
    print("="*70)
    
    # Create attention patterns with different characteristics
    seq_len = 6
    
    # Head 1: Local attention
    head1 = np.eye(seq_len) * 0.8 + np.eye(seq_len, k=1) * 0.1 + np.eye(seq_len, k=-1) * 0.1
    head1 = head1 / head1.sum(axis=1, keepdims=True)
    
    # Head 2: Position 0 attention
    head2 = np.zeros((seq_len, seq_len))
    head2[:, 0] = 0.7
    head2 += np.eye(seq_len) * 0.3
    head2 = head2 / head2.sum(axis=1, keepdims=True)
    
    # Head 3: Uniform attention
    head3 = np.ones((seq_len, seq_len)) / seq_len
    
    attention_heads = [head1, head2, head3]
    tokens = ['I', 'am', 'learning', 'about', 'attention', 'now']
    head_names = ['Local Attention', 'First Token Focus', 'Uniform Attention']
    
    print(f"\nComparing {len(attention_heads)} different attention patterns:")
    for name in head_names:
        print(f"  - {name}")
    
    fig, axes = compare_attention_heads(
        attention_heads,
        tokens=tokens,
        head_names=head_names,
        save_path="attention_comparison.png"
    )
    
    print("\n✓ Saved visualization to 'attention_comparison.png'")
    plt.show()


def demo_transformer_attention():
    """Demonstrate full transformer attention."""
    print("\n" + "="*70)
    print("6. FULL TRANSFORMER ATTENTION PATTERNS")
    print("="*70)
    
    # Create a small transformer
    vocab_size = 50
    d_model = 64
    num_heads = 4
    
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=128,
        dropout=0.0
    )
    
    # Disable dropout
    model.dropout.training = False
    for layer in model.encoder.layers + model.decoder.layers:
        layer.dropout1.training = False
        layer.dropout2.training = False
        if hasattr(layer, 'dropout3'):
            layer.dropout3.training = False
    
    # Create sample input
    src = np.array([[1, 5, 10, 15, 20, 2]])
    tgt = np.array([[1, 7, 12, 17, 2]])
    
    # Forward pass
    mask = create_causal_mask(tgt.shape[1])
    output = model(src, tgt, tgt_mask=mask)
    
    # Get attention weights
    encoder_attn = model.encoder.layers[0].self_attention.attention_weights[0]
    decoder_self_attn = model.decoder.layers[0].self_attention.attention_weights[0]
    decoder_cross_attn = model.decoder.layers[0].cross_attention.attention_weights[0]
    
    print(f"\nEncoder self-attention shape: {encoder_attn.shape}")
    print(f"Decoder self-attention shape: {decoder_self_attn.shape}")
    print(f"Decoder cross-attention shape: {decoder_cross_attn.shape}")
    
    # Visualize encoder attention
    print("\nVisualizing different attention types...")
    
    # Encoder
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Encoder self-attention
    im1 = axes[0].imshow(encoder_attn[0], cmap='viridis', aspect='auto')
    axes[0].set_title('Encoder Self-Attention\n(Head 1)', fontweight='bold')
    axes[0].set_xlabel('Source Tokens')
    axes[0].set_ylabel('Source Tokens')
    plt.colorbar(im1, ax=axes[0])
    
    # Decoder self-attention
    im2 = axes[1].imshow(decoder_self_attn[0], cmap='plasma', aspect='auto')
    axes[1].set_title('Decoder Self-Attention\n(Causal, Head 1)', fontweight='bold')
    axes[1].set_xlabel('Target Tokens')
    axes[1].set_ylabel('Target Tokens')
    plt.colorbar(im2, ax=axes[1])
    
    # Decoder cross-attention
    im3 = axes[2].imshow(decoder_cross_attn[0], cmap='cividis', aspect='auto')
    axes[2].set_title('Decoder Cross-Attention\n(Target→Source, Head 1)', fontweight='bold')
    axes[2].set_xlabel('Source Tokens')
    axes[2].set_ylabel('Target Tokens')
    plt.colorbar(im3, ax=axes[2])
    
    plt.suptitle('Transformer Attention Patterns', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("attention_transformer.png", dpi=300, bbox_inches='tight')
    
    print("\n✓ Saved visualization to 'attention_transformer.png'")
    plt.show()


def main():
    """Run all visualization demos."""
    print("\n" + "#"*70)
    print("#")
    print("#  ATTENTION VISUALIZATION DEMONSTRATIONS")
    print("#  Using Matplotlib")
    print("#")
    print("#"*70)
    
    print("\nThis demo creates 6 different attention visualizations:")
    print("  1. Basic scaled dot-product attention")
    print("  2. Multi-head attention patterns")
    print("  3. Causal (masked) attention")
    print("  4. Attention flow graph")
    print("  5. Attention head comparison")
    print("  6. Full transformer attention")
    
    print("\nGenerating visualizations...\n")
    
    # Run all demos
    demo_basic_attention()
    demo_multihead_attention()
    demo_causal_attention()
    demo_attention_graph()
    demo_head_comparison()
    demo_transformer_attention()
    
    print("\n" + "="*70)
    print("ALL VISUALIZATIONS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  • attention_basic.png")
    print("  • attention_multihead.png")
    print("  • attention_causal.png")
    print("  • attention_graph.png")
    print("  • attention_comparison.png")
    print("  • attention_transformer.png")
    print("\nFor interactive visualization, run:")
    print("  streamlit run streamlit_app.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    main()
