"""
Interactive Streamlit app for visualizing Transformer attention.

Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import Transformer, MultiHeadAttention, create_causal_mask
from src.attention import ScaledDotProductAttention
from training.dataset import create_dataset


st.set_page_config(
    page_title="Transformer Attention Visualizer",
    page_icon="🔍",
    layout="wide"
)


def plot_attention_heatmap(attention_weights, tokens=None):
    """Create attention heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(attention_weights, cmap='viridis', aspect='auto')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20)
    
    if tokens is not None:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens)
    
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    ax.set_title('Attention Weights Heatmap', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def main():
    st.title("🔍 Transformer Attention Visualizer")
    st.markdown("Interactive visualization of attention mechanisms in Transformers")
    
    # Sidebar controls
    st.sidebar.header("Configuration")
    
    viz_type = st.sidebar.selectbox(
        "Visualization Type",
        ["Scaled Dot-Product Attention", "Multi-Head Attention", "Full Transformer"]
    )
    
    # Main content
    if viz_type == "Scaled Dot-Product Attention":
        st.header("1️⃣ Scaled Dot-Product Attention")
        
        st.markdown("""
        $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right) V$$
        """)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Parameters")
            seq_len = st.slider("Sequence Length", 3, 10, 6)
            d_k = st.slider("Key Dimension (d_k)", 4, 64, 8)
            
            if st.button("Generate Random Inputs"):
                st.session_state.Q = np.random.randn(1, seq_len, d_k)
                st.session_state.K = np.random.randn(1, seq_len, d_k)
                st.session_state.V = np.random.randn(1, seq_len, d_k)
        
        with col2:
            if 'Q' in st.session_state:
                # Compute attention
                attention = ScaledDotProductAttention()
                output, weights = attention(
                    st.session_state.Q,
                    st.session_state.K,
                    st.session_state.V
                )
                
                st.subheader("Attention Weights")
                fig = plot_attention_heatmap(weights[0])
                st.pyplot(fig)
                
                # Show statistics
                st.metric("Max Attention", f"{weights[0].max():.3f}")
                st.metric("Min Attention", f"{weights[0].min():.3f}")
                
                # Show that rows sum to 1
                row_sums = weights[0].sum(axis=1)
                st.success(f"✓ All rows sum to ~1.0: {np.allclose(row_sums, 1.0)}")
    
    elif viz_type == "Multi-Head Attention":
        st.header("2️⃣ Multi-Head Attention")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Parameters")
            d_model = st.slider("Model Dimension", 32, 128, 64, step=32)
            num_heads = st.selectbox("Number of Heads", [2, 4, 8])
            seq_len = st.slider("Sequence Length", 4, 12, 8)
            
            st.info(f"Dimension per head: {d_model // num_heads}")
            
            if st.button("Compute Multi-Head Attention"):
                # Create inputs
                Q = np.random.randn(1, seq_len, d_model)
                K = np.random.randn(1, seq_len, d_model)
                V = np.random.randn(1, seq_len, d_model)
                
                # Multi-head attention
                mha = MultiHeadAttention(d_model, num_heads)
                output = mha(Q, K, V)
                
                st.session_state.mha_weights = mha.attention_weights[0]
                st.session_state.num_heads = num_heads
        
        with col2:
            if 'mha_weights' in st.session_state:
                st.subheader("Attention Patterns by Head")
                
                # Select head to visualize
                head_idx = st.slider("Select Head", 0, st.session_state.num_heads - 1, 0)
                
                fig = plot_attention_heatmap(st.session_state.mha_weights[head_idx])
                st.pyplot(fig)
                
                # Show all heads in grid
                with st.expander("Show All Heads"):
                    rows = int(np.ceil(st.session_state. num_heads / 2))
                    for row in range(rows):
                        cols = st.columns(2)
                        for col_idx in range(2):
                            head = row * 2 + col_idx
                            if head < st.session_state.num_heads:
                                with cols[col_idx]:
                                    fig, ax = plt.subplots(figsize=(5, 4))
                                    im = ax.imshow(
                                        st.session_state.mha_weights[head],
                                        cmap='plasma',
                                        aspect='auto'
                                    )
                                    ax.set_title(f'Head {head + 1}')
                                    plt.colorbar(im, ax=ax)
                                    st.pyplot(fig)
    
    else:  # Full Transformer
        st.header("3️⃣ Full Transformer Attention")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Model Configuration")
            vocab_size = st.number_input("Vocabulary Size", 10, 50, 20)
            seq_len = st.slider("Sequence Length", 4, 12, 6)
            d_model = st.selectbox("Model Dimension", [32, 64, 128])
            num_heads = st.selectbox("Attention Heads", [2, 4])
            
            use_causal_mask = st.checkbox("Use Causal Mask", value=True)
            
            if st.button("Generate Sample Data & Forward Pass"):
                # Create dataset
                dataset = create_dataset('copy', vocab_size=vocab_size-3, seq_len=seq_len, num_samples=10)
                
                # Get a sample
                sample = dataset[0]
                
                # Create model
                model = Transformer(
                    src_vocab_size=vocab_size,
                    tgt_vocab_size=vocab_size,
                    d_model=d_model,
                    num_heads=num_heads,
                    num_encoder_layers=1,
                    num_decoder_layers=1,
                    d_ff=d_model * 2,
                    dropout=0.0
                )
                
                # Disable dropout
                model.dropout.training = False
                for layer in model.encoder.layers + model.decoder.layers:
                    layer.dropout1.training = False
                    layer.dropout2.training = False
                    if hasattr(layer, 'dropout3'):
                        layer.dropout3.training = False
                
                # Forward pass
                src = sample['src'][np.newaxis, :]
                tgt = sample['tgt_input'][np.newaxis, :]
                
                mask = create_causal_mask(len(sample['tgt_input'])) if use_causal_mask else None
                
                output = model(src, tgt, tgt_mask=mask)
                
                # Store results
                st.session_state.encoder_attn = model.encoder.layers[0].self_attention.attention_weights[0]
                st.session_state.decoder_self_attn = model.decoder.layers[0].self_attention.attention_weights[0]
                st.session_state.decoder_cross_attn = model.decoder.layers[0].cross_attention.attention_weights[0]
                st.session_state.src_tokens = src[0]
                st.session_state.tgt_tokens = tgt[0]
                st.session_state.num_heads_full = num_heads
        
        with col2:
            if 'encoder_attn' in st.session_state:
                st.subheader("Attention Visualizations")
                
                attn_type = st.radio(
                    "Attention Type",
                    ["Encoder Self-Attention", "Decoder Self-Attention", "Decoder Cross-Attention"]
                )
                
                head_idx = st.slider("Head", 0, st.session_state.num_heads_full - 1, 0)
                
                if attn_type == "Encoder Self-Attention":
                    fig = plot_attention_heatmap(
                        st.session_state.encoder_attn[head_idx],
                        tokens=[str(t) for t in st.session_state.src_tokens]
                    )
                    st.pyplot(fig)
                    st.caption("Shows how source tokens attend to each other")
                
                elif attn_type == "Decoder Self-Attention":
                    fig = plot_attention_heatmap(
                        st.session_state.decoder_self_attn[head_idx],
                        tokens=[str(t) for t in st.session_state.tgt_tokens]
                    )
                    st.pyplot(fig)
                    st.caption("Shows how target tokens attend to each other (with causal masking)")
                
                else:  # Cross-attention
                    fig, ax = plt.subplots(figsize=(10, 8))
                    im = ax.imshow(
                        st.session_state.decoder_cross_attn[head_idx],
                        cmap='viridis',
                        aspect='auto'
                    )
                    ax.set_xticks(range(len(st.session_state.src_tokens)))
                    ax.set_yticks(range(len(st.session_state.tgt_tokens)))
                    ax.set_xticklabels([str(t) for t in st.session_state.src_tokens])
                    ax.set_yticklabels([str(t) for t in st.session_state.tgt_tokens])
                    ax.set_xlabel('Source Tokens')
                    ax.set_ylabel('Target Tokens')
                    ax.set_title('Cross-Attention: Target → Source')
                    plt.colorbar(im, ax=ax)
                    st.pyplot(fig)
                    st.caption("Shows how target tokens attend to source tokens")
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **About**
    
    This app visualizes attention mechanisms in Transformers:
    - Scaled dot-product attention
    - Multi-head attention
    - Encoder/Decoder attention patterns
    
    Built with NumPy & Streamlit
    """)


if __name__ == "__main__":
    main()
