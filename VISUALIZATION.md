# Attention Visualization Guide

## Overview

This guide shows you how to visualize attention patterns in the Tiny Transformer using both matplotlib (static visualizations) and Streamlit (interactive app).

## Installation

```bash
pip install matplotlib streamlit
```

Or install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 1. Static Visualizations (Matplotlib)

### Quick Start

Run the comprehensive demo to generate all visualizations:

```bash
python demo_visualizations.py
```

This creates 6 PNG files showing different attention patterns.

### Available Visualizations

#### 1.1 Basic Attention Heatmap

Visualizes scaled dot-product attention weights:

```python
from visualize_attention import plot_attention_heatmap
from src.attention import ScaledDotProductAttention

# Compute attention
attention = ScaledDotProductAttention()
output, weights = attention(Q, K, V)

# Visualize
plot_attention_heatmap(
    weights[0],
    tokens=['The', 'cat', 'sat'],
    title="Attention Weights",
    save_path="attention.png"
)
```

**Output**: Heatmap showing how each token attends to others

#### 1.2 Multi-Head Attention

Shows attention patterns across multiple heads:

```python
from visualize_attention import plot_multihead_attention
from src import MultiHeadAttention

mha = MultiHeadAttention(d_model=64, num_heads=4)
output = mha(Q, K, V)

plot_multihead_attention(
    mha.attention_weights[0],
    num_heads=4,
    tokens=tokens,
    save_path="multihead.png"
)
```

**Output**: Grid of heatmaps, one per attention head

#### 1.3 Causal Attention

Visualizes decoder self-attention with causal masking:

```python
from src import create_causal_mask

mask = create_causal_mask(seq_len)
output, weights = attention(Q, K, V, mask[0, 0])

plot_attention_heatmap(weights[0], title="Causal Attention")
```

**Output**: Triangular heatmap (future positions masked)

#### 1.4 Attention Flow Graph

Shows attention as directed graph:

```python
from visualize_attention import plot_attention_graph

plot_attention_graph(
    attention_weights,
    tokens=['I', 'love', 'AI'],
    threshold=0.1,
    save_path="graph.png"
)
```

**Output**: Circular graph with arrows showing attention flow

#### 1.5 Head Comparison

Compare attention patterns side-by-side:

```python
from visualize_attention import compare_attention_heads

compare_attention_heads(
    [head1_weights, head2_weights, head3_weights],
    tokens=tokens,
    head_names=['Local', 'Global', 'Uniform']
)
```

**Output**: Side-by-side comparison of heads

#### 1.6 Animated Attention

Create animated attention flows:

```python
from visualize_attention import animate_attention_flow

# attention_sequence is a list of attention matrices over time
anim, fig = animate_attention_flow(
    attention_sequence,
    tokens=tokens,
    save_path="attention.gif",
    fps=2
)
```

**Output**: Animated GIF showing attention evolution

---

## 2. Interactive App (Streamlit)

### Launch the App

```bash
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

### Features

#### 2.1 Scaled Dot-Product Attention

- **Controls**: Adjust sequence length and dimension
- **Visualization**: Interactive heatmap
- **Metrics**: Max/min attention values, row sum verification

#### 2.2 Multi-Head Attention

- **Controls**: Configure number of heads and model dimension
- **Visualization**: Select individual heads or view all
- **Features**: Dynamic head selection with slider

#### 2.3 Full Transformer

- **Controls**: Vocabulary size, sequence length, model parameters
- **Visualizations**:
  - Encoder self-attention
  - Decoder self-attention (causal)
  - Decoder cross-attention

- **Features**: Toggle causal masking, select attention type

### App Screenshots

```
┌─────────────────────────────────────┐
│  🔍 Transformer Attention Visualizer│
├─────────────────────────────────────┤
│ Sidebar:                            │
│  • Visualization Type               │
│  • Model Parameters                 │
│  • Generate Button                  │
├─────────────────────────────────────┤
│ Main Area:                          │
│  • Interactive Heatmaps             │
│  • Real-time Updates                │
│  • Attention Statistics             │
└─────────────────────────────────────┘
```

---

## 3. Example Use Cases

### Use Case 1: Understanding Attention Patterns

```python
# See how a model attends to different words
tokens = ['The', 'quick', 'brown', 'fox']

# Generate attention
model = Transformer(...)
output = model(src, tgt)

# Visualize
plot_attention_heatmap(
    model.encoder.layers[0].self_attention.attention_weights[0][0],
    tokens=tokens
)
```

### Use Case 2: Comparing Different Heads

```python
# Extract all head attentions
all_heads = model.encoder.layers[0].self_attention.attention_weights[0]

# Visualize in grid
plot_multihead_attention(all_heads, num_heads=4)
```

### Use Case 3: Debugging Causal Masking

```python
# Verify causal mask is working
decoder_attn = model.decoder.layers[0].self_attention.attention_weights[0][0]

plot_attention_heatmap(
    decoder_attn,
    title="Decoder Self-Attention (Should be triangular)"
)
```

---

## 4. Customization

### Custom Colormaps

```python
import matplotlib.pyplot as plt

# Use different colormap
plot_attention_heatmap(
    weights,
    tokens=tokens,
    title="Custom Colors"
)
plt.gca().images[0].set_cmap('plasma')  # or 'viridis', 'cividis', etc.
```

### Custom Thresholds

```python
# Show only strong attention connections
plot_attention_graph(
    weights,
    tokens=tokens,
    threshold=0.3  # Only show weights > 0.3
)
```

### Save High-Resolution

```python
plot_attention_heatmap(
    weights,
    save_path="attention_hires.png"
)

# Then manually save at higher DPI
plt.savefig("attention.png", dpi=600, bbox_inches='tight')
```

---

## 5. Tips & Tricks

### Performance

- For large sequences (>20 tokens), hide token labels for clarity
- Use lower resolution for quick exploration, high DPI for papers
- Streamlit app caches computations for faster interaction

### Interpretation

- **Diagonal patterns**: Model attending to same position (self-attention)
- **Vertical bands**: Strong attention to specific tokens (e.g., [CLS])
- **Horizontal patterns**: Broadcasting information from one token
- **Triangular (causal)**: Future positions masked in decoder

### Common Patterns

1. **Positional patterns**: Early heads often learn position-based attention
2. **Syntactic patterns**: Some heads focus on grammatical relationships
3. **Semantic patterns**: Later heads capture meaning-based attention

---

## 6. Troubleshooting

### Issue: Visualizations not showing

**Solution**: Make sure matplotlib backend is set correctly
```python
import matplotlib
matplotlib.use('TkAgg')  # or 'Qt5Agg'
```

### Issue: Streamlit app won't start

**Solution**: Check streamlit installation
```bash
pip install --upgrade streamlit
streamlit hello  # Test installation
```

### Issue: Attention weights all zeros

**Solution**: Verify model has been run forward
```python
# Make sure to run forward pass first
output = model(src, tgt)

# Then access weights
weights = model.encoder.layers[0].self_attention.attention_weights
```

---

## 7. Advanced Examples

### Animate Training Progress

```python
attention_history = []

for epoch in range(num_epochs):
    # Training step
    output = model(src, tgt)
    
    # Store attention
    attention_history.append(
        model.encoder.layers[0].self_attention.attention_weights[0][0].copy()
    )

# Create animation
animate_attention_flow(
    attention_history,
    save_path="training_attention.gif",
    fps=2
)
```

### Compare Layers

```python
# Get attention from different layers
layer1_attn = model.encoder.layers[0].self_attention.attention_weights[0][0]
layer2_attn = model.encoder.layers[1].self_attention.attention_weights[0][0]

compare_attention_heads(
    [layer1_attn, layer2_attn],
    head_names=['Layer 1', 'Layer 2']
)
```

---

## Summary

You now have two powerful ways to visualize attention:

1. **Matplotlib**: Static, publication-ready visualizations
2. **Streamlit**: Interactive exploration and rapid prototyping

Both tools help you understand how your Transformer processes information!

For more examples, see:
- `demo_visualizations.py` - All matplotlib examples
- `streamlit_app.py` - Interactive app source code
