# Tiny Transformer - NumPy Implementation

A minimal Transformer model implementation from scratch using only NumPy, focusing on the Self-Attention mechanism.

## ✅ All Core Features Implemented

- ✓ **Scaled Dot-Product Attention** - Core attention mechanism
- ✓ **Multi-Head Attention** - Parallel attention heads  
- ✓ **Positional Encoding** - Sinusoidal position embeddings
- ✓ **Training on Copy Task** - Full training loop
- ✓ **Character-Level Prediction** - Next-character prediction

📖 **See [FEATURES.md](FEATURES.md) for detailed documentation of all features**

## Features

- **Self-Attention Mechanism**: Core attention computation with Q, K, V
- **Multi-Head Attention**: Parallel attention heads for richer representations
- **Positional Encoding**: Sinusoidal position embeddings
- **Encoder & Decoder Blocks**: Standard Transformer architecture
- **Pure NumPy**: No deep learning frameworks required

## Project Structure

```
tiny-transformer-numpy/
├── src/
│   ├── attention.py       # Self-Attention and Multi-Head Attention
│   ├── layers.py          # FeedForward, LayerNorm, PositionalEncoding
│   ├── blocks.py          # EncoderBlock, DecoderBlock
│   └── model.py           # Full Transformer Model
├── tests/
│   ├── test_attention.py  # Unit tests for attention mechanisms
│   └── demo.py            # Demo script
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install numpy

# Run simple example
python example.py

# Run comprehensive demo
python tests/demo.py

# Run tests
python tests/test_attention.py
```

## Usage

### Simple Example

```python
import numpy as np
from src import Transformer, create_causal_mask

# Initialize model
model = Transformer(
    src_vocab_size=100,
    tgt_vocab_size=100,
    d_model=64,
    num_heads=4,
    num_encoder_layers=2,
    num_decoder_layers=2
)

# Create input sequences (token indices)
src = np.array([[1, 5, 10, 15, 20, 2]])  # Shape: (batch_size, src_seq_len)
tgt = np.array([[1, 7, 12, 17, 2]])      # Shape: (batch_size, tgt_seq_len)

# Create causal mask for decoder
tgt_mask = create_causal_mask(tgt.shape[1])

# Forward pass
output = model(src, tgt, tgt_mask=tgt_mask)
# Output shape: (1, 5, 100) - logits for each position

# Get predictions
predictions = np.argmax(output, axis=-1)
```

### Advanced Usage


```python
# Encoder-only mode (BERT-style)
encoder_output = model.encode(src)

# Separate encode and decode
encoder_output = model.encode(src, src_mask=None)
decoder_output = model.decode(tgt, encoder_output, tgt_mask=tgt_mask)
```

## Attention Visualization 🔍

Visualize attention patterns using matplotlib or Streamlit!

### Static Visualizations (Matplotlib)

```bash
# Generate all visualization examples
python demo_visualizations.py
```

Creates 6 different visualizations:
- Basic scaled dot-product attention heatmaps
- Multi-head attention patterns
- Causal (masked) attention
- Attention flow graphs
- Head comparison
- Full transformer attention

### Interactive App (Streamlit)

```bash
# Install streamlit
pip install streamlit

# Run interactive app
streamlit run streamlit_app.py
```

Features:
- 🎚️ Adjust model parameters in real-time
- 📊 Visualize attention heatmaps
- 🔄 Compare multiple attention heads
- 🎯 Explore encoder/decoder attention
- 📈 Interactive plots

## Components

### Self-Attention
Computes attention scores using scaled dot-product:
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

### Multi-Head Attention
Splits embeddings into multiple heads for parallel attention computation.

### Positional Encoding
Adds position information using sinusoidal functions.

## Testing

```bash
python tests/test_attention.py
python tests/demo.py
```

## Training (Experimental)

A simplified training demonstration is included:

```bash
python train.py
```

> **Note**: The current training implementation uses simplified gradient updates and serves as a demonstration of the training loop structure. It updates only a subset of parameters. For production use, implement full backpropagation through all layers.

The training module includes:
- Cross-entropy loss with gradients
- Adam and SGD optimizers
- Toy datasets (sequence copying, reversal)
- Training loop structure

## License

MIT License
