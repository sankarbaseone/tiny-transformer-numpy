"""
Character-level next-character prediction task.

This demonstrates training a Transformer to predict the next character in a sequence.
Perfect for learning simple patterns like "abcabc..." or "123123...".
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import Transformer, create_causal_mask
from src.losses import cross_entropy_loss, compute_accuracy
from src.optimizer import Adam


class CharacterDataset:
    """Character-level dataset for next-character prediction."""
    
    def __init__(self, text, seq_len=20):
        """
        Initialize character dataset.
        
        Args:
            text: Training text string
            seq_len: Length of sequences to generate
        """
        self.text = text
        self.seq_len = seq_len
        
        # Create character vocabulary
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        
        # Character to index mapping
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}
        
        # Generate training sequences
        self.data = self._generate_sequences()
    
    def _generate_sequences(self):
        """Generate overlapping sequences from text."""
        sequences = []
        for i in range(len(self.text) - self.seq_len):
            # Input: characters at positions i to i+seq_len
            # Target: characters at positions i+1 to i+seq_len+1
            seq_in = self.text[i:i+self.seq_len]
            seq_out = self.text[i+1:i+self.seq_len+1]
            
            # Convert to indices
            idx_in = np.array([self.char_to_idx[ch] for ch in seq_in])
            idx_out = np.array([self.char_to_idx[ch] for ch in seq_out])
            
            sequences.append({'input': idx_in, 'target': idx_out})
        
        return sequences
    
    def get_batch(self, batch_size):
        """Get random batch."""
        indices = np.random.choice(len(self.data), batch_size, replace=False)
        
        inputs = np.array([self.data[i]['input'] for i in indices])
        targets = np.array([self.data[i]['target'] for i in indices])
        
        return {'input': inputs, 'target': targets}
    
    def __len__(self):
        return len(self.data)


def train_char_prediction(
    text="abcdefghijklmnopqrstuvwxyz" * 10,
    seq_len=15,
    d_model=64,
    num_heads=4,
    num_epochs=30,
    batch_size=16
):
    """
    Train character-level next-character prediction.
    
    Args:
        text: Training text
        seq_len: Sequence length
        d_model: Model dimension
        num_heads: Number of attention heads
        num_epochs: Training epochs
        batch_size: Batch size
    """
    print("="*70)
    print("CHARACTER-LEVEL NEXT-CHARACTER PREDICTION")
    print("="*70)
    
    # Create dataset
    print(f"\nCreating dataset from text...")
    dataset = CharacterDataset(text, seq_len=seq_len)
    
    print(f"  Text length: {len(text)} characters")
    print(f"  Vocabulary size: {dataset.vocab_size}")
    print(f"  Characters: {''.join(dataset.chars)}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Training sequences: {len(dataset)}")
    
    # Show example
    example = dataset.data[0]
    input_text = ''.join([dataset.idx_to_char[i] for i in example['input']])
    target_text = ''.join([dataset.idx_to_char[i] for i in example['target']])
    
    print(f"\nExample sequence:")
    print(f"  Input:  '{input_text}'")
    print(f"  Target: '{target_text}'")
    print(f"  (Predicting next character at each position)")
    
    # Initialize model
    print(f"\nInitializing Transformer...")
    model = Transformer(
        src_vocab_size=dataset.vocab_size,
        tgt_vocab_size=dataset.vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=2,
        num_decoder_layers=2,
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
    
    print(f"  Model dimension: {d_model}")
    print(f"  Attention heads: {num_heads}")
    
    # Optimizer
    optimizer = Adam(learning_rate=0.005)
    
    # Create causal mask
    causal_mask = create_causal_mask(seq_len)
    
    # Training
    print(f"\nTraining...")
    print(f"{'Epoch':>6} | {'Loss':>8} | {'Accuracy':>8}")
    print("-" * 30)
    
    for epoch in range(num_epochs):
        losses = []
        accs = []
        
        num_batches = min(20, len(dataset) // batch_size)
        
        for _ in range(num_batches):
            batch = dataset.get_batch(batch_size)
            
            # For character prediction, source and target are the same sequence
            # but target is shifted by 1
            src = batch['input']
            tgt_input = batch['input']  # Teacher forcing
            tgt_output = batch['target']
            
            # Forward pass
            logits = model(src, tgt_input, tgt_mask=causal_mask)
            
            # Loss and accuracy
            loss, grads = cross_entropy_loss(logits, tgt_output)
            acc = compute_accuracy(logits, tgt_output)
            
            # Simplified gradient updates
            for i in range(batch_size):
                for j in range(seq_len):
                    token = tgt_output[i, j]
                    grad = grads[i, j, :] @ model.output_projection.T
                    model.tgt_embedding[token] = optimizer.update(
                        model.tgt_embedding[token],
                        grad * 0.00001,
                        param_id=f'emb_{token}'
                    )
            
            losses.append(loss)
            accs.append(acc)
        
        if (epoch + 1) % 5 == 0:
            print(f"{epoch+1:6d} | {np.mean(losses):8.4f} | {np.mean(accs):7.2f}%")
    
    print(f"\n{'='*70}")
    print("Training complete!")
    print(f"{'='*70}\n")
    
    # Test predictions
    print("Sample predictions:\n")
    test_batch = dataset.get_batch(3)
    
    for i in range(3):
        src = test_batch['input'][i:i+1]
        tgt = test_batch['target'][i:i+1]
        
        logits = model(src, src, tgt_mask=causal_mask)
        predictions = np.argmax(logits, axis=-1)[0]
        
        input_text = ''.join([dataset.idx_to_char[idx] for idx in src[0]])
        target_text = ''.join([dataset.idx_to_char[idx] for idx in tgt[0]])
        pred_text = ''.join([dataset.idx_to_char[idx] for idx in predictions])
        
        print(f"Example {i+1}:")
        print(f"  Input:     '{input_text}'")
        print(f"  Expected:  '{target_text}'")
        print(f"  Predicted: '{pred_text}'")
        
        matches = sum(predictions[j] == tgt[0][j] for j in range(len(tgt[0])))
        print(f"  Accuracy: {matches}/{len(tgt[0])} characters correct")
        print()
    
    print("Note: This uses simplified gradient updates.")
    print("The model demonstrates the concept of next-character prediction.")


def main():
    """Main function."""
    np.random.seed(42)
    
    # Example: Repeating pattern
    pattern = "abcdefghij" * 20
    
    print("\nTraining on repeating pattern: 'abcdefghij' repeated 20 times\n")
    
    train_char_prediction(
        text=pattern,
        seq_len=15,
        d_model=64,
        num_heads=4,
        num_epochs=30,
        batch_size=16
    )


if __name__ == "__main__":
    main()
