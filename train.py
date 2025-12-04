"""
Simplified training script for Tiny Transformer on toy tasks.

This demonstrates the training loop structure without full backpropagation.
Updates only embeddings and output projection to show that learning is possible.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import Transformer, create_causal_mask, create_padding_mask
from src.losses import masked_cross_entropy_loss, compute_accuracy
from src.optimizer import Adam, LearningRateScheduler
from training.dataset import create_dataset


def train(
    task='copy',
    vocab_size=15,
    seq_len=6,
    batch_size=16,
    num_epochs=50,
    d_model=64,
    num_heads=2,
    num_layers=2,
    d_ff=128,
    dropout=0.1,
    learning_rate=0.001
):
    """
    Train Transformer with full backpropagation.
    """
    print("="*70)
    print(f"TRAINING - {task.upper()} TASK")
    print("="*70)
    
    # Create dataset
    print(f"\nCreating dataset...")
    dataset = create_dataset(task=task, vocab_size=vocab_size, seq_len=seq_len, num_samples=1000)
    
    print(f"  Task: Sequence {task}")
    print(f"  Vocabulary: {dataset.actual_vocab_size} tokens")
    print(f"  Sequence length: {seq_len}")
    print(f"  Training samples: {len(dataset)}")
    
    # Initialize model
    print(f"\nInitializing model...")
    model = Transformer(
        src_vocab_size=dataset.actual_vocab_size,
        tgt_vocab_size=dataset.actual_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        d_ff=d_ff,
        dropout=dropout,
        pad_idx=dataset.PAD_TOKEN
    )
    
    # Optimizer and Scheduler
    optimizer = Adam(learning_rate=learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9)
    # scheduler = LearningRateScheduler(d_model, warmup_steps=4000)
    
    print(f"  Model dimension: {d_model}")
    print(f"  Heads: {num_heads}, Layers: {num_layers}")
    print(f"  Optimizer: {optimizer}")
    print(f"  Epochs: {num_epochs}, Batch size: {batch_size}")
    
    # Training loop
    print(f"\n{'='*70}")
    print("Training...")
    print(f"{'='*70}\n")
    print(f"{'Epoch':>6} | {'Loss':>8} | {'Accuracy':>8}")
    print("-" * 30)
    
    for epoch in range(num_epochs):
        epoch_losses = []
        epoch_accs = []
        
        num_batches = len(dataset) // batch_size
        
        for batch_idx in range(num_batches):
            # 1. Update Learning Rate
            # lr = scheduler.get_lr()
            # optimizer.learning_rate = lr
            
            # 2. Increment Optimizer Step
            optimizer.step()
            
            # 3. Get batch
            batch = dataset.get_batch(batch_size)
            src = batch['src']
            tgt_input = batch['tgt_input']
            tgt_output = batch['tgt_output']
            
            # Create masks
            # Source mask: (batch, 1, 1, src_len)
            src_mask = create_padding_mask(src, dataset.PAD_TOKEN)
            
            # Target mask: (batch, 1, tgt_len, tgt_len)
            # Combine causal mask and padding mask
            tgt_len = tgt_input.shape[1]
            causal_mask = create_causal_mask(tgt_len)
            tgt_pad_mask = create_padding_mask(tgt_input, dataset.PAD_TOKEN)
            tgt_mask = np.maximum(causal_mask, tgt_pad_mask)
            
            # 4. Forward pass
            logits = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask)
            
            # 5. Compute loss
            # Create mask for loss (ignore padding in output)
            loss_mask = (tgt_output != dataset.PAD_TOKEN).astype(np.float32)
            
            loss, grad_output = masked_cross_entropy_loss(
                logits, 
                tgt_output, 
                loss_mask
            )
            
            # 6. Backward pass
            model.backward(grad_output)
            
            # 7. Update parameters
            model.update_parameters(optimizer)
            
            # Compute accuracy
            acc = compute_accuracy(logits, tgt_output, loss_mask)
            
            epoch_losses.append(loss)
            epoch_accs.append(acc)
        
        # Print progress
        avg_loss = np.mean(epoch_losses)
        avg_acc = np.mean(epoch_accs)
        
        if (epoch + 1) % 5 == 0:
            print(f"{epoch+1:6d} | {avg_loss:8.4f} | {avg_acc:7.2f}%")
    
    print(f"\n{'='*70}")
    print("Training complete!")
    print(f"{'='*70}\n")
    
    # Test predictions
    print("Sample predictions:\n")
    test_batch = dataset.get_batch(3)
    
    for i in range(3):
        src = test_batch['src'][i:i+1]
        tgt_input = test_batch['tgt_input'][i:i+1]
        tgt_output = test_batch['tgt_output'][i:i+1]
        
        # Create masks for inference
        src_mask = create_padding_mask(src, dataset.PAD_TOKEN)
        tgt_len = tgt_input.shape[1]
        causal_mask = create_causal_mask(tgt_len)
        tgt_pad_mask = create_padding_mask(tgt_input, dataset.PAD_TOKEN)
        tgt_mask = np.maximum(causal_mask, tgt_pad_mask)
        
        logits = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask)
        predictions = np.argmax(logits, axis=-1)[0]
        
        print(f"Example {i+1}:")
        print(f"  Input:     {list(src[0])}")
        print(f"  Expected:  {list(tgt_output[0])}")
        print(f"  Predicted: {list(predictions)}")
        
        # Calculate match on non-padding tokens
        valid_indices = tgt_output[0] != dataset.PAD_TOKEN
        matches = np.sum(predictions[valid_indices] == tgt_output[0][valid_indices])
        total = np.sum(valid_indices)
        print(f"  Match: {matches}/{total} tokens")
        print()
    
    return model


def main():
    """Main function."""
    np.random.seed(42)
    
    model = train(
        task='copy',
        vocab_size=15,
        seq_len=6,
        batch_size=32,
        num_epochs=50,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        dropout=0.1,
        learning_rate=0.0005
    )


if __name__ == "__main__":
    main()
