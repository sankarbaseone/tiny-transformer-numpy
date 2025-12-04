"""
Loss functions for training the Transformer.

This module implements:
- Cross-Entropy Loss
- Masked Cross-Entropy Loss (ignoring padding)
"""

import numpy as np


def softmax(logits, axis=-1):
    """
    Compute softmax probabilities.
    
    Args:
        logits: Input logits
        axis: Axis to compute softmax over
        
    Returns:
        Softmax probabilities
    """
    exp_logits = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=axis, keepdims=True)


def cross_entropy_loss(logits, targets, reduction='mean'):
    """
    Compute cross-entropy loss.
    
    Args:
        logits: Predicted logits of shape (batch_size, seq_len, vocab_size)
        targets: Target token indices of shape (batch_size, seq_len)
        reduction: 'mean', 'sum', or 'none'
        
    Returns:
        loss: Scalar loss value or array of losses
        grads: Gradients w.r.t. logits
    """
    batch_size, seq_len, vocab_size = logits.shape
    
    # Compute softmax probabilities
    probs = softmax(logits, axis=-1)
    
    # Get probabilities for target tokens
    # Create indices for gathering
    batch_indices = np.arange(batch_size)[:, np.newaxis]
    seq_indices = np.arange(seq_len)[np.newaxis, :]
    
    # Get probabilities of correct tokens
    target_probs = probs[batch_indices, seq_indices, targets]
    
    # Compute negative log likelihood
    # Add small epsilon to avoid log(0)
    epsilon = 1e-10
    losses = -np.log(target_probs + epsilon)
    
    # Compute gradients
    # Gradient of cross-entropy w.r.t. logits is: probs - one_hot(targets)
    grads = probs.copy()
    grads[batch_indices, seq_indices, targets] -= 1.0
    
    # Apply reduction
    if reduction == 'mean':
        loss = np.mean(losses)
        grads = grads / (batch_size * seq_len)
    elif reduction == 'sum':
        loss = np.sum(losses)
    elif reduction == 'none':
        loss = losses
    else:
        raise ValueError(f"Unknown reduction: {reduction}")
    
    return loss, grads


def masked_cross_entropy_loss(logits, targets, mask, reduction='mean'):
    """
    Compute cross-entropy loss with masking (ignore padding).
    
    Args:
        logits: Predicted logits of shape (batch_size, seq_len, vocab_size)
        targets: Target token indices of shape (batch_size, seq_len)
        mask: Binary mask of shape (batch_size, seq_len), 1 for valid positions
        reduction: 'mean', 'sum', or 'none'
        
    Returns:
        loss: Scalar loss value
        grads: Gradients w.r.t. logits
    """
    batch_size, seq_len, vocab_size = logits.shape
    
    # Compute softmax probabilities
    probs = softmax(logits, axis=-1)
    
    # Get probabilities for target tokens
    batch_indices = np.arange(batch_size)[:, np.newaxis]
    seq_indices = np.arange(seq_len)[np.newaxis, :]
    target_probs = probs[batch_indices, seq_indices, targets]
    
    # Compute negative log likelihood
    epsilon = 1e-10
    losses = -np.log(target_probs + epsilon)
    
    # Apply mask
    losses = losses * mask
    
    # Compute gradients
    grads = probs.copy()
    grads[batch_indices, seq_indices, targets] -= 1.0
    
    # Apply mask to gradients
    grads = grads * mask[:, :, np.newaxis]
    
    # Apply reduction
    num_valid = np.sum(mask)
    if num_valid == 0:
        num_valid = 1  # Avoid division by zero
    
    if reduction == 'mean':
        loss = np.sum(losses) / num_valid
        grads = grads / num_valid
    elif reduction == 'sum':
        loss = np.sum(losses)
    elif reduction == 'none':
        loss = losses
    else:
        raise ValueError(f"Unknown reduction: {reduction}")
    
    return loss, grads


def compute_accuracy(logits, targets, mask=None):
    """
    Compute prediction accuracy.
    
    Args:
        logits: Predicted logits of shape (batch_size, seq_len, vocab_size)
        targets: Target token indices of shape (batch_size, seq_len)
        mask: Optional binary mask of shape (batch_size, seq_len)
        
    Returns:
        accuracy: Percentage of correct predictions
    """
    # Get predictions
    predictions = np.argmax(logits, axis=-1)
    
    # Compute correctness
    correct = (predictions == targets).astype(np.float32)
    
    # Apply mask if provided
    if mask is not None:
        correct = correct * mask
        num_valid = np.sum(mask)
        if num_valid == 0:
            return 0.0
        accuracy = np.sum(correct) / num_valid
    else:
        accuracy = np.mean(correct)
    
    return accuracy * 100.0  # Return as percentage
