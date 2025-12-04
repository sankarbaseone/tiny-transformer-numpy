"""
Toy datasets for training and testing the Transformer.

This module implements simple sequence tasks:
- Sequence Copying: Learn to copy input to output
- Sequence Reversal: Learn to reverse input sequence
- Simple Addition: Learn to add two numbers
"""

import numpy as np


class SequenceCopyDataset:
    """
    Sequence copying task dataset.
    
    The model learns to copy the input sequence to the output.
    This is a simple task to verify that the Transformer can learn.
    """
    
    def __init__(self, vocab_size=20, seq_len=10, num_samples=1000):
        """
        Initialize sequence copying dataset.
        
        Args:
            vocab_size: Size of vocabulary (excluding special tokens)
            seq_len: Length of sequences
            num_samples: Number of samples to generate
        """
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples
        
        # Special tokens
        self.PAD_TOKEN = 0
        self.SOS_TOKEN = 1  # Start of sequence
        self.EOS_TOKEN = 2  # End of sequence
        
        # Actual vocabulary starts at 3
        self.vocab_start = 3
        self.actual_vocab_size = vocab_size + self.vocab_start
        
        # Generate dataset
        self.data = self._generate_data()
    
    def _generate_data(self):
        """Generate sequence copying data."""
        data = []
        
        for _ in range(self.num_samples):
            # Generate random sequence (excluding special tokens)
            seq = np.random.randint(
                self.vocab_start, 
                self.actual_vocab_size, 
                size=self.seq_len
            )
            
            # Source: [SOS, seq..., EOS]
            src = np.concatenate([[self.SOS_TOKEN], seq, [self.EOS_TOKEN]])
            
            # Target input: [SOS, seq..., EOS]
            # Target output: [seq..., EOS, PAD] (shifted by 1)
            tgt_input = np.concatenate([[self.SOS_TOKEN], seq, [self.EOS_TOKEN]])
            tgt_output = np.concatenate([seq, [self.EOS_TOKEN], [self.PAD_TOKEN]])
            
            data.append({
                'src': src,
                'tgt_input': tgt_input,
                'tgt_output': tgt_output
            })
        
        return data
    
    def get_batch(self, batch_size):
        """
        Get a random batch of data.
        
        Args:
            batch_size: Number of samples in batch
            
        Returns:
            Dictionary with batched src, tgt_input, tgt_output
        """
        indices = np.random.choice(self.num_samples, batch_size, replace=False)
        
        src_batch = np.array([self.data[i]['src'] for i in indices])
        tgt_input_batch = np.array([self.data[i]['tgt_input'] for i in indices])
        tgt_output_batch = np.array([self.data[i]['tgt_output'] for i in indices])
        
        return {
            'src': src_batch,
            'tgt_input': tgt_input_batch,
            'tgt_output': tgt_output_batch
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx]


class SequenceReversalDataset:
    """
    Sequence reversal task dataset.
    
    The model learns to reverse the input sequence.
    """
    
    def __init__(self, vocab_size=20, seq_len=10, num_samples=1000):
        """
        Initialize sequence reversal dataset.
        
        Args:
            vocab_size: Size of vocabulary (excluding special tokens)
            seq_len: Length of sequences
            num_samples: Number of samples to generate
        """
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples
        
        # Special tokens
        self.PAD_TOKEN = 0
        self.SOS_TOKEN = 1
        self.EOS_TOKEN = 2
        
        self.vocab_start = 3
        self.actual_vocab_size = vocab_size + self.vocab_start
        
        self.data = self._generate_data()
    
    def _generate_data(self):
        """Generate sequence reversal data."""
        data = []
        
        for _ in range(self.num_samples):
            # Generate random sequence
            seq = np.random.randint(
                self.vocab_start,
                self.actual_vocab_size,
                size=self.seq_len
            )
            
            # Reverse the sequence
            reversed_seq = seq[::-1]
            
            # Source: [SOS, seq..., EOS]
            src = np.concatenate([[self.SOS_TOKEN], seq, [self.EOS_TOKEN]])
            
            # Target: [SOS, reversed_seq..., EOS]
            tgt_input = np.concatenate([[self.SOS_TOKEN], reversed_seq, [self.EOS_TOKEN]])
            tgt_output = np.concatenate([reversed_seq, [self.EOS_TOKEN], [self.PAD_TOKEN]])
            
            data.append({
                'src': src,
                'tgt_input': tgt_input,
                'tgt_output': tgt_output
            })
        
        return data
    
    def get_batch(self, batch_size):
        """Get a random batch of data."""
        indices = np.random.choice(self.num_samples, batch_size, replace=False)
        
        src_batch = np.array([self.data[i]['src'] for i in indices])
        tgt_input_batch = np.array([self.data[i]['tgt_input'] for i in indices])
        tgt_output_batch = np.array([self.data[i]['tgt_output'] for i in indices])
        
        return {
            'src': src_batch,
            'tgt_input': tgt_input_batch,
            'tgt_output': tgt_output_batch
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx]


def create_dataset(task='copy', vocab_size=20, seq_len=10, num_samples=1000):
    """
    Factory function to create datasets.
    
    Args:
        task: Type of task ('copy' or 'reverse')
        vocab_size: Size of vocabulary
        seq_len: Length of sequences
        num_samples: Number of samples
        
    Returns:
        Dataset object
    """
    if task == 'copy':
        return SequenceCopyDataset(vocab_size, seq_len, num_samples)
    elif task == 'reverse':
        return SequenceReversalDataset(vocab_size, seq_len, num_samples)
    else:
        raise ValueError(f"Unknown task: {task}")
