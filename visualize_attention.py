"""
Attention visualization utilities using matplotlib.

This module provides tools to visualize:
- Attention weight heatmaps
- Multi-head attention patterns
- Animated attention flows
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap


def plot_attention_heatmap(attention_weights, tokens=None, title="Attention Weights", save_path=None):
    """
    Plot attention weights as a heatmap.
    
    Args:
        attention_weights: Attention matrix of shape (seq_len, seq_len)
        tokens: Optional list of token labels
        title: Plot title
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    im = ax.imshow(attention_weights, cmap='viridis', aspect='auto')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20)
    
    # Set labels
    if tokens is not None:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens)
    
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add grid
    ax.set_xticks(np.arange(attention_weights.shape[1]) - 0.5, minor=True)
    ax.set_yticks(np.arange(attention_weights.shape[0]) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax


def plot_multihead_attention(attention_weights, num_heads=8, tokens=None, save_path=None):
    """
    Plot attention patterns for all heads.
    
    Args:
        attention_weights: Attention tensor of shape (num_heads, seq_len, seq_len)
        num_heads: Number of attention heads
        tokens: Optional list of token labels
        save_path: Optional path to save figure
    """
    rows = int(np.ceil(num_heads / 4))
    cols = min(4, num_heads)
    
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
    
    if num_heads == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for head_idx in range(num_heads):
        ax = axes[head_idx]
        
        # Plot heatmap
        im = ax.imshow(attention_weights[head_idx], cmap='plasma', aspect='auto', vmin=0, vmax=1)
        
        # Set labels
        if tokens is not None and len(tokens) <= 10:  # Only show labels for short sequences
            ax.set_xticks(range(len(tokens)))
            ax.set_yticks(range(len(tokens)))
            ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(tokens, fontsize=8)
        
        ax.set_title(f'Head {head_idx + 1}', fontweight='bold')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # Hide unused subplots
    for idx in range(num_heads, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Multi-Head Attention Patterns', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, axes


def animate_attention_flow(attention_sequence, tokens=None, save_path=None, fps=2):
    """
    Create an animated visualization of attention weights over time.
    
    Args:
        attention_sequence: List of attention matrices, each of shape (seq_len, seq_len)
        tokens: Optional list of token labels
        save_path: Optional path to save animation (.gif or .mp4)
        fps: Frames per second for animation
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Initialize with first frame
    im = ax.imshow(attention_sequence[0], cmap='viridis', aspect='auto', vmin=0, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20)
    
    # Set labels
    if tokens is not None:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens)
    
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    title = ax.set_title('Attention Flow - Step 0', fontsize=14, fontweight='bold')
    
    # Add grid
    ax.set_xticks(np.arange(attention_sequence[0].shape[1]) - 0.5, minor=True)
    ax.set_yticks(np.arange(attention_sequence[0].shape[0]) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)
    
    def update(frame):
        im.set_array(attention_sequence[frame])
        title.set_text(f'Attention Flow - Step {frame}')
        return [im, title]
    
    # Create animation
    anim = animation.FuncAnimation(
        fig, update, frames=len(attention_sequence),
        interval=1000//fps, blit=True, repeat=True
    )
    
    if save_path:
        if save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=fps)
        elif save_path.endswith('.mp4'):
            anim.save(save_path, writer='ffmpeg', fps=fps)
    
    return anim, fig


def plot_attention_graph(attention_weights, tokens, threshold=0.1, save_path=None):
    """
    Plot attention as a directed graph showing strong connections.
    
    Args:
        attention_weights: Attention matrix of shape (seq_len, seq_len)
        tokens: List of token labels
        threshold: Minimum attention weight to show
        save_path: Optional path to save figure
    """
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    seq_len = len(tokens)
    
    # Position tokens in a circle
    angles = np.linspace(0, 2 * np.pi, seq_len, endpoint=False)
    positions = np.column_stack([np.cos(angles), np.sin(angles)])
    
    # Draw tokens as circles
    for i, (pos, token) in enumerate(zip(positions, tokens)):
        circle = plt.Circle(pos, 0.1, color='lightblue', ec='black', zorder=10)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], str(token), ha='center', va='center', 
                fontsize=10, fontweight='bold', zorder=11)
    
    # Draw attention arrows
    for i in range(seq_len):
        for j in range(seq_len):
            if attention_weights[i, j] > threshold:
                # Draw arrow from j (key) to i (query)
                arrow = FancyArrowPatch(
                    positions[j], positions[i],
                    arrowstyle='->', 
                    color='red', 
                    alpha=attention_weights[i, j],
                    linewidth=2 * attention_weights[i, j],
                    mutation_scale=20,
                    zorder=5
                )
                ax.add_patch(arrow)
    
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Attention Flow Graph', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax


def compare_attention_heads(attention_weights, tokens=None, head_names=None, save_path=None):
    """
    Compare attention patterns from different heads side-by-side.
    
    Args:
        attention_weights: List of attention matrices
        tokens: Optional list of token labels
        head_names: Optional list of head names
        save_path: Optional path to save figure
    """
    num_heads = len(attention_weights)
    
    fig, axes = plt.subplots(1, num_heads, figsize=(5*num_heads, 4))
    
    if num_heads == 1:
        axes = [axes]
    
    for idx, (ax, weights) in enumerate(zip(axes, attention_weights)):
        im = ax.imshow(weights, cmap='viridis', aspect='auto', vmin=0, vmax=1)
        
        if tokens is not None:
            ax.set_xticks(range(len(tokens)))
            ax.set_yticks(range(len(tokens)))
            ax.set_xticklabels(tokens, rotation=45, ha='right')
            if idx == 0:
                ax.set_yticklabels(tokens)
            else:
                ax.set_yticklabels([])
        
        if head_names and idx < len(head_names):
            ax.set_title(head_names[idx], fontweight='bold')
        else:
            ax.set_title(f'Head {idx + 1}', fontweight='bold')
        
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    plt.suptitle('Attention Head Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, axes
