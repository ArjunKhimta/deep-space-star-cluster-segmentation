#!/usr/bin/env python3
"""
Quick script to view evaluation graphs
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path

def view_graphs():
    """Display all evaluation graphs"""
    plots_dir = Path("evaluation_results/plots")
    
    graphs = {
        "Metrics Summary": plots_dir / "metrics_summary.png",
        "Confusion Matrix": plots_dir / "confusion_matrix.png",
        "Precision-Recall Curve": plots_dir / "precision_recall_curve.png"
    }
    
    print("="*60)
    print("STAR CLUSTER SEGMENTATION - EVALUATION GRAPHS")
    print("="*60)
    
    fig, axes = plt.subplots(1, len(graphs), figsize=(18, 6))
    if len(graphs) == 1:
        axes = [axes]
    
    for idx, (name, path) in enumerate(graphs.items()):
        if path.exists():
            img = mpimg.imread(path)
            axes[idx].imshow(img)
            axes[idx].axis('off')
            axes[idx].set_title(name, fontsize=12, fontweight='bold')
            print(f"✓ Loaded: {name}")
        else:
            axes[idx].text(0.5, 0.5, f"{name}\nNot Found", 
                          ha='center', va='center', fontsize=14)
            axes[idx].axis('off')
            print(f"✗ Not found: {name}")
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*60)
    print("Graph file locations:")
    for name, path in graphs.items():
        print(f"  {name}: {path.absolute()}")
    print("="*60)

if __name__ == "__main__":
    view_graphs()

