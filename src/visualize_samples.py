#!/usr/bin/env python3
"""
Sample Visualization Script for Star Cluster Segmentation
Visualizes sample images with their annotations and segmentation masks
"""

import os
import sys
import cv2
import numpy as np
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw
import random
import logging
import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StarClusterVisualizer:
    def __init__(self, data_dir):
        """
        Initialize the star cluster visualizer
        
        Args:
            data_dir (str): Directory containing the dataset
        """
        self.data_dir = Path(data_dir)
        self.class_names = {0: 'star_cluster', 1: 'background'}
        self.class_colors = {0: 'red', 1: 'blue'}
        
        # Validate data directory
        self._validate_data_directory()
    
    def _validate_data_directory(self):
        """Validate the data directory structure"""
        required_dirs = ['images/train', 'images/val', 'images/test',
                        'labels/train', 'labels/val', 'labels/test']
        
        for dir_path in required_dirs:
            full_path = self.data_dir / dir_path
            if not full_path.exists():
                logger.warning(f"Directory not found: {full_path}")
    
    def load_yolo_annotations(self, label_path):
        """
        Load YOLO format annotations
        
        Args:
            label_path (str): Path to the label file
            
        Returns:
            list: List of annotations [class_id, x_center, y_center, width, height]
        """
        annotations = []
        
        if not os.path.exists(label_path):
            return annotations
        
        try:
            with open(label_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            annotations.append([class_id, x_center, y_center, width, height])
        except Exception as e:
            logger.error(f"Error loading annotations from {label_path}: {str(e)}")
        
        return annotations
    
    def yolo_to_pixel_coords(self, annotation, img_width, img_height):
        """
        Convert YOLO coordinates to pixel coordinates
        
        Args:
            annotation (list): [class_id, x_center, y_center, width, height] in YOLO format
            img_width (int): Image width in pixels
            img_height (int): Image height in pixels
            
        Returns:
            tuple: (class_id, x1, y1, x2, y2) in pixel coordinates
        """
        class_id, x_center, y_center, width, height = annotation
        
        # Convert normalized coordinates to pixel coordinates
        x_center_px = x_center * img_width
        y_center_px = y_center * img_height
        width_px = width * img_width
        height_px = height * img_height
        
        # Calculate bounding box corners
        x1 = x_center_px - width_px / 2
        y1 = y_center_px - height_px / 2
        x2 = x_center_px + width_px / 2
        y2 = y_center_px + height_px / 2
        
        return int(class_id), int(x1), int(y1), int(x2), int(y2)
    
    def visualize_sample(self, image_path, label_path=None, save_path=None, show=True):
        """
        Visualize a single sample with annotations
        
        Args:
            image_path (str): Path to the image
            label_path (str): Path to the label file (optional)
            save_path (str): Path to save the visualization (optional)
            show (bool): Whether to display the visualization
        """
        # Load image
        if not os.path.exists(image_path):
            logger.error(f"Image not found: {image_path}")
            return
        
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        
        # Load and draw annotations if available
        if label_path and os.path.exists(label_path):
            annotations = self.load_yolo_annotations(label_path)
            
            for annotation in annotations:
                class_id, x1, y1, x2, y2 = self.yolo_to_pixel_coords(
                    annotation, image.shape[1], image.shape[0]
                )
                
                # Create rectangle
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2,
                    edgecolor=self.class_colors.get(class_id, 'green'),
                    facecolor='none'
                )
                ax.add_patch(rect)
                
                # Add text label
                class_name = self.class_names.get(class_id, f'class_{class_id}')
                ax.text(
                    x1, y1 - 10,
                    class_name,
                    color='white',
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=self.class_colors.get(class_id, 'green'))
                )
        
        ax.set_title(f'Sample: {Path(image_path).name}')
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def visualize_random_samples(self, split='train', num_samples=5, output_dir='visualizations'):
        """
        Visualize random samples from a dataset split
        
        Args:
            split (str): Dataset split ('train', 'val', 'test')
            num_samples (int): Number of samples to visualize
            output_dir (str): Directory to save visualizations
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get image and label directories
        images_dir = self.data_dir / 'images' / split / 'images'
        labels_dir = self.data_dir / 'labels' / split / 'labels'
        
        if not images_dir.exists():
            logger.error(f"Images directory not found: {images_dir}")
            return
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(images_dir.glob(f"*{ext}"))
            image_files.extend(images_dir.glob(f"*{ext.upper()}"))
        
        if not image_files:
            logger.error(f"No image files found in {images_dir}")
            return
        
        # Randomly select samples
        selected_files = random.sample(image_files, min(num_samples, len(image_files)))
        
        logger.info(f"Visualizing {len(selected_files)} samples from {split} split")
        
        # Create subplot grid
        cols = min(3, len(selected_files))
        rows = (len(selected_files) + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if rows == 1:
            axes = [axes] if cols == 1 else axes
        else:
            axes = axes.flatten()
        
        # Visualize each sample
        for i, image_file in enumerate(selected_files):
            ax = axes[i]
            
            # Load image
            image = cv2.imread(str(image_file))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ax.imshow(image)
            
            # Load and draw annotations
            label_file = labels_dir / f"{image_file.stem}.txt"
            if label_file.exists():
                annotations = self.load_yolo_annotations(str(label_file))
                
                for annotation in annotations:
                    class_id, x1, y1, x2, y2 = self.yolo_to_pixel_coords(
                        annotation, image.shape[1], image.shape[0]
                    )
                    
                    # Create rectangle
                    rect = patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1,
                        linewidth=1,
                        edgecolor=self.class_colors.get(class_id, 'green'),
                        facecolor='none'
                    )
                    ax.add_patch(rect)
            
            ax.set_title(f'{image_file.name}', fontsize=10)
            ax.axis('off')
        
        # Hide empty subplots
        for i in range(len(selected_files), len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Random Samples from {split.capitalize()} Split', fontsize=16)
        plt.tight_layout()
        
        # Save visualization
        save_path = Path(output_dir) / f'{split}_samples.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Visualization saved to: {save_path}")
        
        plt.show()
    
    def create_dataset_overview(self, output_dir='visualizations'):
        """
        Create an overview of the dataset with statistics and sample visualizations
        
        Args:
            output_dir (str): Directory to save the overview
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Collect dataset statistics
        stats = {}
        splits = ['train', 'val', 'test']
        
        for split in splits:
            images_dir = self.data_dir / 'images' / split / 'images'
            labels_dir = self.data_dir / 'labels' / split / 'labels'
            
            if images_dir.exists() and labels_dir.exists():
                # Count files
                image_files = list(images_dir.glob('*'))
                label_files = list(labels_dir.glob('*.txt'))
                
                # Count annotations
                total_annotations = 0
                class_counts = {0: 0, 1: 0}
                
                for label_file in label_files:
                    annotations = self.load_yolo_annotations(str(label_file))
                    total_annotations += len(annotations)
                    
                    for annotation in annotations:
                        class_id = annotation[0]
                        class_counts[class_id] = class_counts.get(class_id, 0) + 1
                
                stats[split] = {
                    'images': len(image_files),
                    'labels': len(label_files),
                    'annotations': total_annotations,
                    'class_counts': class_counts
                }
        
        # Create overview visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Star Cluster Dataset Overview', fontsize=16, fontweight='bold')
        
        # 1. Dataset split distribution
        ax1 = axes[0, 0]
        if stats:
            splits = list(stats.keys())
            image_counts = [stats[split]['images'] for split in splits]
            colors = ['#ff9999', '#66b3ff', '#99ff99']
            
            bars = ax1.bar(splits, image_counts, color=colors)
            ax1.set_title('Dataset Split Distribution')
            ax1.set_ylabel('Number of Images')
            
            # Add value labels on bars
            for bar, count in zip(bars, image_counts):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        str(count), ha='center', va='bottom', fontweight='bold')
        
        # 2. Class distribution
        ax2 = axes[0, 1]
        if stats:
            total_class_counts = {0: 0, 1: 0}
            for split_stats in stats.values():
                for class_id, count in split_stats['class_counts'].items():
                    total_class_counts[class_id] = total_class_counts.get(class_id, 0) + count
            
            class_names = [self.class_names.get(class_id, f'Class {class_id}') 
                          for class_id in total_class_counts.keys()]
            class_values = list(total_class_counts.values())
            colors = ['red', 'blue']
            
            bars = ax2.bar(class_names, class_values, color=colors)
            ax2.set_title('Class Distribution')
            ax2.set_ylabel('Number of Annotations')
            
            # Add value labels on bars
            for bar, count in zip(bars, class_values):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        str(count), ha='center', va='bottom', fontweight='bold')
        
        # 3. Annotations per image
        ax3 = axes[1, 0]
        if stats:
            annotations_per_image = []
            for split_stats in stats.values():
                if split_stats['images'] > 0:
                    avg_annotations = split_stats['annotations'] / split_stats['images']
                    annotations_per_image.append(avg_annotations)
            
            if annotations_per_image:
                ax3.bar(splits, annotations_per_image, color=['orange', 'purple', 'brown'])
                ax3.set_title('Average Annotations per Image')
                ax3.set_ylabel('Average Annotations')
        
        # 4. Dataset statistics table
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        if stats:
            # Create table data
            table_data = []
            headers = ['Split', 'Images', 'Labels', 'Annotations', 'Star Clusters', 'Background']
            
            for split, split_stats in stats.items():
                row = [
                    split.capitalize(),
                    split_stats['images'],
                    split_stats['labels'],
                    split_stats['annotations'],
                    split_stats['class_counts'].get(0, 0),
                    split_stats['class_counts'].get(1, 0)
                ]
                table_data.append(row)
            
            # Create table
            table = ax4.table(cellText=table_data, colLabels=headers, 
                            cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)
            ax4.set_title('Dataset Statistics')
        
        plt.tight_layout()
        
        # Save overview
        overview_path = Path(output_dir) / 'dataset_overview.png'
        plt.savefig(overview_path, dpi=300, bbox_inches='tight')
        logger.info(f"Dataset overview saved to: {overview_path}")
        
        plt.show()
        
        # Save statistics to JSON
        stats_path = Path(output_dir) / 'dataset_statistics.json'
        import json
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Dataset statistics saved to: {stats_path}")

def main():
    parser = argparse.ArgumentParser(description='Visualize Star Cluster Dataset Samples')
    parser.add_argument('--data', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to visualize')
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of random samples to visualize')
    parser.add_argument('--output', type=str, default='visualizations',
                       help='Output directory for visualizations')
    parser.add_argument('--overview', action='store_true',
                       help='Create dataset overview')
    parser.add_argument('--single', type=str,
                       help='Visualize a single image (provide image path)')
    
    args = parser.parse_args()
    
    # Check if data directory exists
    if not os.path.exists(args.data):
        logger.error(f"Data directory not found: {args.data}")
        sys.exit(1)
    
    try:
        # Initialize visualizer
        visualizer = StarClusterVisualizer(args.data)
        
        if args.single:
            # Visualize single image
            image_path = args.single
            label_path = image_path.replace('images', 'labels').replace('.jpg', '.txt').replace('.png', '.txt')
            
            visualizer.visualize_sample(
                image_path=image_path,
                label_path=label_path if os.path.exists(label_path) else None,
                save_path=Path(args.output) / f"{Path(image_path).stem}_visualization.png"
            )
            
        elif args.overview:
            # Create dataset overview
            visualizer.create_dataset_overview(args.output)
            
        else:
            # Visualize random samples
            visualizer.visualize_random_samples(
                split=args.split,
                num_samples=args.samples,
                output_dir=args.output
            )
        
        logger.info("Visualization completed successfully!")
        
    except Exception as e:
        logger.error(f"Visualization failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
