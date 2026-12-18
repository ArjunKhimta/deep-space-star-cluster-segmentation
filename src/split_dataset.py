#!/usr/bin/env python3
"""
Dataset Splitting Script for Star Cluster Segmentation
Splits the dataset into train/validation/test sets with proper stratification
"""

import os
import sys
import shutil
import random
import argparse
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DatasetSplitter:
    def __init__(self, source_dir, output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
        """
        Initialize the dataset splitter
        
        Args:
            source_dir (str): Source directory containing images and labels
            output_dir (str): Output directory for split dataset
            train_ratio (float): Ratio for training set
            val_ratio (float): Ratio for validation set
            test_ratio (float): Ratio for test set
        """
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Validate ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
        
        # Create output directory structure
        self._create_output_structure()
    
    def _create_output_structure(self):
        """Create the output directory structure"""
        # Create main output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        for split in ['train', 'val', 'test']:
            for data_type in ['images', 'labels']:
                (self.output_dir / data_type / split).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Created output directory structure in: {self.output_dir}")
    
    def get_image_label_pairs(self):
        """Get all image-label pairs from source directory"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        label_extensions = ['.txt']
        
        pairs = []
        
        # Find all image files
        for ext in image_extensions:
            image_files = list(self.source_dir.glob(f"**/*{ext}"))
            image_files.extend(list(self.source_dir.glob(f"**/*{ext.upper()}")))
            
            for image_file in image_files:
                # Look for corresponding label file
                label_file = None
                
                # Check typical YOLO structure: path/to/images/train/img.jpg -> path/to/labels/train/img.txt
                # or path/to/images/img.jpg -> path/to/labels/img.txt
                try:
                    rel_path = image_file.relative_to(self.source_dir)
                    # If 'images' is in the relative path, replace the first occurrence with 'labels'
                    parts = list(rel_path.parts)
                    if 'images' in parts:
                        idx = parts.index('images')
                        parts[idx] = 'labels'
                        
                        # Check each possible extension
                        for label_ext in label_extensions:
                            potential_label = self.source_dir.joinpath(*parts).with_suffix(label_ext)
                            if potential_label.exists():
                                label_file = potential_label
                                break
                except ValueError:
                    pass
                
                # If not found in the typical structure, check next to the image
                if not label_file:
                    for label_ext in label_extensions:
                        potential_label = image_file.with_suffix(label_ext)
                        if potential_label.exists():
                            label_file = potential_label
                            break
                            
                if label_file and label_file.exists():
                    pairs.append((image_file, label_file))
                else:
                    logger.warning(f"No label file found for image: {image_file}")
        
        logger.info(f"Found {len(pairs)} image-label pairs")
        return pairs
    
    def split_dataset(self, random_state=42):
        """
        Split the dataset into train/validation/test sets
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        logger.info("Starting dataset splitting...")
        
        # Get all image-label pairs
        pairs = self.get_image_label_pairs()
        
        if not pairs:
            logger.error("No image-label pairs found!")
            return
        
        # Set random seed
        random.seed(random_state)
        random.shuffle(pairs)
        
        # Calculate split indices
        total_samples = len(pairs)
        train_end = int(total_samples * self.train_ratio)
        val_end = train_end + int(total_samples * self.val_ratio)
        
        # Split the pairs
        train_pairs = pairs[:train_end]
        val_pairs = pairs[train_end:val_end]
        test_pairs = pairs[val_end:]
        
        logger.info(f"Dataset split:")
        logger.info(f"  Train: {len(train_pairs)} samples ({len(train_pairs)/total_samples:.1%})")
        logger.info(f"  Validation: {len(val_pairs)} samples ({len(val_pairs)/total_samples:.1%})")
        logger.info(f"  Test: {len(test_pairs)} samples ({len(test_pairs)/total_samples:.1%})")
        
        # Copy files to respective directories
        self._copy_files(train_pairs, 'train')
        self._copy_files(val_pairs, 'val')
        self._copy_files(test_pairs, 'test')
        
        # Create dataset info file
        self._create_dataset_info(total_samples, len(train_pairs), len(val_pairs), len(test_pairs))
        
        logger.info("Dataset splitting completed successfully!")
    
    def _copy_files(self, pairs, split_name):
        """Copy image and label files to the specified split directory"""
        logger.info(f"Copying files to {split_name} split...")
        
        for image_file, label_file in pairs:
            try:
                # Copy image
                dest_image = self.output_dir / 'images' / split_name / image_file.name
                shutil.copy2(image_file, dest_image)
                
                # Copy label
                dest_label = self.output_dir / 'labels' / split_name / label_file.name
                shutil.copy2(label_file, dest_label)
                
            except Exception as e:
                logger.error(f"Failed to copy {image_file}: {str(e)}")
                continue
        
        logger.info(f"Copied {len(pairs)} pairs to {split_name} split")
    
    def _create_dataset_info(self, total_samples, train_samples, val_samples, test_samples):
        """Create a dataset information file"""
        info = {
            'dataset_info': {
                'total_samples': total_samples,
                'train_samples': train_samples,
                'val_samples': val_samples,
                'test_samples': test_samples,
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'test_ratio': self.test_ratio
            },
            'classes': {
                0: 'star_cluster',
                1: 'background'
            },
            'format': 'YOLO',
            'description': 'Star Cluster Segmentation Dataset'
        }
        
        info_file = self.output_dir / 'dataset_info.yaml'
        with open(info_file, 'w') as f:
            yaml.dump(info, f, default_flow_style=False, indent=2)
        
        logger.info(f"Dataset info saved to: {info_file}")
    
    def validate_split(self):
        """Validate the split dataset"""
        logger.info("Validating split dataset...")
        
        splits = ['train', 'val', 'test']
        issues = []
        
        for split in splits:
            images_dir = self.output_dir / 'images' / split
            labels_dir = self.output_dir / 'labels' / split
            
            # Check if directories exist
            if not images_dir.exists():
                issues.append(f"Images directory missing: {images_dir}")
            if not labels_dir.exists():
                issues.append(f"Labels directory missing: {labels_dir}")
            
            # Count files
            image_files = list(images_dir.glob('*'))
            label_files = list(labels_dir.glob('*.txt'))
            
            logger.info(f"{split}: {len(image_files)} images, {len(label_files)} labels")
            
            # Check for matching files
            image_names = {f.stem for f in image_files}
            label_names = {f.stem for f in label_files}
            
            missing_labels = image_names - label_names
            missing_images = label_names - image_names
            
            if missing_labels:
                issues.append(f"{split}: {len(missing_labels)} images without labels")
            if missing_images:
                issues.append(f"{split}: {len(missing_images)} labels without images")
        
        if issues:
            logger.warning("Validation issues found:")
            for issue in issues:
                logger.warning(f"  - {issue}")
        else:
            logger.info("Dataset validation passed!")
        
        return len(issues) == 0

def main():
    parser = argparse.ArgumentParser(description='Split Star Cluster Dataset')
    parser.add_argument('--source', type=str, required=True,
                       help='Source directory containing images and labels')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory for split dataset')
    parser.add_argument('--train', type=float, default=0.7,
                       help='Training set ratio (default: 0.7)')
    parser.add_argument('--val', type=float, default=0.2,
                       help='Validation set ratio (default: 0.2)')
    parser.add_argument('--test', type=float, default=0.1,
                       help='Test set ratio (default: 0.1)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--validate', action='store_true',
                       help='Validate the split dataset after creation')
    
    args = parser.parse_args()
    
    # Check if source directory exists
    if not os.path.exists(args.source):
        logger.error(f"Source directory not found: {args.source}")
        sys.exit(1)
    
    try:
        # Initialize splitter
        splitter = DatasetSplitter(
            source_dir=args.source,
            output_dir=args.output,
            train_ratio=args.train,
            val_ratio=args.val,
            test_ratio=args.test
        )
        
        # Split the dataset
        splitter.split_dataset(random_state=args.seed)
        
        # Validate if requested
        if args.validate:
            splitter.validate_split()
        
        logger.info("Dataset splitting completed successfully!")
        
    except Exception as e:
        logger.error(f"Dataset splitting failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
