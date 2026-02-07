#!/usr/bin/env python3
"""
Star Cluster Segmentation Training Script
Uses YOLOv8 for instance segmentation of star clusters in astronomical images
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO
import torch
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def setup_environment():
    """Setup training environment and check dependencies"""
    logger.info("Setting up training environment...")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version: {torch.version.cuda}")
    else:
        logger.warning("CUDA not available, using CPU")
    
    # Check if data directory exists
    data_dir = Path("data")
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    # Check dataset structure
    required_dirs = ["images/train", "images/val", "images/test", 
                    "labels/train", "labels/val", "labels/test"]
    for dir_path in required_dirs:
        full_path = data_dir / dir_path
        if not full_path.exists():
            raise FileNotFoundError(f"Required directory not found: {full_path}")
    
    logger.info("Environment setup completed successfully")

def train_model(config_path, resume=False):
    """Train the star cluster segmentation model"""
    logger.info("Starting star cluster segmentation training...")
    
    # Load configuration
    config = load_config(config_path)
    logger.info(f"Loaded configuration from: {config_path}")
    
    # Setup environment
    setup_environment()
    
    # Initialize model
    model_name = config.get('model', 'yolov8n-seg.pt')
    logger.info(f"Initializing model: {model_name}")
    
    model = YOLO(model_name)
    
    # Training parameters
    train_params = {
        'data': config_path,
        'epochs': config.get('epochs', 100),
        'batch': config.get('batch_size', 16),
        'imgsz': config.get('imgsz', 640),
        'device': config.get('device', 'auto'),
        'project': config.get('project', 'star_cluster_segmentation'),
        'name': config.get('name', 'exp'),
        'exist_ok': config.get('exist_ok', False),
        'pretrained': config.get('pretrained', True),
        'optimizer': config.get('optimizer', 'AdamW'),
        'lr0': config.get('lr0', 0.001),
        'lrf': config.get('lrf', 0.01),
        'momentum': config.get('momentum', 0.937),
        'weight_decay': config.get('weight_decay', 0.0005),
        'warmup_epochs': config.get('warmup_epochs', 3.0),
        'warmup_momentum': config.get('warmup_momentum', 0.8),
        'warmup_bias_lr': config.get('warmup_bias_lr', 0.1),
        'box': config.get('box', 7.5),
        'cls': config.get('cls', 0.5),
        'dfl': config.get('dfl', 1.5),
        'pose': config.get('pose', 12.0),
        'kobj': config.get('kobj', 2.0),
        'label_smoothing': config.get('label_smoothing', 0.0),
        'val': config.get('val', True),
        'save_period': config.get('save_period', -1),
        'save_dir': config.get('save_dir', 'runs/segment/train'),
        'verbose': config.get('verbose', True),
        'seed': config.get('seed', 0),
        'deterministic': config.get('deterministic', True),
        'single_cls': config.get('single_cls', False),
        'rect': config.get('rect', False),
        'cos_lr': config.get('cos_lr', False),
        'close_mosaic': config.get('close_mosaic', 10),
        'amp': config.get('amp', True),
        'fraction': config.get('fraction', 1.0),
        'cache': config.get('cache', False),
        'overlap_mask': config.get('overlap_mask', True),
        'mask_ratio': config.get('mask_ratio', 4),
    }
    
    # Data augmentation parameters
    aug_params = {
        'hsv_h': config.get('hsv_h', 0.015),
        'hsv_s': config.get('hsv_s', 0.7),
        'hsv_v': config.get('hsv_v', 0.4),
        'degrees': config.get('degrees', 0.0),
        'translate': config.get('translate', 0.1),
        'scale': config.get('scale', 0.5),
        'shear': config.get('shear', 0.0),
        'perspective': config.get('perspective', 0.0),
        'flipud': config.get('flipud', 0.0),
        'fliplr': config.get('fliplr', 0.5),
        'mosaic': config.get('mosaic', 1.0),
        'mixup': config.get('mixup', 0.0),
        'copy_paste': config.get('copy_paste', 0.0),
    }
    
    # Merge augmentation parameters
    train_params.update(aug_params)
    
    logger.info("Training parameters:")
    for key, value in train_params.items():
        logger.info(f"  {key}: {value}")
    
    # Start training
    try:
        logger.info("Starting model training...")
        results = model.train(**train_params)
        
        logger.info("Training completed successfully!")
        logger.info(f"Best model saved to: {results.save_dir}")
        
        # Print training results
        metrics = results.results_dict
        logger.info("Training Results:")
        logger.info(f"  mAP50: {metrics.get('metrics/mAP50', 'N/A')}")
        logger.info(f"  mAP50-95: {metrics.get('metrics/mAP50-95', 'N/A')}")
        logger.info(f"  Precision: {metrics.get('metrics/precision', 'N/A')}")
        logger.info(f"  Recall: {metrics.get('metrics/recall', 'N/A')}")
        
        return results
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Train Star Cluster Segmentation Model')
    parser.add_argument('--config', type=str, default='configs/deepspace.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', action='store_true',
                       help='Resume training from last checkpoint')
    
    args = parser.parse_args()
    
    # Check if config file exists
    if not os.path.exists(args.config):
        logger.error(f"Configuration file not found: {args.config}")
        sys.exit(1)
    
    try:
        # Train the model
        results = train_model(args.config, args.resume)
        
        logger.info("Training script completed successfully!")
        
    except Exception as e:
        logger.error(f"Training script failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
