#!/usr/bin/env python3
"""
Star Cluster Segmentation Training Script
Uses YOLOv8 for instance segmentation of star clusters in astronomical images
"""

import os
import sys
import yaml
import argparse
import tempfile
from pathlib import Path
from ultralytics import YOLO
import torch
import logging

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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


def materialize_dataset_yaml(config, original_path):
    """
    Ultralytics resolves relative `path` against ~/datasets, not the project.
    Rewrite `path` to absolute (relative to project root) and write a temp
    YAML that we hand to YOLO instead of the original config.
    """
    resolved = dict(config)
    raw_path = Path(config.get('path', './data'))
    if not raw_path.is_absolute():
        raw_path = (PROJECT_ROOT / raw_path).resolve()
    resolved['path'] = str(raw_path)

    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.yaml', delete=False,
        prefix=f"{Path(original_path).stem}_resolved_"
    )
    yaml.safe_dump(resolved, tmp)
    tmp.close()
    return tmp.name

def setup_environment():
    """Setup training environment and check dependencies"""
    logger.info("Setting up training environment...")

    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version: {torch.version.cuda}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        logger.info("Apple MPS backend available — YOLO will use it when device=''")
    else:
        logger.warning("No GPU detected — falling back to CPU (training will be slow)")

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

    # Resolve dataset paths to absolute and write a temp YAML for YOLO
    resolved_data_path = materialize_dataset_yaml(config, config_path)
    logger.info(f"Resolved dataset config: {resolved_data_path}")

    # Training parameters
    train_params = {
        'data': resolved_data_path,
        'epochs': config.get('epochs', 50),
        'batch': config.get('batch_size', 16),
        'imgsz': config.get('imgsz', 640),
        'device': config.get('device', ''),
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
        'val': config.get('run_validation', True),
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
        
        # Print training results. Ultralytics suffixes metric keys with the
        # head type — `(B)` for box, `(M)` for mask — so a plain `metrics/mAP50`
        # lookup misses. Match by suffix-insensitive prefix instead.
        metrics = getattr(results, 'results_dict', {}) or {}

        def _find_metric(name):
            for key, value in metrics.items():
                if key == f"metrics/{name}" or key.startswith(f"metrics/{name}("):
                    return value
            return None

        def _fmt(value):
            return f"{value:.4f}" if isinstance(value, (int, float)) else "N/A"

        logger.info("Training Results:")
        logger.info(f"  mAP50: {_fmt(_find_metric('mAP50'))}")
        logger.info(f"  mAP50-95: {_fmt(_find_metric('mAP50-95'))}")
        logger.info(f"  Precision: {_fmt(_find_metric('precision'))}")
        logger.info(f"  Recall: {_fmt(_find_metric('recall'))}")
        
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
