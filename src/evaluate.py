#!/usr/bin/env python3
"""
Star Cluster Segmentation Evaluation Script
Evaluates the performance of trained YOLOv8 models on test data
"""

import os
import sys
import json
import numpy as np
import argparse
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score
import pandas as pd
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StarClusterEvaluator:
    def __init__(self, model_path, test_data_path):
        """
        Initialize the star cluster evaluator
        
        Args:
            model_path (str): Path to the trained YOLOv8 model
            test_data_path (str): Path to test data configuration
        """
        self.model_path = model_path
        self.test_data_path = test_data_path
        self.model = None
        self.results = None
        self.load_model()
    
    def load_model(self):
        """Load the trained YOLOv8 model"""
        try:
            logger.info(f"Loading model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def evaluate_model(self, conf_threshold=0.001, iou_threshold=0.6):
        """
        Evaluate the model on test data
        
        Args:
            conf_threshold (float): Confidence threshold for evaluation
            iou_threshold (float): IoU threshold for evaluation
            
        Returns:
            dict: Evaluation results
        """
        logger.info("Starting model evaluation...")
        
        try:
            # Run validation
            self.results = self.model.val(
                data=self.test_data_path,
                conf=conf_threshold,
                iou=iou_threshold,
                save_json=True,
                save_hybrid=True,
                plots=True
            )
            
            logger.info("Evaluation completed successfully!")
            return self.results
            
        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            raise
    
    def generate_evaluation_report(self, output_dir="evaluation_results"):
        """
        Generate comprehensive evaluation report
        
        Args:
            output_dir (str): Directory to save evaluation results
        """
        if self.results is None:
            logger.error("No evaluation results available. Run evaluate_model() first.")
            return
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get metrics
        metrics = self.results.results_dict
        
        # Create comprehensive report
        report = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'test_data_path': self.test_data_path,
            'metrics': {
                'mAP50': metrics.get('metrics/mAP50', 'N/A'),
                'mAP50-95': metrics.get('metrics/mAP50-95', 'N/A'),
                'precision': metrics.get('metrics/precision', 'N/A'),
                'recall': metrics.get('metrics/recall', 'N/A'),
                'f1_score': metrics.get('metrics/f1', 'N/A'),
                'box_loss': metrics.get('train/box_loss', 'N/A'),
                'cls_loss': metrics.get('train/cls_loss', 'N/A'),
                'dfl_loss': metrics.get('train/dfl_loss', 'N/A'),
                'pose_loss': metrics.get('train/pose_loss', 'N/A'),
            },
            'class_metrics': self._extract_class_metrics(metrics),
            'confusion_matrix': self._extract_confusion_matrix(metrics)
        }
        
        # Save report
        report_path = Path(output_dir) / "evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Evaluation report saved to: {report_path}")
        
        # Generate visualizations
        self._generate_evaluation_plots(output_dir)
        
        return report
    
    def _extract_class_metrics(self, metrics):
        """Extract per-class metrics"""
        class_metrics = {}
        
        # Extract class-specific metrics if available
        for key, value in metrics.items():
            if 'class' in key.lower() and isinstance(value, (int, float)):
                class_metrics[key] = value
        
        return class_metrics
    
    def _extract_confusion_matrix(self, metrics):
        """Extract confusion matrix if available"""
        # This would need to be implemented based on the specific format
        # of confusion matrix data in the results
        return {}
    
    def _generate_evaluation_plots(self, output_dir):
        """Generate evaluation plots and visualizations"""
        if self.results is None:
            return
        
        metrics = self.results.results_dict
        
        # Create plots directory
        plots_dir = Path(output_dir) / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # 1. Training curves
        self._plot_training_curves(metrics, plots_dir)
        
        # 2. Precision-Recall curve
        self._plot_precision_recall_curve(plots_dir)
        
        # 3. Confusion matrix heatmap
        self._plot_confusion_matrix(plots_dir)
        
        # 4. Metrics summary
        self._plot_metrics_summary(metrics, plots_dir)
    
    def _plot_training_curves(self, metrics, plots_dir):
        """Plot training loss curves"""
        # Extract training metrics
        train_metrics = {k: v for k, v in metrics.items() if k.startswith('train/')}
        val_metrics = {k: v for k, v in metrics.items() if k.startswith('val/')}
        
        if not train_metrics:
            return
        
        # Create training curves plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Curves', fontsize=16)
        
        # Loss curves
        loss_types = ['box_loss', 'cls_loss', 'dfl_loss']
        for i, loss_type in enumerate(loss_types):
            if f'train/{loss_type}' in train_metrics:
                ax = axes[i//2, i%2]
                ax.plot(train_metrics[f'train/{loss_type}'], label='Train', color='blue')
                if f'val/{loss_type}' in val_metrics:
                    ax.plot(val_metrics[f'val/{loss_type}'], label='Validation', color='red')
                ax.set_title(f'{loss_type.replace("_", " ").title()}')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Loss')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / "training_curves.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_precision_recall_curve(self, plots_dir):
        """Plot precision-recall curve"""
        # This would need to be implemented based on available data
        # For now, create a placeholder
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_title('Precision-Recall Curve')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.grid(True, alpha=0.3)
        plt.savefig(plots_dir / "precision_recall_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrix(self, plots_dir):
        """Plot confusion matrix heatmap"""
        # This would need to be implemented based on available data
        # For now, create a placeholder
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_title('Confusion Matrix')
        plt.savefig(plots_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_metrics_summary(self, metrics, plots_dir):
        """Plot metrics summary"""
        # Extract key metrics
        key_metrics = {
            'mAP50': metrics.get('metrics/mAP50', 0),
            'mAP50-95': metrics.get('metrics/mAP50-95', 0),
            'Precision': metrics.get('metrics/precision', 0),
            'Recall': metrics.get('metrics/recall', 0),
            'F1-Score': metrics.get('metrics/f1', 0)
        }
        
        # Filter out None values
        key_metrics = {k: v for k, v in key_metrics.items() if v is not None and v != 'N/A'}
        
        if not key_metrics:
            return
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(key_metrics.keys(), key_metrics.values(), color='skyblue')
        ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12)
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, key_metrics.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(plots_dir / "metrics_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def print_summary(self):
        """Print evaluation summary to console"""
        if self.results is None:
            logger.error("No evaluation results available.")
            return
        
        metrics = self.results.results_dict
        
        print("\n" + "="*60)
        print("STAR CLUSTER SEGMENTATION EVALUATION SUMMARY")
        print("="*60)
        
        print(f"\nModel: {self.model_path}")
        print(f"Test Data: {self.test_data_path}")
        print(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\n" + "-"*40)
        print("PERFORMANCE METRICS")
        print("-"*40)
        
        key_metrics = [
            ('mAP50', 'metrics/mAP50'),
            ('mAP50-95', 'metrics/mAP50-95'),
            ('Precision', 'metrics/precision'),
            ('Recall', 'metrics/recall'),
            ('F1-Score', 'metrics/f1')
        ]
        
        for metric_name, metric_key in key_metrics:
            value = metrics.get(metric_key, 'N/A')
            if value != 'N/A':
                print(f"{metric_name:12}: {value:.4f}")
            else:
                print(f"{metric_name:12}: {value}")
        
        print("\n" + "-"*40)
        print("TRAINING METRICS")
        print("-"*40)
        
        train_metrics = [
            ('Box Loss', 'train/box_loss'),
            ('Class Loss', 'train/cls_loss'),
            ('DFL Loss', 'train/dfl_loss'),
            ('Pose Loss', 'train/pose_loss')
        ]
        
        for metric_name, metric_key in train_metrics:
            value = metrics.get(metric_key, 'N/A')
            if value != 'N/A':
                print(f"{metric_name:12}: {value:.4f}")
            else:
                print(f"{metric_name:12}: {value}")
        
        print("\n" + "="*60)

def main():
    parser = argparse.ArgumentParser(description='Evaluate Star Cluster Segmentation Model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained YOLOv8 model (.pt file)')
    parser.add_argument('--data', type=str, required=True,
                       help='Path to data configuration file')
    parser.add_argument('--output', type=str, default='evaluation_results',
                       help='Output directory for evaluation results')
    parser.add_argument('--conf', type=float, default=0.001,
                       help='Confidence threshold for evaluation')
    parser.add_argument('--iou', type=float, default=0.6,
                       help='IoU threshold for evaluation')
    
    args = parser.parse_args()
    
    # Check if data config exists
    if not os.path.exists(args.data):
        logger.error(f"Data configuration file not found: {args.data}")
        sys.exit(1)
    
    try:
        # Initialize evaluator
        evaluator = StarClusterEvaluator(
            model_path=args.model,
            test_data_path=args.data
        )
        
        # Run evaluation
        results = evaluator.evaluate_model(
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
        
        # Generate report
        report = evaluator.generate_evaluation_report(args.output)
        
        # Print summary
        evaluator.print_summary()
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
