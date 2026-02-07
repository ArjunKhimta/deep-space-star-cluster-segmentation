#!/usr/bin/env python3
"""
Improved Star Cluster Evaluation Script
Evaluates model performance and generates comprehensive metrics and visualizations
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
from sklearn.metrics import precision_recall_curve, average_precision_score, f1_score
import pandas as pd
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ImprovedEvaluator:
    def __init__(self, model_path, data_path):
        self.model_path = model_path
        self.data_path = data_path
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
    
    def evaluate_model(self, conf_threshold=0.25, iou_threshold=0.45):
        """
        Evaluate the model using detection mode to avoid mask issues
        """
        logger.info("Starting model evaluation...")
        
        try:
            # Try detection mode first (more stable)
            logger.info("Running evaluation in detection mode...")
            self.results = self.model.val(
                data=self.data_path,
                conf=conf_threshold,
                iou=iou_threshold,
                plots=True,
                save_json=False,  # Avoid JSON issues
                split='val'  # Use validation set
            )
            
            logger.info("Evaluation completed successfully!")
            return self.results
            
        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            # Try with different parameters
            logger.info("Retrying with adjusted parameters...")
            try:
                self.results = self.model.val(
                    data=self.data_path,
                    conf=0.001,
                    iou=0.6,
                    plots=True,
                    split='val'
                )
                return self.results
            except Exception as e2:
                logger.error(f"Second evaluation attempt failed: {str(e2)}")
                raise
    
    def extract_metrics(self):
        """Extract metrics from results"""
        if self.results is None:
            return None
        
        # Try to get box metrics (more reliable than mask)
        try:
            metrics = {
                'precision': getattr(self.results.box, 'mp', 0.0),
                'recall': getattr(self.results.box, 'mr', 0.0),
                'mAP50': getattr(self.results.box, 'map50', 0.0),
                'mAP50_95': getattr(self.results.box, 'map', 0.0),
            }
            
            # Calculate F1 score
            p = metrics['precision']
            r = metrics['recall']
            if p + r > 0:
                metrics['f1_score'] = 2 * (p * r) / (p + r)
            else:
                metrics['f1_score'] = 0.0
            
            return metrics
        except Exception as e:
            logger.warning(f"Could not extract box metrics: {e}")
            # Fallback to results_dict
            try:
                results_dict = self.results.results_dict
                metrics = {
                    'precision': results_dict.get('metrics/precision(B)', 0.0),
                    'recall': results_dict.get('metrics/recall(B)', 0.0),
                    'mAP50': results_dict.get('metrics/mAP50(B)', 0.0),
                    'mAP50_95': results_dict.get('metrics/mAP50-95(B)', 0.0),
                }
                p = metrics['precision']
                r = metrics['recall']
                if p + r > 0:
                    metrics['f1_score'] = 2 * (p * r) / (p + r)
                else:
                    metrics['f1_score'] = 0.0
                return metrics
            except Exception as e2:
                logger.error(f"Could not extract any metrics: {e2}")
                return None
    
    def generate_report(self, output_dir="evaluation_results"):
        """Generate comprehensive evaluation report"""
        os.makedirs(output_dir, exist_ok=True)
        plots_dir = Path(output_dir) / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        metrics = self.extract_metrics()
        
        if metrics is None:
            logger.error("No metrics available to generate report")
            return None
        
        # Create report
        report = {
            'evaluation_timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'data_path': self.data_path,
            'metrics': metrics
        }
        
        # Save report
        report_path = Path(output_dir) / "evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Evaluation report saved to: {report_path}")
        
        # Generate visualizations
        self.plot_metrics(metrics, plots_dir)
        
        return report
    
    def plot_metrics(self, metrics, plots_dir):
        """Create metric visualization plots"""
        # Metrics summary bar chart
        fig, ax = plt.subplots(figsize=(12, 8))
        
        metric_names = ['Precision', 'Recall', 'F1-Score', 'mAP50', 'mAP50-95']
        metric_values = [
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1_score', 0),
            metrics.get('mAP50', 0),
            metrics.get('mAP50_95', 0)
        ]
        
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum']
        bars = ax.bar(metric_names, metric_values, color=colors)
        
        ax.set_title('Model Performance Metrics', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(plots_dir / "metrics_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Metrics plot saved to: {plots_dir / 'metrics_summary.png'}")
    
    def print_summary(self):
        """Print evaluation summary"""
        metrics = self.extract_metrics()
        
        if metrics is None:
            logger.error("No metrics available")
            return
        
        print("\n" + "="*70)
        print("STAR CLUSTER SEGMENTATION - EVALUATION SUMMARY")
        print("="*70)
        print(f"\nModel: {self.model_path}")
        print(f"Data: {self.data_path}")
        print(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\n" + "-"*70)
        print("PERFORMANCE METRICS")
        print("-"*70)
        print(f"{'Precision:':<15} {metrics.get('precision', 0):.4f}")
        print(f"{'Recall:':<15} {metrics.get('recall', 0):.4f}")
        print(f"{'F1-Score:':<15} {metrics.get('f1_score', 0):.4f}")
        print(f"{'mAP50:':<15} {metrics.get('mAP50', 0):.4f}")
        print(f"{'mAP50-95:':<15} {metrics.get('mAP50_95', 0):.4f}")
        print("="*70 + "\n")

def main():
    parser = argparse.ArgumentParser(description='Evaluate Star Cluster Segmentation Model (Improved)')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained YOLOv8 model (.pt file)')
    parser.add_argument('--data', type=str, required=True,
                       help='Path to data configuration file')
    parser.add_argument('--output', type=str, default='evaluation_results',
                       help='Output directory for evaluation results')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold for evaluation')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU threshold for evaluation')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        logger.error(f"Model file not found: {args.model}")
        sys.exit(1)
    
    if not os.path.exists(args.data):
        logger.error(f"Data configuration file not found: {args.data}")
        sys.exit(1)
    
    try:
        evaluator = ImprovedEvaluator(args.model, args.data)
        results = evaluator.evaluate_model(args.conf, args.iou)
        report = evaluator.generate_report(args.output)
        evaluator.print_summary()
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

