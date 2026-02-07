#!/usr/bin/env python3
"""
Calculate metrics from prediction results and ground truth
Works around mask validation issues by using prediction JSON files
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_yolo_label(label_path):
    """Load YOLO format label file"""
    annotations = []
    if not label_path.exists():
        return annotations
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                # YOLO format: class_id x_center y_center width height (normalized)
                bbox = [float(x) for x in parts[1:5]]
                annotations.append({
                    'class_id': class_id,
                    'bbox': bbox
                })
    return annotations

def bbox_iou(box1, box2):
    """Calculate IoU between two bounding boxes in YOLO format (normalized)"""
    # Convert YOLO format to xyxy
    def yolo_to_xyxy(box):
        x_center, y_center, width, height = box
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        return [x1, y1, x2, y2]
    
    box1_xyxy = yolo_to_xyxy(box1)
    box2_xyxy = yolo_to_xyxy(box2)
    
    # Calculate intersection
    x1 = max(box1_xyxy[0], box2_xyxy[0])
    y1 = max(box1_xyxy[1], box2_xyxy[1])
    x2 = min(box1_xyxy[2], box2_xyxy[2])
    y2 = min(box1_xyxy[3], box2_xyxy[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1_xyxy[2] - box1_xyxy[0]) * (box1_xyxy[3] - box1_xyxy[1])
    area2 = (box2_xyxy[2] - box2_xyxy[0]) * (box2_xyxy[3] - box2_xyxy[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def calculate_metrics(predictions_dir, labels_dir, conf_threshold=0.25, iou_threshold=0.3):
    """Calculate precision, recall, F1, and mAP from predictions"""
    
    tp = 0  # True positives
    fp = 0  # False positives
    fn = 0  # False negatives
    
    total_images = 0
    total_ground_truth = 0
    total_predictions = 0
    
    # For mAP calculation
    all_precisions = []
    all_recalls = []
    
    prediction_files = list(Path(predictions_dir).glob("*_predictions.json"))
    logger.info(f"Found {len(prediction_files)} prediction files")
    
    for pred_file in prediction_files:
        # Get corresponding image name
        image_name = pred_file.stem.replace("_predictions", "")
        label_path = Path(labels_dir) / f"{image_name}.txt"
        
        if not label_path.exists():
            continue
        
        # Load ground truth
        gt_annotations = load_yolo_label(label_path)
        total_images += 1
        total_ground_truth += len(gt_annotations)
        
        # Load predictions
        with open(pred_file, 'r') as f:
            pred_data = json.load(f)
        
        detections = pred_data.get('detections', [])
        # Filter by confidence
        detections = [d for d in detections if d.get('confidence', 0) >= conf_threshold]
        total_predictions += len(detections)
        
        # Convert predictions to YOLO format (normalized)
        image_shape = pred_data.get('image_shape', [640, 640])
        # image_shape is (height, width) from YOLO
        img_height, img_width = image_shape[0], image_shape[1]
        
        # Match predictions to ground truth
        gt_matched = [False] * len(gt_annotations)
        
        # Sort detections by confidence (highest first) for better matching
        detections_sorted = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
        
        for det in detections_sorted:
            bbox = det['bbox']  # [x1, y1, x2, y2] in pixels
            # Convert to YOLO format (normalized)
            x1, y1, x2, y2 = bbox
            
            # Ensure coordinates are within image bounds
            x1 = max(0, min(x1, img_width))
            y1 = max(0, min(y1, img_height))
            x2 = max(0, min(x2, img_width))
            y2 = max(0, min(y2, img_height))
            
            if x2 <= x1 or y2 <= y1:
                continue  # Skip invalid bboxes
            
            width_norm = (x2 - x1) / img_width
            height_norm = (y2 - y1) / img_height
            x_center_norm = (x1 + x2) / (2 * img_width)
            y_center_norm = (y1 + y2) / (2 * img_height)
            
            pred_bbox = [x_center_norm, y_center_norm, width_norm, height_norm]
            pred_class = det.get('class_id', 0)
            
            # Only match star_cluster class (class 0)
            if pred_class != 0:
                continue
            
            # Find best matching ground truth
            best_iou = 0
            best_idx = -1
            
            for idx, gt in enumerate(gt_annotations):
                if gt_matched[idx]:
                    continue
                if gt['class_id'] != pred_class:
                    continue
                
                iou = bbox_iou(pred_bbox, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            
            if best_iou >= iou_threshold:
                tp += 1
                gt_matched[best_idx] = True
            else:
                fp += 1
        
        # Count false negatives
        fn += sum(1 for matched in gt_matched if not matched)
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Simple accuracy (percentage of correct predictions)
    accuracy = tp / total_predictions if total_predictions > 0 else 0.0
    
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'accuracy': accuracy,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'total_images': total_images,
        'total_ground_truth': total_ground_truth,
        'total_predictions': total_predictions
    }
    
    return metrics

def plot_metrics(metrics, output_dir):
    """Create visualization plots"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Metrics bar chart
    fig, ax = plt.subplots(figsize=(12, 8))
    
    metric_names = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
    metric_values = [
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score'],
        metrics['accuracy']
    ]
    
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']
    bars = ax.bar(metric_names, metric_values, color=colors)
    
    ax.set_title('Model Performance Metrics', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "metrics_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Metrics plot saved to: {output_dir}/metrics_summary.png")

def main():
    predictions_dir = "predictions"
    labels_dir = "data/labels/test"
    output_dir = "evaluation_results"
    
    logger.info("Calculating metrics from predictions...")
    logger.info(f"Predictions directory: {predictions_dir}")
    logger.info(f"Labels directory: {labels_dir}")
    
    metrics = calculate_metrics(predictions_dir, labels_dir)
    
    # Print results
    print("\n" + "="*70)
    print("STAR CLUSTER SEGMENTATION - METRICS FROM PREDICTIONS")
    print("="*70)
    print(f"\nTotal Images Processed: {metrics['total_images']}")
    print(f"Total Ground Truth Objects: {metrics['total_ground_truth']}")
    print(f"Total Predictions: {metrics['total_predictions']}")
    print(f"\nTrue Positives: {metrics['tp']}")
    print(f"False Positives: {metrics['fp']}")
    print(f"False Negatives: {metrics['fn']}")
    
    print("\n" + "-"*70)
    print("PERFORMANCE METRICS")
    print("-"*70)
    print(f"{'Precision:':<15} {metrics['precision']:.4f}")
    print(f"{'Recall:':<15} {metrics['recall']:.4f}")
    print(f"{'F1-Score:':<15} {metrics['f1_score']:.4f}")
    print(f"{'Accuracy:':<15} {metrics['accuracy']:.4f}")
    print("="*70 + "\n")
    
    # Save report
    os.makedirs(output_dir, exist_ok=True)
    report = {
        'evaluation_timestamp': datetime.now().isoformat(),
        'metrics': metrics
    }
    
    report_path = Path(output_dir) / "evaluation_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Report saved to: {report_path}")
    
    # Generate plots
    plot_metrics(metrics, output_dir)
    
    logger.info("Metrics calculation completed!")

if __name__ == "__main__":
    main()

