#!/usr/bin/env python3
"""
Star Cluster Segmentation Prediction Script
Uses trained YOLOv8 model to predict star clusters in astronomical images
"""

import os
import sys
import cv2
import numpy as np
import argparse
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import logging
import json
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StarClusterPredictor:
    def __init__(self, model_path, conf_threshold=0.25, iou_threshold=0.45):
        """
        Initialize the star cluster predictor
        
        Args:
            model_path (str): Path to the trained YOLOv8 model
            conf_threshold (float): Confidence threshold for predictions
            iou_threshold (float): IoU threshold for NMS
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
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
    
    def predict_single_image(self, image_path, save_results=True, output_dir="predictions"):
        """
        Predict star clusters in a single image
        
        Args:
            image_path (str): Path to the input image
            save_results (bool): Whether to save prediction results
            output_dir (str): Directory to save results
            
        Returns:
            dict: Prediction results
        """
        logger.info(f"Predicting on image: {image_path}")
        
        # Create output directory if it doesn't exist
        if save_results:
            os.makedirs(output_dir, exist_ok=True)
        
        # Load and predict
        try:
            # Run prediction
            results = self.model.predict(
                source=image_path,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                save=save_results,
                project=output_dir,
                name=f"pred_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                exist_ok=True
            )
            
            # Process results
            result = results[0]  # Get first result
            predictions = self._process_results(result, image_path)
            
            if save_results:
                self._save_detailed_results(predictions, image_path, output_dir)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Prediction failed for {image_path}: {str(e)}")
            raise
    
    def predict_batch(self, image_dir, output_dir="predictions"):
        """
        Predict star clusters in a batch of images
        
        Args:
            image_dir (str): Directory containing images
            output_dir (str): Directory to save results
            
        Returns:
            list: List of prediction results
        """
        logger.info(f"Predicting on batch of images from: {image_dir}")
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(image_dir).glob(f"*{ext}"))
            image_files.extend(Path(image_dir).glob(f"*{ext.upper()}"))
        
        if not image_files:
            logger.warning(f"No image files found in {image_dir}")
            return []
        
        logger.info(f"Found {len(image_files)} images to process")
        
        # Process each image
        all_results = []
        for image_file in image_files:
            try:
                result = self.predict_single_image(
                    str(image_file), 
                    save_results=True, 
                    output_dir=output_dir
                )
                all_results.append(result)
                logger.info(f"Processed: {image_file.name}")
            except Exception as e:
                logger.error(f"Failed to process {image_file}: {str(e)}")
                continue
        
        return all_results
    
    def _process_results(self, result, image_path):
        """Process YOLO results into a structured format"""
        predictions = {
            'image_path': image_path,
            'image_shape': result.orig_shape,
            'detections': []
        }
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
            
            for i in range(len(boxes)):
                detection = {
                    'bbox': boxes[i].tolist(),  # [x1, y1, x2, y2]
                    'confidence': float(confidences[i]),
                    'class_id': int(class_ids[i]),
                    'class_name': 'star_cluster' if class_ids[i] == 0 else 'background'
                }
                predictions['detections'].append(detection)
        
        # Add segmentation masks if available
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            for i, detection in enumerate(predictions['detections']):
                if i < len(masks):
                    detection['mask'] = masks[i].tolist()
        
        return predictions
    
    def _save_detailed_results(self, predictions, image_path, output_dir):
        """Save detailed prediction results to JSON"""
        # Create filename for JSON results
        image_name = Path(image_path).stem
        json_path = Path(output_dir) / f"{image_name}_predictions.json"
        
        # Save predictions to JSON
        with open(json_path, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        logger.info(f"Detailed results saved to: {json_path}")
    
    def visualize_predictions(self, image_path, predictions, save_path=None):
        """
        Visualize predictions on the image
        
        Args:
            image_path (str): Path to the original image
            predictions (dict): Prediction results
            save_path (str): Path to save visualization
        """
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        
        # Draw predictions
        for detection in predictions['detections']:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Create rectangle
            rect = patches.Rectangle(
                (bbox[0], bbox[1]), 
                bbox[2] - bbox[0], 
                bbox[3] - bbox[1],
                linewidth=2, 
                edgecolor='red' if class_name == 'star_cluster' else 'blue',
                facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add text label
            ax.text(
                bbox[0], bbox[1] - 10,
                f'{class_name}: {confidence:.2f}',
                color='white',
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='red' if class_name == 'star_cluster' else 'blue')
            )
        
        ax.set_title(f'Star Cluster Predictions - {Path(image_path).name}')
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to: {save_path}")
        
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Predict Star Clusters in Astronomical Images')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained YOLOv8 model (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to image or directory of images')
    parser.add_argument('--output', type=str, default='predictions',
                       help='Output directory for results')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU threshold for NMS')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization of predictions')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        logger.error(f"Model file not found: {args.model}")
        sys.exit(1)
    
    # Check if source exists
    if not os.path.exists(args.source):
        logger.error(f"Source not found: {args.source}")
        sys.exit(1)
    
    try:
        # Initialize predictor
        predictor = StarClusterPredictor(
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
        
        # Run predictions
        if os.path.isfile(args.source):
            # Single image
            predictions = predictor.predict_single_image(
                args.source, 
                save_results=True, 
                output_dir=args.output
            )
            
            if args.visualize:
                predictor.visualize_predictions(args.source, predictions)
                
        else:
            # Directory of images
            predictions = predictor.predict_batch(args.source, args.output)
            logger.info(f"Processed {len(predictions)} images")
        
        logger.info("Prediction completed successfully!")
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
