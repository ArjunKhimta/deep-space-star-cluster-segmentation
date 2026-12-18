#!/usr/bin/env python3
"""
Run script for Star Cluster Segmentation Project
Provides easy access to common project commands
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"Running: {description}")
    print(f"Command: {command}")
    print("-" * 50)
    
    try:
        result = subprocess.run(command, shell=True, check=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n✗ {description} interrupted by user")
        return False

def main():
    parser = argparse.ArgumentParser(description='Star Cluster Segmentation Project Runner')
    parser.add_argument('command', choices=[
        'setup', 'train', 'predict', 'evaluate', 'visualize', 'split'
    ], help='Command to run')
    
    # Add command-specific arguments
    parser.add_argument('--config', type=str, default='configs/deepspace.yaml',
                       help='Configuration file path')
    parser.add_argument('--model', type=str,
                       help='Model file path for prediction/evaluation')
    parser.add_argument('--source', type=str,
                       help='Source image or directory for prediction')
    parser.add_argument('--data', type=str, default='data',
                       help='Data directory path')
    parser.add_argument('--output', type=str, default='outputs',
                       help='Output directory path')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of samples to visualize')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'val', 'test'],
                       help='Dataset split for visualization')
    
    args = parser.parse_args()
    
    # Check if virtual environment is activated
    if not os.environ.get('VIRTUAL_ENV'):
        print("Warning: Virtual environment not detected. Please activate it first:")
        print("  source venv/bin/activate  # On Unix/Linux/macOS")
        print("  venv\\Scripts\\activate     # On Windows")
        print()
    
    python_cmd = sys.executable
    
    # Execute the requested command
    if args.command == 'setup':
        print("Setting up the project...")
        success = run_command(f"{python_cmd} scripts/setup_project.py", "Project setup")
        
    elif args.command == 'train':
        print("Starting training...")
        cmd = f"{python_cmd} src/train.py --config {args.config}"
        success = run_command(cmd, "Model training")
        
    elif args.command == 'predict':
        if not args.model:
            print("Error: --model argument is required for prediction")
            sys.exit(1)
        if not args.source:
            print("Error: --source argument is required for prediction")
            sys.exit(1)
        
        print("Running prediction...")
        cmd = f"{python_cmd} src/predict.py --model {args.model} --source {args.source} --output {args.output}"
        success = run_command(cmd, "Prediction")
        
    elif args.command == 'evaluate':
        if not args.model:
            print("Error: --model argument is required for evaluation")
            sys.exit(1)
        
        print("Running evaluation...")
        cmd = f"{python_cmd} src/evaluate.py --model {args.model} --data {args.config} --output {args.output}"
        success = run_command(cmd, "Evaluation")
        
    elif args.command == 'visualize':
        print("Creating visualizations...")
        cmd = f"{python_cmd} src/visualize_samples.py --data {args.data} --split {args.split} --samples {args.samples} --output {args.output}"
        success = run_command(cmd, "Visualization")
        
    elif args.command == 'split':
        print("Splitting dataset...")
        cmd = f"{python_cmd} src/split_dataset.py --source {args.data} --output {args.output} --validate"
        success = run_command(cmd, "Dataset splitting")
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main() 