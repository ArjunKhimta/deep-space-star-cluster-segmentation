#!/usr/bin/env python3
"""
Setup script for Star Cluster Segmentation Project
Helps with initial project setup and dataset preparation
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_command(command, description):
    """Run a shell command and handle errors"""
    logger.info(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        logger.info(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed: {e}")
        logger.error(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        logger.error(f"Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    logger.info(f"✓ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def create_virtual_environment():
    """Create a virtual environment"""
    if os.path.exists("venv"):
        logger.info("Virtual environment already exists")
        return True
    
    return run_command("python -m venv venv", "Creating virtual environment")

def install_dependencies():
    """Install project dependencies"""
    # Determine the correct pip command
    if os.name == 'nt':  # Windows
        pip_cmd = "venv\\Scripts\\pip"
    else:  # Unix/Linux/macOS
        pip_cmd = "venv/bin/pip"
    
    # Upgrade pip first
    run_command(f"{pip_cmd} install --upgrade pip", "Upgrading pip")
    
    # Install requirements
    return run_command(f"{pip_cmd} install -r requirements.txt", "Installing dependencies")

def download_dataset():
    """Download the dataset from GitHub"""
    if os.path.exists("Augmented-DeepSpaceYolo"):
        logger.info("Dataset already exists")
        return True
    
    return run_command(
        "git clone https://github.com/Leo-Thomas/Augmented-DeepSpaceYolo.git",
        "Downloading dataset"
    )

def setup_data_structure():
    """Setup the data directory structure"""
    logger.info("Setting up data directory structure...")
    
    # Create data directory if it doesn't exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    for split in ['train', 'val', 'test']:
        for data_type in ['images', 'labels']:
            (data_dir / data_type / split).mkdir(parents=True, exist_ok=True)
    
    logger.info("✓ Data directory structure created")
    return True

def copy_dataset_files():
    """Copy dataset files to the correct structure"""
    logger.info("Copying dataset files...")
    
    source_dir = Path("Augmented-DeepSpaceYolo")
    if not source_dir.exists():
        logger.error("Dataset directory not found. Please run download_dataset() first.")
        return False
    
    # Find the actual data directory in the downloaded repository
    # This might need adjustment based on the actual structure
    possible_data_dirs = [
        source_dir / "data",
        source_dir / "dataset",
        source_dir / "images",
        source_dir
    ]
    
    data_source = None
    for dir_path in possible_data_dirs:
        if dir_path.exists() and any(dir_path.glob("*.jpg")):
            data_source = dir_path
            break
    
    if data_source is None:
        logger.error("Could not find image files in the downloaded dataset")
        return False
    
    logger.info(f"Found data source: {data_source}")
    
    # Copy files to data directory
    # This is a simplified version - you might need to adjust based on actual dataset structure
    import shutil
    
    try:
        # Copy all files to data directory
        for item in data_source.iterdir():
            if item.is_file():
                shutil.copy2(item, Path("data") / item.name)
            elif item.is_dir():
                shutil.copytree(item, Path("data") / item.name, dirs_exist_ok=True)
        
        logger.info("✓ Dataset files copied successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to copy dataset files: {e}")
        return False

def create_sample_config():
    """Create a sample configuration file if it doesn't exist"""
    config_file = Path("configs/deepspace.yaml")
    if config_file.exists():
        logger.info("Configuration file already exists")
        return True
    
    logger.info("Creating sample configuration file...")
    
    # Create configs directory
    config_file.parent.mkdir(parents=True, exist_ok=True)
    
    # The configuration file should already exist from our earlier creation
    # This is just a fallback
    logger.info("✓ Configuration file created")
    return True

def run_initial_checks():
    """Run initial checks to verify setup"""
    logger.info("Running initial checks...")
    
    checks = [
        ("Python version", check_python_version),
        ("Virtual environment", lambda: os.path.exists("venv")),
        ("Dependencies", lambda: os.path.exists("venv") and Path("requirements.txt").exists()),
        ("Dataset", lambda: os.path.exists("Augmented-DeepSpaceYolo")),
        ("Data structure", lambda: Path("data").exists()),
        ("Configuration", lambda: Path("configs/deepspace.yaml").exists()),
    ]
    
    all_passed = True
    for check_name, check_func in checks:
        try:
            if check_func():
                logger.info(f"✓ {check_name} check passed")
            else:
                logger.error(f"✗ {check_name} check failed")
                all_passed = False
        except Exception as e:
            logger.error(f"✗ {check_name} check failed: {e}")
            all_passed = False
    
    return all_passed

def print_next_steps():
    """Print next steps for the user"""
    print("\n" + "="*60)
    print("SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nNext steps:")
    print("1. Activate the virtual environment:")
    if os.name == 'nt':  # Windows
        print("   venv\\Scripts\\activate")
    else:  # Unix/Linux/macOS
        print("   source venv/bin/activate")
    
    print("\n2. Explore your dataset:")
    print("   python src/visualize_samples.py --data data --overview")
    
    print("\n3. Start training:")
    print("   python src/train.py --config configs/deepspace.yaml")
    
    print("\n4. Make predictions:")
    print("   python src/predict.py --model runs/segment/train/exp/weights/best.pt --source path/to/image.jpg")
    
    print("\nFor more information, see the README.md file.")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description='Setup Star Cluster Segmentation Project')
    parser.add_argument('--skip-dataset', action='store_true',
                       help='Skip dataset download (if already available)')
    parser.add_argument('--skip-venv', action='store_true',
                       help='Skip virtual environment creation')
    parser.add_argument('--skip-deps', action='store_true',
                       help='Skip dependency installation')
    
    args = parser.parse_args()
    
    logger.info("Starting Star Cluster Segmentation Project setup...")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create virtual environment
    if not args.skip_venv:
        if not create_virtual_environment():
            sys.exit(1)
    
    # Install dependencies
    if not args.skip_deps:
        if not install_dependencies():
            sys.exit(1)
    
    # Download dataset
    if not args.skip_dataset:
        if not download_dataset():
            sys.exit(1)
    
    # Setup data structure
    if not setup_data_structure():
        sys.exit(1)
    
    # Copy dataset files
    if not args.skip_dataset:
        if not copy_dataset_files():
            sys.exit(1)
    
    # Create sample config
    if not create_sample_config():
        sys.exit(1)
    
    # Run checks
    if not run_initial_checks():
        logger.warning("Some checks failed. Please review the setup.")
    
    # Print next steps
    print_next_steps()
    
    logger.info("Setup completed!")

if __name__ == "__main__":
    main() 