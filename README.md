# Star Cluster Segmentation Project

A computer vision and machine learning project for automatically detecting and segmenting star clusters in astronomical images using YOLOv8.

## Quickstart (web app)

```bash
git clone <your-repo-url>
cd star-cluster-yolo
docker compose up --build
```

Open http://localhost:5173, upload a deep-space image, and view the detected star clusters with bounding boxes and confidence scores. Backend API runs at http://localhost:8000.

> First run downloads the base model and builds containers — give it a few minutes. Set `MODEL_PATH` in `backend/.env` to point at your own trained weights (defaults to `star_cluster_segmentation/exp7/weights/best.pt`).

## Project Overview

This project aims to automate the identification and segmentation of star clusters in astronomical images, helping astronomers:

1. **Catalog clusters quickly** from telescope images
2. **Study cluster properties** (size, density, brightness, age distribution)
3. **Assist in large-scale surveys** where manual labeling is impossible

## Features

- **Instance Segmentation**: Uses YOLOv8 for precise star cluster segmentation
- **Multi-class Detection**: Detects star clusters and background regions
- **Comprehensive Evaluation**: Detailed performance metrics and visualizations
- **Easy-to-use Scripts**: Modular scripts for training, prediction, and evaluation
- **Dataset Management**: Tools for dataset splitting and visualization

## Dataset

This project uses the **Augmented DeepSpace YOLO** dataset from: https://github.com/Leo-Thomas/Augmented-DeepSpaceYolo

The dataset contains:
- Astronomical images with star clusters
- YOLO format annotations
- Train/validation/test splits

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)
- Git

### Setup

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd star-cluster-yolo
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download the dataset**:
```bash
# Clone the dataset repository
git clone https://github.com/Leo-Thomas/Augmented-DeepSpaceYolo.git
# Copy or link the data to the data/ directory
```

## Project Structure

```
star-cluster-yolo/
├── configs/
│   └── deepspace.yaml          # Training configuration
├── data/                       # Dataset directory
│   ├── images/
│   │   ├── train/             # Training images
│   │   ├── val/               # Validation images
│   │   └── test/              # Test images
│   └── labels/
│       ├── train/             # Training labels
│       ├── val/               # Validation labels
│       └── test/              # Test labels
├── src/
│   ├── train.py               # Training script
│   ├── predict.py             # Prediction script (also imported by backend)
│   ├── evaluate.py            # Evaluation script
│   ├── split_dataset.py       # Dataset splitting script
│   └── visualize_samples.py   # Visualization script
├── backend/                   # FastAPI inference API
├── frontend/                  # React + Vite web UI
├── docker-compose.yml         # `docker compose up` runs backend + frontend
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Usage

### 1. Dataset Preparation

If your dataset is not already split, use the dataset splitting script:

```bash
python src/split_dataset.py \
    --source /path/to/your/dataset \
    --output data \
    --train 0.7 \
    --val 0.2 \
    --test 0.1 \
    --validate
```

### 2. Dataset Visualization

Explore your dataset with the visualization script:

```bash
# Create dataset overview
python src/visualize_samples.py --data data --overview

# Visualize random samples
python src/visualize_samples.py --data data --split train --samples 10

# Visualize a single image
python src/visualize_samples.py --data data --single data/images/train/sample.jpg
```

### 3. Training

Train the star cluster segmentation model:

```bash
python src/train.py --config configs/deepspace.yaml
```

Training options:
- `--config`: Path to configuration file
- `--resume`: Resume training from last checkpoint

### 4. Evaluation

Evaluate the trained model:

```bash
python src/evaluate.py \
    --model runs/segment/train/exp/weights/best.pt \
    --data configs/deepspace.yaml \
    --output evaluation_results
```

### 5. Prediction

Make predictions on new images:

```bash
# Single image
python src/predict.py \
    --model runs/segment/train/exp/weights/best.pt \
    --source path/to/image.jpg \
    --output predictions \
    --visualize

# Batch of images
python src/predict.py \
    --model runs/segment/train/exp/weights/best.pt \
    --source path/to/images/directory \
    --output predictions
```

## Configuration

The training configuration is in `configs/deepspace.yaml`. Key parameters:

- **Model**: Choose from `yolov8n-seg.pt`, `yolov8s-seg.pt`, `yolov8m-seg.pt`, `yolov8l-seg.pt`, `yolov8x-seg.pt`
- **Training**: Epochs, batch size, learning rate, etc.
- **Data Augmentation**: HSV, rotation, scaling, etc.
- **Classes**: `star_cluster` (class 0) and `background` (class 1)

## Model Performance

The model provides:
- **mAP50**: Mean Average Precision at IoU=0.5
- **mAP50-95**: Mean Average Precision across IoU thresholds
- **Precision**: Precision of detections
- **Recall**: Recall of detections
- **F1-Score**: Harmonic mean of precision and recall

## Output Files

### Training Output
- `runs/segment/train/exp/weights/best.pt`: Best model weights
- `runs/segment/train/exp/weights/last.pt`: Last model weights
- Training logs and metrics

### Prediction Output
- Annotated images with bounding boxes and masks
- JSON files with detailed prediction results
- Visualization plots

### Evaluation Output
- Comprehensive evaluation report (JSON)
- Performance plots and metrics
- Confusion matrix

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size in config
2. **Dataset not found**: Check data directory structure
3. **Missing dependencies**: Install requirements.txt
4. **Poor performance**: Check dataset quality and annotations

### Performance Tips

1. **Use GPU**: Ensure CUDA is properly installed
2. **Data augmentation**: Adjust augmentation parameters in config
3. **Model size**: Use larger models (yolov8l-seg.pt, yolov8x-seg.pt) for better accuracy
4. **Training time**: More epochs generally improve performance

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Ultralytics**: For the YOLOv8 framework
- **Leo Thomas**: For the Augmented DeepSpace YOLO dataset
- **Astronomical community**: For inspiration and use cases

## Citation

If you use this project in your research, please cite:

```bibtex
@software{star_cluster_segmentation,
  title={Star Cluster Segmentation using YOLOv8},
  author={Your Name},
  year={2024},
  url={https://github.com/your-username/star-cluster-yolo}
}
```

## Contact

For questions or support, please open an issue on GitHub or contact the maintainers.