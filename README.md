<div align="center">

# 🌌 Deep-Space Star Cluster Detection

**A YOLOv8 pipeline and web app that finds star clusters and other deep-sky objects in telescope images, with dataset tooling, training tuned for an 8 GB Apple silicon Mac, a FastAPI backend, and a React frontend.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Ultralytics YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quickstart: Web App](#quickstart-web-app)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Training](#training)
- [Results](#results)
- [Command-Line Tools](#command-line-tools)
- [API Reference](#api-reference)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

Modern sky surveys and smart telescopes produce far more images than astronomers can inspect by hand. This project trains a **YOLOv8 detector** to localise star clusters automatically, and serves it through a web app:

1. Upload a telescope image.
2. Choose a confidence threshold.
3. Get the image back with every detected cluster boxed and scored, plus a downloadable JSON of the detections.

The dataset's labels are bounding boxes, so the model is trained as a **single-class detector** (`star_cluster`). Turning the boxes into pixel masks for true segmentation is on the [roadmap](#roadmap).

## Features

- 🔭 **YOLOv8 training**: one YAML config holds every hyperparameter and augmentation, and dataset paths resolve from the project root
- 🍎 **Apple silicon support**: trains on MPS, with batch size and epochs tuned so a run fits in 8 GB of unified memory
- 🌐 **Web app**: React + Vite + Tailwind frontend with upload, results and metrics pages
- ⚡ **FastAPI backend**: prediction with per-request confidence and IoU thresholds, an annotated PNG response, and detections in JSON
- 🐳 **One-command deployment**: Docker Compose runs both services, with nginx proxying `/api` to the backend
- 📊 **Evaluation suite**: Ultralytics validation, plus an independent IoU-matching evaluator for precision, recall and F1
- 🗂️ **Dataset tooling**: a reproducible train/val/test splitter, a statistics dashboard and annotated sample grids

## Quickstart: Web App

You need Docker and a trained weights file. Train one first (see [Training](#training)), or point `MODEL_PATH` at your own weights.

```bash
git clone https://github.com/ArjunKhimta/deep-space-star-cluster-segmentation.git
cd deep-space-star-cluster-segmentation
docker compose up --build
```

- Frontend: <http://localhost:5173>
- Backend API: <http://localhost:8000> (interactive docs at `/docs`)

The backend loads `star_cluster_segmentation/exp7/weights/best.pt` by default and mounts the `star_cluster_segmentation/` and `evaluation_results/` folders read-only. To use other weights, copy `backend/.env.example` to `backend/.env` and set `MODEL_PATH`.

<details>
<summary><b>Running without Docker</b></summary>

```bash
# Backend (from the repository root)
pip install -r backend/requirements.txt
uvicorn backend.main:app --port 8000

# Frontend (in a second terminal)
cd frontend
npm ci
npm run dev
```

</details>

## Project Structure

```
deep-space-star-cluster-segmentation/
├── backend/
│   ├── main.py                  # FastAPI app: /health, /predict, /metrics, /models
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example             # MODEL_PATH, thresholds, CORS origins
│
├── frontend/                    # React 19 + Vite + Tailwind
│   ├── src/pages/               # UploadPage, ResultsPage, MetricsPage
│   ├── src/api/client.js        # Calls the backend through /api
│   ├── nginx.conf               # Serves the build, proxies /api to the backend
│   └── Dockerfile
│
├── src/
│   ├── train.py                 # YOLOv8 training driven by the YAML config
│   ├── predict.py               # StarClusterPredictor: single image or batch -> annotated images + JSON
│   ├── evaluate.py              # Ultralytics validation, JSON report, PR curve, confusion matrix
│   ├── evaluate_improved.py     # Detection-mode evaluation (writes the report the web app shows)
│   ├── calculate_metrics_from_predictions.py  # IoU-matching precision/recall/F1 from saved predictions
│   ├── split_dataset.py         # Reproducible train/val/test split with validation
│   └── visualize_samples.py     # Dataset dashboard and annotated sample grids
│
├── configs/
│   └── deepspace.yaml           # The single training config: dataset, model, hyperparameters, augmentation
│
├── scripts/
│   ├── train_with_progress.py   # Runs training with a tqdm progress bar
│   ├── setup_project.py         # Creates a venv, installs dependencies, prepares data/
│   └── view_graphs.py           # Shows the evaluation plots side by side
│
├── results/                     # Committed reference outputs
│   ├── dataset/                 # Dataset statistics and label distribution plots
│   └── baseline-detection/      # The 2-epoch baseline run: settings, metrics CSV, curves
│
├── docs/presentation-guide.md   # Step-by-step live-demo script
├── run.py                       # One-command runner: setup | split | visualize | train | predict | evaluate
├── docker-compose.yml
├── requirements.txt
└── LICENSE
```

Folders created at runtime and kept out of git: `data/`, `outputs/`, `star_cluster_segmentation/` (training runs), `predictions/`, `evaluation_results/`, `visualizations/`.

## Dataset

The project uses **[Augmented-DeepSpaceYolo](https://github.com/Leo-Thomas/Augmented-DeepSpaceYolo)**, an augmented version of DeepSpaceYoloDataset. It contains 608×608 smart-telescope images with YOLO-format box labels and augmentations covering crop, rotation, brightness, blur and noise. The images are hosted on Google Drive; the link is in the dataset's README.

| Split | Images | Annotations |
|---|---:|---:|
| Train | 7,486 | 9,196 |
| Val | 469 | 624 |
| Test | 466 | 599 |
| **Total** | **8,421** | **10,419** |

Arrange the data like this:

```
data/
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

To split an unsplit folder (labels may sit next to the images or in a parallel `labels/` tree):

```bash
python src/split_dataset.py --source /path/to/dataset --output data --train 0.7 --val 0.2 --test 0.1 --validate
```

<details>
<summary><b>Dataset overview and label distribution</b></summary>

![Dataset overview](results/dataset/dataset_overview.png)

![Label distribution](results/dataset/label_distribution.jpg)

</details>

## Training

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python src/train.py --config configs/deepspace.yaml
# or, with a progress bar:
python scripts/train_with_progress.py
```

Runs are saved in `star_cluster_segmentation/<run name>/`, with `weights/best.pt`, curves and `results.csv`.

The settings in `configs/deepspace.yaml`:

| Setting | Value | Why |
|---|---|---|
| Model | `yolov8n.pt`, detection, 1 class | The labels are boxes; the nano model fits a laptop |
| Device | `mps` | Apple silicon GPU (`''` for auto, `cpu` to force the CPU) |
| Batch / epochs | 4 / 50 | Batch 8 was killed by macOS memory pressure around epoch 7 on an 8 GB Mac |
| Image size | 640 | |
| Optimiser | AdamW, lr0 0.001, final lr factor 0.01, cosine schedule, 3 warm-up epochs | |
| Augmentation | Mosaic (off for the last 10 epochs), HSV jitter, translate 0.1, scale 0.5, horizontal flip 0.5 | |
| Reproducibility | `seed: 0`, `deterministic: true` | |

## Results

### Baseline: 2-epoch detection run

A short CPU run (YOLOv8n, 2 epochs, batch 16, AdamW lr0 0.001) established the baseline. Its full settings and per-epoch metrics are in [`results/baseline-detection/`](results/baseline-detection).

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 1 | 0.297 | 0.178 | 0.150 | 0.070 |
| 2 | 0.251 | 0.270 | **0.204** | **0.098** |

Every training and validation loss was still falling at epoch 2, so this is a starting point, not a converged model. The full 50-epoch run in `configs/deepspace.yaml` is the next step.

| Training curves | Precision-recall curve |
|---|---|
| ![results](results/baseline-detection/results.png) | ![PR curve](results/baseline-detection/BoxPR_curve.png) |

<details>
<summary><b>Predictions on a validation batch and the confusion matrix</b></summary>

![Validation predictions](results/baseline-detection/val_batch1_pred.jpg)

![Confusion matrix](results/baseline-detection/confusion_matrix.png)

</details>

## Command-Line Tools

Run these from the repository root.

```bash
# Explore the data
python src/visualize_samples.py --data data --overview
python src/visualize_samples.py --data data --split train --samples 9

# Predict on one image or a folder
python src/predict.py --model star_cluster_segmentation/<run>/weights/best.pt --source path/to/image.jpg --output predictions --visualize
python src/predict.py --model star_cluster_segmentation/<run>/weights/best.pt --source data/images/test --output predictions

# Evaluate (the web app's metrics page reads evaluation_results/evaluation_report.json)
python src/evaluate_improved.py --model star_cluster_segmentation/<run>/weights/best.pt --data configs/deepspace.yaml
python src/calculate_metrics_from_predictions.py     # IoU matching on predictions/ vs data/labels/test
python scripts/view_graphs.py

# Or use the runner for any of the above
python run.py train --config configs/deepspace.yaml
```

## API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status and the loaded model path |
| `POST` | `/predict` | Multipart `file` (an image), optional `conf` and `iou` query parameters (0 to 1). Returns the annotated PNG, with the detections as JSON in the `X-Detections` header and their count in `X-Detection-Count` |
| `GET` | `/metrics` | The last evaluation report, or `available: false` if none exists yet |
| `GET` | `/models` | Trained weights found in the project, with the active one marked |

```bash
curl -F "file=@image.jpg" "http://localhost:8000/predict?conf=0.3" -o annotated.png -D headers.txt
```

## Roadmap

- [ ] Complete the 50-epoch MPS training run and publish its metrics
- [ ] Derive pixel masks from the box labels with SAM (`auto_annotate`) and train `yolov8n-seg` for true segmentation
- [ ] Separate classes for star clusters, nebulae and galaxies
- [ ] Larger backbones (`yolov8s`/`m`) trained on a GPU
- [ ] FITS input support for raw survey data

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [Augmented-DeepSpaceYolo](https://github.com/Leo-Thomas/Augmented-DeepSpaceYolo) for the dataset. See [*Deep Sky Object Detection in Astronomical Imagery Using YOLO Models: A Comparative Assessment*](https://link.springer.com/article/10.1007/s00521-025-11223-4) and [*DeepSpaceYoloDataset: Annotated Astronomical Images Captured with Smart Telescopes*](https://www.mdpi.com/2306-5729/9/1/12).

## License

The code in this repository is released under the [MIT License](LICENSE). The Augmented-DeepSpaceYolo dataset is distributed by its authors under its own license (GPL-3.0).

---

<div align="center">

Built by **Arjun Singh Khimta** · [GitHub](https://github.com/ArjunKhimta) · [LinkedIn](https://www.linkedin.com/in/arjunsinghkhimta)

</div>
