## Star Cluster YOLO — Presentation Guide (VS Code)

### 1) Open in VS Code
- File → Open Folder → select `star-cluster-yolo`
- Install the “Python” extension (if prompted)

### 2) Create/Select Python venv
- Open Terminal (Ctrl+`)
- Create and activate venv (first time only):
  - macOS/Linux:
    - `python3 -m venv venv`
    - `source venv/bin/activate`
- Install deps:
  - `pip install -r requirements.txt`
- VS Code: Cmd+Shift+P → “Python: Select Interpreter” → pick `./venv/bin/python`

### 3) Verify dataset layout
- Images: `data/images/{train,val,test}`
- Labels: `data/labels/{train,val,test}`
- YAML: `configs/deepspace.yaml` should contain:
  - `train: images/train`
  - `val: images/val`
  - `test: images/test`
  - `train_labels: labels/train`
  - `val_labels: labels/val`
  - `test_labels: labels/test`

### 4) Generate visuals (live demo)
- Dataset overview:
  - `python src/visualize_samples.py --data data --overview --output visualizations`
  - Open: `visualizations/dataset_overview.png`
- Random train samples (grid):
  - `python src/visualize_samples.py --data data --split train --samples 9 --output visualizations`
  - Open: `visualizations/train_samples.png`

### 5) Evaluation plots (detection baseline)
- Run (uses COCO-pretrained detection model to populate curves):
  - `python src/evaluate.py --model yolov8n.pt --data configs/deepspace.yaml --output evaluation_results`
- Open Ultralytics outputs:
  - Curves: `runs/detect/val/BoxPR_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `BoxF1_curve.png`
  - Confusion matrices: `runs/detect/val/confusion_matrix.png`, `confusion_matrix_normalized.png`
  - Batches: `runs/detect/val/val_batch*_labels.jpg`, `val_batch*_pred.jpg`

### 6) Slides talking points (quick)
- Goal: detect/segment star clusters; built on YOLOv8
- Dataset: Augmented DeepSpace YOLO; YOLO-format labels
- Visuals: show dataset overview and sample grid
- Metrics: explain PR/Precision/Recall/F1 and confusion matrix
- Note: detection curves are from a generic model; training on your data improves numbers

### 7) Optional: start training (if time permits)
- Detection training (faster to demo improvements): update `configs/deepspace.yaml` model to `yolov8n.pt` and run `python src/train.py --config configs/deepspace.yaml`
- Then re-run evaluation (Step 5)

### 8) Troubleshooting (1-liners)
- Interpreter missing: Cmd+Shift+P → “Python: Select Interpreter” → venv
- Ultralytics not found: `pip install -r requirements.txt`
- Empty plots: ensure labels exist under `data/labels/val` and YAML paths match



