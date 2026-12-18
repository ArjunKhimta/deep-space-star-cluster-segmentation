import sys
import os
from pathlib import Path

# This makes Python find your src/ folder when running from backend/
# It adds the project root (one level up from backend/) to the path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import cv2
import numpy as np
import json
import tempfile
import io
from datetime import datetime

# Load .env file if it exists
load_dotenv(ROOT / ".env")

# Import your existing classes from src/
from src.predict import StarClusterPredictor

app = FastAPI(
    title="Star Cluster Segmentation API",
    description="YOLOv8 segmentation of star clusters in astronomical images",
    version="1.0.0"
)

# CORS — comma-separated origins via env, sensible localhost defaults
CORS_ORIGINS = [
    o.strip() for o in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:3000"
    ).split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Detections", "X-Detection-Count"],
)

# ── Model config ──────────────────────────────────────────────────────────────
# Reads MODEL_PATH from .env, falls back to your best trained model
# Change this default to whichever weights folder performed best for you
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    str(ROOT / "star_cluster_segmentation" / "exp7" / "weights" / "best.pt")
)
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.01"))
IOU_THRESHOLD  = float(os.getenv("IOU_THRESHOLD",  "0.45"))

# Load model once at startup — NOT on every request
predictor: StarClusterPredictor = None

@app.on_event("startup")
def load_model():
    global predictor
    if not Path(MODEL_PATH).exists():
        raise RuntimeError(f"Model not found at: {MODEL_PATH}")
    predictor = StarClusterPredictor(
        model_path=MODEL_PATH,
        conf_threshold=CONF_THRESHOLD,
        iou_threshold=IOU_THRESHOLD
    )

# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}

# ── Single image prediction ───────────────────────────────────────────────────
@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float | None = Query(None, ge=0.0, le=1.0, description="Override confidence threshold"),
    iou:  float | None = Query(None, ge=0.0, le=1.0, description="Override IoU NMS threshold"),
):
    """
    Accepts a single image upload.
    Returns:
      - annotated_image: PNG with mask overlay (as file download)
      - detections: JSON array in response header X-Detections
    """
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Uploaded file must be an image")

    # Save upload to a temp file — YOLO needs a file path, not bytes
    suffix = Path(file.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # Run YOLO prediction with save=False so it doesn't write to disk
        results = predictor.model.predict(
            source=tmp_path,
            conf=conf if conf is not None else predictor.conf_threshold,
            iou=iou  if iou  is not None else predictor.iou_threshold,
            save=False,
            verbose=False
        )
        result = results[0]

        # Read the original image
        orig_img = cv2.imread(tmp_path)
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        overlay  = orig_img.copy()

        detections = []

        # Draw segmentation masks if the model is a *-seg variant.
        # Detection models return masks=None — we silently skip and just draw boxes.
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()  # shape: (N, H, W)
            h, w  = orig_img.shape[:2]

            for i, mask in enumerate(masks):
                # Resize mask to original image size
                mask_resized = cv2.resize(
                    mask, (w, h), interpolation=cv2.INTER_NEAREST
                )
                # Apply a semi-transparent red/green colour over the detected cluster
                color = (0, 255, 100)  # green tint for star clusters
                overlay[mask_resized > 0.5] = (
                    overlay[mask_resized > 0.5] * 0.4 + np.array(color) * 0.6
                ).astype(np.uint8)

        # Draw bounding boxes on top of masks
        if result.boxes is not None:
            boxes       = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids   = result.boxes.cls.cpu().numpy()

            for i in range(len(boxes)):
                x1, y1, x2, y2 = map(int, boxes[i])
                conf     = float(confidences[i])
                cls_id   = int(class_ids[i])
                cls_name = "star_cluster" if cls_id == 0 else "background"

                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 50, 50), 2)
                cv2.putText(
                    overlay,
                    f"{cls_name} {conf:.2f}",
                    (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                )

                detections.append({
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": round(conf, 4),
                    "class_id":   cls_id,
                    "class_name": cls_name
                })

        # Encode annotated image as PNG bytes to send in HTTP response
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode(".png", overlay_bgr)
        if not success:
            raise HTTPException(500, "Failed to encode result image")

        img_bytes = io.BytesIO(buffer.tobytes())

        return StreamingResponse(
            img_bytes,
            media_type="image/png",
            headers={
                # Send detection data as a JSON string in response header
                # Frontend reads this to show the detections table
                "X-Detections":      json.dumps(detections),
                "X-Detection-Count": str(len(detections)),
            }
        )

    finally:
        # Always clean up the temp file
        os.unlink(tmp_path)


# ── Metrics endpoint ──────────────────────────────────────────────────────────
@app.get("/metrics")
def get_metrics():
    """
    Returns the last saved evaluation report.
    Run evaluate_improved.py first to generate this file.
    Path: evaluation_results/evaluation_report.json
    """
    report_path = ROOT / "evaluation_results" / "evaluation_report.json"

    if not report_path.exists():
        # Return empty metrics rather than a 404 so the frontend
        # can show a helpful "run evaluation first" message
        return JSONResponse({
            "available": False,
            "message": "No evaluation report found. Run evaluate_improved.py first.",
            "metrics": {}
        })

    with open(report_path) as f:
        report = json.load(f)

    return JSONResponse({"available": True, **report})


# ── Model info ────────────────────────────────────────────────────────────────
@app.get("/models")
def list_models():
    """
    Returns all available trained model variants in your project.
    Useful for the frontend model selector.
    """
    base = ROOT / "star_cluster_segmentation"
    models = []

    for exp_dir in sorted(base.iterdir()):
        weights_path = exp_dir / "weights" / "best.pt"
        args_path    = exp_dir / "args.yaml"
        if weights_path.exists():
            models.append({
                "name":   exp_dir.name,
                "path":   str(weights_path),
                "active": str(weights_path) == MODEL_PATH
            })

    return {"models": models, "current": MODEL_PATH}