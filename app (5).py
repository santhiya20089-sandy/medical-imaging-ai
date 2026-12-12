import base64, hashlib, io, json, logging, os, time
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from config import LABELS, CHECKPOINT
from dataset import get_transform, load_image
from gradcam import GradCAM, overlay
from report_generator import build_report
from train_classifier import build_model

logging.basicConfig(filename="audit.log", level=logging.INFO, format="%(message)s")
app = FastAPI(title="Medical Imaging Assistant")
# Restrict allow_origins to your real frontend domain in production
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model(pretrained=not os.path.exists(CHECKPOINT)).to(dev)
if os.path.exists(CHECKPOINT):
    model.load_state_dict(torch.load(CHECKPOINT, map_location=dev))
model.eval()
cam_engine = GradCAM(model)

@app.get("/")
def home():
    return FileResponse("frontend.html")

@app.get("/health")
def health():
    return {"status": "ok", "trained_weights": os.path.exists(CHECKPOINT)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    buf = io.BytesIO(raw)
    buf.name = file.filename or "upload"
    img = load_image(buf)
    x = get_transform()(img).unsqueeze(0).to(dev)

    with torch.no_grad():
        probs = torch.sigmoid(model(x))[0].cpu().numpy()
    report = build_report(probs)

    top = int(np.argmax(probs))
    cam = cam_engine(x.clone().requires_grad_(True), top)
    base = np.array(img.resize((x.shape[3], x.shape[2])))
    ok, png = cv2.imencode(".png", cv2.cvtColor(overlay(base, cam), cv2.COLOR_RGB2BGR))
    heatmap = base64.b64encode(png.tobytes()).decode()

    # Audit log: hash only, never raw image or patient identifiers
    logging.info(json.dumps({"ts": time.time(), "sha256": hashlib.sha256(raw).hexdigest(),
                             "top_label": LABELS[top], "endpoint": "/predict"}))
    return {"probabilities": {l: float(p) for l, p in zip(LABELS, probs)},
            "report": report["text"], "heatmap_png_base64": heatmap,
            "heatmap_label": LABELS[top]}
