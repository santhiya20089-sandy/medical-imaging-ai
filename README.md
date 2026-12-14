# AI Medical Imaging Diagnostic Assistant

Chest X-ray (and MRI) analysis pipeline: multi-label abnormality detection, Grad-CAM explainability, segmentation, structured report generation, and a FastAPI service with audit logging.

> **Disclaimer:** Research/educational prototype. Not a medical device. Not for clinical use without validation and regulatory approval.

## Features
- Multi-label classification (ResNet50, transfer learning, 14 pathologies)
- Grad-CAM heatmaps
- Mask R-CNN segmentation + Dice metric
- Structured report generation + BLEU-4 evaluation
- FastAPI endpoint, HIPAA-minded audit log (no raw PHI)
- DICOM support via pydicom

## Files
| File | Purpose |
|---|---|
| `config.py` | Labels and hyperparameters |
| `dataset.py` | PNG/JPG/DICOM dataset loader |
| `train_classifier.py` | Train ResNet50 multi-label model |
| `gradcam.py` | Grad-CAM explainability |
| `segmentation.py` | Mask R-CNN inference + Dice score |
| `train_segmentation.py` | Fine-tune Mask R-CNN on image/mask pairs |
| `train_report_model.py` | Train image-to-report encoder-decoder (LSTM) |
| `report_generator.py` | Report builder + BLEU-4 |
| `app.py` | FastAPI service (also serves the frontend) |
| `frontend.html` | Single-file React upload page |
| `Dockerfile` | Container for AWS EC2 (GPU) |
| `DEPLOYMENT.md` | Step-by-step AWS setup (S3, Lambda, EC2) |
| `lambda_preprocess.py` | Lambda: DICOM to de-identified PNG |
| `lambda.Dockerfile` | Container image for the Lambda |
| `ec2_setup.sh` | Server setup script for GPU EC2 |

## Quick start
```bash
pip install -r requirements.txt
# CSV columns: image_path, then one 0/1 column per label in config.py
python train_classifier.py --csv data/train.csv --val_csv data/val.csv --epochs 10
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000/` for the upload page, or POST an image to `/predict`.

## Datasets
- NIH ChestX-ray14 (labels, no reports)
- MIMIC-CXR (reports; credentialed access)
- Open-I (small, with reports)
- Kaggle Brain Tumor MRI

## Targets and realistic expectations
- Classification: mean AUC ~0.80-0.85 on ChestX-ray14
- Segmentation Dice: ~85-90% is realistic (95% is rarely reached)
- Report BLEU-4: ~0.41 is a stretch goal; also track clinical metrics (CheXbert F1)

## Roadmap
- [x] ResNet50 multi-label + Grad-CAM
- [x] Segmentation scaffolding
- [x] Template report + API
- [x] Mask R-CNN training script (`train_segmentation.py`)
- [x] Encoder-decoder report model baseline (`train_report_model.py`)
- [ ] Upgrade report model (BioWordVec embeddings, attention, or a VLM)
- [x] React frontend (`frontend.html`, served at `/`)
- [x] AWS deployment guide and files (`DEPLOYMENT.md`, `lambda_preprocess.py`, `lambda.Dockerfile`, `ec2_setup.sh`)

## Compliance notes
Encrypt data at rest/in transit, de-identify DICOM tags, keep audit logs, restrict access, sign a BAA with AWS.
