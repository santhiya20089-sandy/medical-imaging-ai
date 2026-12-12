import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def dice_score(pred, target, eps=1e-6):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    inter = (pred & target).sum()
    return (2 * inter + eps) / (pred.sum() + target.sum() + eps)

def build_maskrcnn(num_classes=2):
    """num_classes includes background. Fine-tune on your MRI masks."""
    m = maskrcnn_resnet50_fpn(weights="DEFAULT")
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(
        m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, num_classes)
    return m

@torch.no_grad()
def segment(model, img_tensor, score_thr=0.5):
    """img_tensor: (3,H,W) in [0,1]. Returns union mask (H,W) bool."""
    model.eval()
    out = model([img_tensor])[0]
    keep = out["scores"] > score_thr
    if keep.sum() == 0:
        return np.zeros(img_tensor.shape[1:], bool)
    return (out["masks"][keep, 0] > 0.5).any(0).cpu().numpy()
