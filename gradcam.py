import cv2
import numpy as np
import torch

class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.layer = target_layer or model.layer4[-1]
        self.acts = self.grads = None
        self.layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o.detach()))
        self.layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0].detach()))

    def __call__(self, x, class_idx):
        """x: (1,3,H,W) tensor. Returns heatmap in [0,1] sized HxW."""
        self.model.zero_grad()
        out = self.model(x)
        out[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1))[0].cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

def overlay(rgb_uint8, cam, alpha=0.4):
    """rgb_uint8: HxWx3 uint8 image matching cam size."""
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_uint8, 1 - alpha, heat, alpha, 0)
