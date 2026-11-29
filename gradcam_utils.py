"""
Real Grad-CAM for the YOLOv8 classification model.

This replaces the earlier placeholder "attention heatmap" (a synthetic Gaussian
blob seeded by the filename) with a genuine class-activation map computed from
the model's own gradients, as asked for in Phase 1, step 6 of the guide.

How it works
------------
1. Pick a mid-level backbone block (`model.model[6]`, a 16x16 feature map at
   256px input). The conv inside the `Classify` head is a poor target: it sits
   right under global pooling + a linear layer, so ReLU often zeros the map.
2. Hook it to capture both its activations A and the gradients dY/dA that flow
   back when we backprop the score of the predicted class.
3. Grad-CAM weight for channel k is the spatial mean of its gradient; the map is
   ReLU(sum_k w_k * A_k), upsampled to the image and percentile-normalised
   (with an abs() fallback if ReLU zeros everything).

Public API
----------
    cam = GradCAM(yolo_model)                 # yolo_model is an ultralytics YOLO
    overlay, heat, label, conf = cam.run(pil_image)
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:                                    # match whatever normalisation this
    from ultralytics.data.augment import DEFAULT_MEAN, DEFAULT_STD
except Exception:                        # ultralytics version actually trains with
    DEFAULT_MEAN, DEFAULT_STD = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

_MEAN = torch.tensor(DEFAULT_MEAN).view(1, 3, 1, 1)
_STD  = torch.tensor(DEFAULT_STD).view(1, 3, 1, 1)


def _find_target_layer(torch_model: torch.nn.Module,
                       layer_index: int | None) -> torch.nn.Module:
    """
    Pick the feature map Grad-CAM hooks.

    The conv *inside* the Classify head is a poor target: it sits directly on
    top of global pooling + a linear layer, so the class weights are frequently
    negative where activations are positive and ReLU zeros the whole map.  We
    instead hook a backbone block.

    For YOLOv8-cls the backbone stages produce, at 256px input:
        layer 4  -> 32x32   (fine, less semantic)
        layer 6  -> 16x16   (good balance — default)
        layer 8  ->  8x8    (most semantic, very coarse)
    """
    seq = getattr(torch_model, "model", None)
    if seq is not None and len(seq) >= 2:
        idx = layer_index if layer_index is not None else min(6, len(seq) - 2)
        idx = max(0, min(idx, len(seq) - 2))
        return seq[idx]
    # Fallbacks for non-standard graphs.
    for module in torch_model.modules():
        if type(module).__name__ == "Classify" and hasattr(module, "conv"):
            return module.conv
    last_conv = None
    for module in torch_model.modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No convolutional layer found for Grad-CAM.")
    return last_conv


class GradCAM:
    def __init__(self, yolo_model, imgsz: int = 256, layer_index: int | None = None):
        self.yolo = yolo_model
        self.model: torch.nn.Module = yolo_model.model
        self.imgsz = imgsz
        self.device = next(self.model.parameters()).device
        self.names = yolo_model.names  # {idx: class_name}

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        self.target = _find_target_layer(self.model, layer_index)
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self.target.register_forward_hook(self._save_acts)
        self.target.register_full_backward_hook(self._save_grads)

    # ── hooks ──────────────────────────────────────────────────────────────
    def _save_acts(self, _module, _inp, out):
        self._acts = out

    def _save_grads(self, _module, _grad_in, grad_out):
        self._grads = grad_out[0]

    # ── preprocessing ─────────────────────────────────────────────────────
    def _preprocess(self, pil_img) -> torch.Tensor:
        rgb = np.array(pil_img.convert("RGB"))
        resized = cv2.resize(rgb, (self.imgsz, self.imgsz),
                             interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        t = (t - _MEAN) / _STD
        return t.to(self.device)

    # ── main entry ────────────────────────────────────────────────────────
    def run(self, pil_img, class_idx: int | None = None):
        """
        Returns
        -------
        overlay : uint8 HxWx3 RGB  — heatmap blended onto the original image
        heat    : float32 HxW in [0,1]
        label   : str   — predicted class name
        conf    : float — softmax probability of that class
        """
        x = self._preprocess(pil_img).requires_grad_(True)

        self.model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(True):
            out = self.model(x)
            # YOLOv8-cls eval forward returns (softmax_probs, logits); training
            # mode returns just logits. Normalise to a logits tensor.
            if isinstance(out, (tuple, list)):
                probs, logits = out[0], out[-1]
            else:
                logits = out
                probs = logits.softmax(dim=1)
            idx = int(probs.argmax(dim=1)) if class_idx is None else int(class_idx)
            conf = float(probs[0, idx].detach())
            logits[0, idx].backward()

        acts = self._acts.detach()[0]                  # (C, h, w)
        grads = self._grads.detach()[0]                # (C, h, w)
        weights = grads.mean(dim=(1, 2))               # (C,)
        weighted = (weights[:, None, None] * acts).sum(dim=0)     # (h, w)
        cam = F.relu(weighted)
        if float(cam.max()) <= 0:                       # ReLU killed everything
            cam = weighted.abs()                        # HiResCAM-style fallback

        cam = cam.cpu().numpy().astype(np.float32)
        # clip the top 1% so a couple of hot pixels don't wash out the map
        hi = np.percentile(cam, 99) if cam.max() > 0 else 0.0
        lo = cam.min()
        if hi > lo:
            cam = np.clip((cam - lo) / (hi - lo), 0, 1)
        else:
            cam = np.zeros_like(cam)

        w0, h0 = pil_img.size
        heat = cv2.resize(cam, (w0, h0), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(heat, 0, 1)
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=max(w0, h0) / 120)

        base = np.array(pil_img.convert("RGB"))
        cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(base, 0.55, cmap, 0.45, 0)

        return overlay, heat, str(self.names[idx]), conf


if __name__ == "__main__":
    # quick smoke test
    import json
    from pathlib import Path
    from PIL import Image
    from ultralytics import YOLO

    cfg = json.loads(Path("model_path.json").read_text())
    cam = GradCAM(YOLO(cfg["model_path"]), imgsz=int(cfg.get("imgsz", 256)))
    sample = next(Path("./dataset/test").rglob("*.png"))
    ov, hm, lb, cf = cam.run(Image.open(sample))
    Path("./demo_results").mkdir(exist_ok=True)
    cv2.imwrite("./demo_results/gradcam_smoke.png", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    print(f"{sample.name}: {lb} ({cf:.1%})  -> demo_results/gradcam_smoke.png")
