"""Unified XAI interface: explain(model, image, method) -> heatmap in [0, 1].

Convention: the heatmap shows evidence FOR glaucoma (positive class), has shape
(H, W) equal to the input image and is min-max normalised to [0, 1].
Methods: gradcam, gradcampp, lime, shap
"""
import numpy as np
import torch

import config
from src.data.dataset import MEAN, STD
from src.models.build import build_model

METHODS = ["gradcam", "gradcampp", "lime", "shap"]


def load_run(run: str, device=None):
    """Load a trained checkpoint. Returns (model, checkpoint_dict)."""
    ck = torch.load(config.OUTPUT_DIR / "runs" / run / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(ck["model"], pretrained=False)
    model.load_state_dict(ck["state"])
    model.eval().to(device or config.get_device())
    return model, ck


def target_layer(model, arch: str, idx: int = -1):
    """idx selects an earlier (higher-resolution) block; -1 = last (default)."""
    if arch.startswith("resnet"):
        layers = [model.layer1, model.layer2, model.layer3, model.layer4]
        return layers[idx][-1]
    if arch.startswith("efficientnet"):
        return model.blocks[idx]
    if arch.startswith("convnext"):
        return model.stages[-1].blocks[-1]
    raise ValueError(arch)


def to_tensor(img_uint8: np.ndarray, device) -> torch.Tensor:
    x = img_uint8.astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)


def _norm(h: np.ndarray) -> np.ndarray:
    h = np.nan_to_num(h.astype(np.float32))
    h = h - h.min()
    return h / (h.max() + 1e-8)


@torch.no_grad()
def predict_prob(model, img_uint8: np.ndarray) -> float:
    dev = next(model.parameters()).device
    return float(torch.sigmoid(model(to_tensor(img_uint8, dev))).item())


def _cam(model, arch, img, cls, idx=-1):
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    dev = next(model.parameters()).device
    cam = cls(model=model, target_layers=[target_layer(model, arch, idx)])
    out = cam(input_tensor=to_tensor(img, dev), targets=[ClassifierOutputTarget(0)])[0]
    return _norm(out)


def _lime(model, img, num_samples=300, seed=0):
    from lime import lime_image
    from skimage.segmentation import slic
    dev = next(model.parameters()).device

    def predict_fn(batch):  # batch: N,H,W,3 uint8/float
        xs = np.stack([(b.astype(np.float32) / 255.0 - np.array(MEAN, np.float32))
                       / np.array(STD, np.float32) for b in batch])
        x = torch.from_numpy(xs.transpose(0, 3, 1, 2)).to(dev)
        with torch.no_grad():
            p = torch.sigmoid(model(x).squeeze(1)).cpu().numpy()
        return np.stack([1 - p, p], axis=1)

    seg_fn = lambda im: slic(im, n_segments=80, compactness=10, start_label=0)
    exp = lime_image.LimeImageExplainer(random_state=seed).explain_instance(
        img, predict_fn, labels=(1,), top_labels=None, hide_color=0,
        num_samples=num_samples, batch_size=32, segmentation_fn=seg_fn,
        random_seed=seed)
    segs = exp.segments
    weights = dict(exp.local_exp[1])
    h = np.zeros(segs.shape, np.float32)
    for s, w in weights.items():
        h[segs == s] = w
    return _norm(np.clip(h, 0, None))


_SHAP_CACHE = {}


def _shap(model, img, background=None, nsamples=24):
    """GradientExplainer on model's device (MPS/CUDA/CPU)."""
    import cv2
    import shap
    dev = next(model.parameters()).device
    key = (id(model), str(dev))
    if key not in _SHAP_CACHE:
        if background is None:
            raise ValueError("background images required for first shap call")
        bg = torch.cat([to_tensor(b, dev) for b in background])
        _SHAP_CACHE[key] = shap.GradientExplainer(model, bg)
    expl = _SHAP_CACHE[key]
    sv = expl.shap_values(to_tensor(img, dev), nsamples=nsamples)
    sv = np.asarray(sv[0] if isinstance(sv, list) else sv)
    if sv.ndim == 5:
        sv = sv.squeeze(0).squeeze(-1)
    elif sv.size == 3 * img.shape[0] * img.shape[1]:
        sv = sv.reshape(3, *img.shape[:2])
    else:
        sv = sv.squeeze()
    if sv.ndim == 3 and sv.shape[0] != 3:
        sv = sv.transpose(2, 0, 1)
    pos = np.clip(sv.sum(0), 0, None).astype(np.float32)
    sigma = max(2.0, 0.015 * pos.shape[0])
    return _norm(cv2.GaussianBlur(pos, (0, 0), sigma))



def explain(model, arch: str, img_uint8: np.ndarray, method: str, background=None,
            cam_layer: int = -1):
    """Return heatmap (H, W) in [0, 1] for one RGB uint8 image."""
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    if method == "gradcam":
        return _cam(model, arch, img_uint8, GradCAM, cam_layer)
    if method == "gradcampp":
        return _cam(model, arch, img_uint8, GradCAMPlusPlus, cam_layer)
    if method == "lime":
        return _lime(model, img_uint8)
    if method == "shap":
        return _shap(model, img_uint8, background)
    raise ValueError(method)
