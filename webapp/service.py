"""Inference and XAI Service for the Glaucoma Clinical Decision Support Web App."""
import base64
import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

import config
from src.data.dataset import MEAN, STD
from src.models.build import build_model
from src.xai.explain import _cam, _lime, _shap, to_tensor


def _crop_square_roi(img_rgb: np.ndarray, box_xyxy: List[float], scale: float, out_size: int) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = map(float, box_xyxy)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    d = max(x2 - x1, y2 - y1)
    side = max(32, int(round(scale * d)))

    ix1 = int(round(cx - side / 2.0))
    iy1 = int(round(cy - side / 2.0))
    ix2 = ix1 + side
    iy2 = iy1 + side

    pad_left = max(0, -ix1)
    pad_top = max(0, -iy1)
    pad_right = max(0, ix2 - w)
    pad_bottom = max(0, iy2 - h)

    patch = img_rgb[max(0, iy1) : min(h, iy2), max(0, ix1) : min(w, ix2)]
    if pad_left or pad_top or pad_right or pad_bottom:
        patch = cv2.copyMakeBorder(
            patch, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    interp = cv2.INTER_AREA if patch.shape[0] >= out_size else cv2.INTER_LINEAR
    return cv2.resize(patch, (out_size, out_size), interpolation=interp)


def _calibrate_prob(raw_prob: float, raw_thr: float) -> float:
    p_c = min(max(float(raw_prob), 1e-5), 1.0 - 1e-5)
    logit = math.log(p_c / (1.0 - p_c))
    raw_thr_c = min(max(float(raw_thr), 1e-4), 1.0 - 1e-4)
    thr_logit = math.log(raw_thr_c / (1.0 - raw_thr_c))
    return float(torch.sigmoid(torch.tensor(logit - thr_logit)).item())


def _predict_tta_prob(model: torch.nn.Module, x: torch.Tensor) -> float:
    p1 = torch.sigmoid(model(x).squeeze(1)).item()
    p2 = torch.sigmoid(model(torch.flip(x, dims=[-1])).squeeze(1)).item()
    return 0.5 * (p1 + p2)


class GlaucomaAIService:
    def __init__(self):
        self.device = config.get_device()
        self.models: Dict[str, Tuple[torch.nn.Module, dict]] = {}
        self.roi_models: Dict[str, Tuple[torch.nn.Module, dict]] = {}
        self.yolo_detector = None
        self.background_tensors: Optional[List[np.ndarray]] = None
        self._load_models()

    def _load_models(self):
        # Load full-fundus models (preferring EyePACS-augmented ResNet-50)
        full_candidates = {
            "resnet50": ["resnet50_s384_seed42_eyepacs", "resnet50_s384_seed42"],
            "efficientnet_b0": ["efficientnet_b0_s384_seed42"],
        }
        for key, run_list in full_candidates.items():
            for run_name in run_list:
                pt_path = config.OUTPUT_DIR / "runs" / run_name / "best.pt"
                if pt_path.exists():
                    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
                    m = build_model(ck["model"], pretrained=False)
                    m.load_state_dict(ck["state"])
                    m.eval().to(self.device)
                    self.models[key] = (m, ck)
                    print(f"[Service] Loaded full model {key} from {run_name} (val AUC {ck.get('val_auc', 0):.3f})")
                    break

        # Load 2nd-stage ROI-crop models (224x224 optic-disc crops)
        roi_candidates = {
            "resnet50_roi": ["resnet50_s224_seed42_roi_eyepacs"],
            "convnext_tiny_roi": ["convnext_tiny_s224_seed42_roi_eyepacs", "efficientnet_b0_s224_seed42_roi_eyepacs"],
            "swin_tiny_roi": ["swin_tiny_s224_seed42_roi_plus", "swin_tiny_s224_seed42_roi_eyepacs"],
        }
        for key, run_list in roi_candidates.items():
            for run_name in run_list:
                pt_path = config.OUTPUT_DIR / "runs" / run_name / "best.pt"
                if pt_path.exists():
                    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
                    m = build_model(ck["model"], pretrained=False)
                    m.load_state_dict(ck["state"])
                    m.eval().to(self.device)
                    self.roi_models[key] = (m, ck)
                    print(f"[Service] Loaded ROI model {key} from {run_name} (val AUC {ck.get('val_auc', 0):.3f})")
                    break

        # Load YOLOv8s optic-disc & optic-cup detector
        yolo_candidates = [
            config.ROOT / "weights" / "yolov8s_640_pretrained_best.pt",
            config.ROOT / "detection" / "runs" / "detect" / "yolov8s_640_pretrained" / "weights" / "best.pt",
            config.ROOT / "Computer Vision" / "runs" / "detect" / "yolov8s_640_pretrained" / "weights" / "best.pt",
        ]
        yolo_weights = next((p for p in yolo_candidates if p.exists()), yolo_candidates[-1])
        if yolo_weights.exists():
            try:
                from ultralytics import YOLO

                self.yolo_detector = YOLO(str(yolo_weights))
                print(f"[Service] Loaded YOLOv8s detector from {yolo_weights}")
            except Exception as e:
                print(f"[Service] YOLOv8s load skipped ({e}); using heuristic fallback.")

        # Load 12 background training samples for SHAP
        try:
            bg_cache = config.OUTPUT_DIR / "shap_background_12.npy"
            if bg_cache.exists():
                arr_bg = np.load(bg_cache)
                self.background_tensors = [arr_bg[i] for i in range(len(arr_bg))]
                print(f"[Service] Loaded {len(self.background_tensors)} background samples for SHAP from {bg_cache.name}.")
            else:
                df = pd.read_csv(config.SPLITS_CSV)
                from src.data.cache import cache_path

                arr = np.load(cache_path(384, "plain"), mmap_mode="r")
                tr_idx = df.index[df["split"] == "train"].values
                rng = np.random.default_rng(42)
                bg_pick = rng.choice(tr_idx, 12, replace=False)
                self.background_tensors = [np.array(arr[i]) for i in bg_pick]
                print(f"[Service] Loaded {len(self.background_tensors)} background samples for SHAP.")
        except Exception as e:
            print(f"[Service] Note: background caching deferred ({e})")

    def preprocess_image(self, img_bytes: bytes, size: int = 384) -> np.ndarray:
        """Decode image bytes, crop borders and resize to target square size."""
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Суретті оқу мүмкін болмады (формат жарамсыз)")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ys, xs = np.where(gray > 15)
        if len(ys) > 0:
            img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

        h, w = img.shape[:2]
        s = max(h, w)
        canvas = np.zeros((s, s, 3), dtype=np.uint8)
        canvas[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = img
        return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

    def detect_optic_disc_roi(self, img_uint8: np.ndarray, crop_size: int = 224) -> Dict:
        """Locate Optic Disc & Cup via YOLOv8s (fallback: R+G heuristic), extract 2x ROI crop and vCDR."""
        h, w = img_uint8.shape[:2]
        disc_box: Optional[List[int]] = None
        cup_box: Optional[List[int]] = None
        disc_conf = 0.0
        detector_used = "heuristic"

        if self.yolo_detector is not None:
            pil_in = Image.fromarray(img_uint8)
            yolo_dev = "mps" if self.device.type == "mps" else ("cuda" if self.device.type == "cuda" else "cpu")
            for c_thr in (0.15, 0.03):
                res = self.yolo_detector.predict(pil_in, imgsz=640, conf=c_thr, device=yolo_dev, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    cls = res.boxes.cls.detach().cpu().numpy()
                    boxes = res.boxes.xyxy.detach().cpu().numpy()
                    confs = res.boxes.conf.detach().cpu().numpy()
                    dm = cls == 0
                    if dm.any():
                        best_d = int(np.argmax(confs[dm]))
                        db = boxes[dm][best_d]
                        disc_conf = float(confs[dm][best_d])
                        disc_box = [
                            int(max(0, round(db[0]))),
                            int(max(0, round(db[1]))),
                            int(min(w, round(db[2]))),
                            int(min(h, round(db[3]))),
                        ]
                        detector_used = "yolov8s"
                        cm = cls == 1
                        if cm.any():
                            best_c = int(np.argmax(confs[cm]))
                            cb = boxes[cm][best_c]
                            cup_box = [
                                int(max(0, round(cb[0]))),
                                int(max(0, round(cb[1]))),
                                int(min(w, round(cb[2]))),
                                int(min(h, round(cb[3]))),
                            ]
                        break

        if disc_box is None:
            rg_lum = 0.5 * img_uint8[:, :, 0].astype(np.float32) + 0.5 * img_uint8[:, :, 1].astype(np.float32)
            yy, xx = np.ogrid[:h, :w]
            center_mask = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2) <= (0.42 * min(h, w)) ** 2
            smoothed = cv2.GaussianBlur(rg_lum, (0, 0), sigmaX=max(5.0, h * 0.04))
            cy, cx = np.unravel_index(np.argmax(np.where(center_mask, smoothed, -1.0)), smoothed.shape)
            half_box = int(min(h, w) * 0.12)
            disc_box = [int(max(0, cx - half_box)), int(max(0, cy - half_box)), int(min(w, cx + half_box)), int(min(h, cy + half_box))]

        x1, y1, x2, y2 = disc_box
        cx = int(round(0.5 * (x1 + x2)))
        cy = int(round(0.5 * (y1 + y2)))
        roi_crop = _crop_square_roi(img_uint8, disc_box, scale=2.0, out_size=crop_size)

        vcdr: Optional[float] = None
        if cup_box is not None and (y2 - y1) > 0:
            vcdr = round(min(1.0, (cup_box[3] - cup_box[1]) / float(y2 - y1)), 3)

        annotated = img_uint8.copy()
        disc_col = (16, 185, 129) if detector_used == "yolov8s" else (255, 59, 48)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), disc_col, 2)
        if cup_box is not None:
            cv2.rectangle(annotated, (cup_box[0], cup_box[1]), (cup_box[2], cup_box[3]), (0, 229, 255), 2)
        lbl = f"YOLOv8s vCDR={vcdr:.2f}" if vcdr is not None else ("YOLOv8s Disc" if detector_used == "yolov8s" else "Optic Disc ROI")
        cv2.putText(annotated, lbl, (max(4, x1), max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, disc_col, 2, cv2.LINE_AA)

        return {
            "bbox": disc_box,
            "cup_bbox": cup_box,
            "vcdr": vcdr,
            "detector": detector_used,
            "disc_conf": round(disc_conf, 3),
            "center": [cx, cy],
            "roi_crop": roi_crop,
            "roi_shape": roi_crop.shape,
            "roi_base64": self.image_to_base64(roi_crop),
            "annotated_base64": self.image_to_base64(annotated),
        }

    @torch.no_grad()
    def predict(self, img_uint8: np.ndarray, model_name: str = "resnet50") -> Dict:
        if model_name not in self.models:
            model_name = next(iter(self.models.keys()))
        model, ck = self.models[model_name]

        roi_info = self.detect_optic_disc_roi(img_uint8, crop_size=224)

        x_full = to_tensor(img_uint8, self.device)
        raw_prob = _predict_tta_prob(model, x_full)
        raw_thr = float(ck.get("thr", 0.085))
        cal_full = _calibrate_prob(raw_prob, raw_thr)

        ensemble_probs = [cal_full]
        ensemble_members = [f"{model_name}_full_tta"]

        roi_probs = []
        if self.roi_models:
            x_roi = to_tensor(roi_info["roi_crop"], self.device)
            for roi_key, (roi_model, roi_ck) in self.roi_models.items():
                r_raw = _predict_tta_prob(roi_model, x_roi)
                r_cal = _calibrate_prob(r_raw, float(roi_ck.get("thr", 0.095)))
                roi_probs.append(r_cal)
                ensemble_probs.append(r_cal)
                ensemble_members.append(f"{roi_key}_tta")
        else:
            for peer_key, (peer_model, peer_ck) in self.models.items():
                if peer_key != model_name:
                    p_raw = _predict_tta_prob(peer_model, x_full)
                    ensemble_probs.append(_calibrate_prob(p_raw, float(peer_ck.get("thr", 0.085))))
                    ensemble_members.append(f"{peer_key}_full_tta")

        cal_prob = float(np.mean(ensemble_probs))
        cal_thr = 0.50

        is_glaucoma = cal_prob >= cal_thr
        if cal_prob < 0.25:
            risk_level = "Төмен қауіп (Low risk)"
            risk_color = "#10b981"
        elif cal_prob < 0.50:
            risk_level = "Шектік норма (Borderline normal)"
            risk_color = "#f59e0b"
        elif cal_prob < 0.75:
            risk_level = "Орташа қауіп (Suspicious glaucoma)"
            risk_color = "#f97316"
        else:
            risk_level = "Жоғары қауіп (High risk glaucoma)"
            risk_color = "#ef4444"

        confidence = min(99.5, round(50.0 + abs(cal_prob - 0.50) * 100.0, 1))

        return {
            "model_used": model_name,
            "probability": round(cal_prob, 4),
            "probability_percent": round(cal_prob * 100, 1),
            "threshold": cal_thr,
            "raw_probability": round(raw_prob, 4),
            "raw_threshold": round(raw_thr, 4),
            "full_fundus_prob": round(cal_full, 4),
            "roi_prob": round(float(np.mean(roi_probs)), 4) if roi_probs else None,
            "ensemble_members": ensemble_members,
            "detector": roi_info["detector"],
            "vcdr": roi_info["vcdr"],
            "is_glaucoma": is_glaucoma,
            "diagnosis": "ГЛАУКОМА БЕЛГІЛЕРІ БАР" if is_glaucoma else "ҚАЛЫПТЫ (НОРМА)",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": confidence,
            "optic_disc_bbox": roi_info["bbox"],
            "optic_cup_bbox": roi_info["cup_bbox"],
            "optic_disc_roi_base64": roi_info["roi_base64"],
            "optic_disc_annotated_base64": roi_info["annotated_base64"],
        }

    def generate_xai_maps(
        self,
        img_uint8: np.ndarray,
        model_name: str = "resnet50",
        methods: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """Compute heatmaps and return base64 overlay PNGs + stats."""
        from pytorch_grad_cam import GradCAM, GradCAMPlusPlus

        if methods is None:
            methods = ["gradcampp", "gradcam", "lime", "shap"]

        if model_name not in self.models:
            model_name = "resnet50"
        model, ck = self.models[model_name]
        arch = ck["model"]

        results = {}
        cam_idx = -2 if "efficientnet" in arch else -1

        for m in methods:
            try:
                if m == "gradcam":
                    h = _cam(model, arch, img_uint8, GradCAM, idx=cam_idx)
                elif m == "gradcampp":
                    h = _cam(model, arch, img_uint8, GradCAMPlusPlus, idx=cam_idx)
                elif m == "lime":
                    h = _lime(model, img_uint8, num_samples=250)
                elif m == "shap":
                    h = _shap(model, img_uint8, self.background_tensors, nsamples=20)
                else:
                    continue

                results[m] = {
                    "overlay_base64": self._heatmap_to_base64_overlay(img_uint8, h),
                    "heatmap_base64": self._heatmap_to_base64_raw(h),
                    "max_intensity": round(float(h.max()), 3),
                    "mean_intensity": round(float(h.mean()), 3),
                }
            except Exception as e:
                print(f"[Service] Error in XAI method {m}: {e}")
                results[m] = {"error": str(e)}

        return results

    def _heatmap_to_base64_overlay(self, img_uint8: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> str:
        cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
        over = (img_uint8 * (1.0 - alpha) + cmap * alpha).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(over).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _heatmap_to_base64_raw(self, heat: np.ndarray) -> str:
        cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(cmap).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def image_to_base64(self, img_uint8: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(img_uint8).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")


# Global service singleton instance
service = GlaucomaAIService()
