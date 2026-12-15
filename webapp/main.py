"""FastAPI Backend for Explainable AI Glaucoma Clinical Decision Support System."""
import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from webapp.service import service

app = FastAPI(
    title="Explainable AI Glaucoma CDS",
    description="Explainable Artificial Intelligence for Clinical Glaucoma Decision Support",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SURVEY_FILE = BASE_DIR / "survey_responses.json"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SurveySubmission(BaseModel):
    doctor_name: Optional[str] = "Anonymous"
    experience_years: Optional[int] = 5
    case_name: str
    gradcam_score: int
    gradcampp_score: int
    lime_score: int
    shap_score: int
    preferred_method: str
    comments: Optional[str] = ""


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/samples")
async def get_samples():
    samples_file = STATIC_DIR / "samples.json"
    if samples_file.exists():
        return json.loads(samples_file.read_text())
    return []


@app.get("/api/models")
async def get_available_models():
    return {
        "models": [
            {
                "id": "resnet50",
                "name": "Grand Ensemble-4: ResNet-50 Full + YOLOv8s ROI (ResNet-50, ConvNeXt-Tiny, Swin-Tiny)",
                "description": "Val AUC 0.945 | Ext (w/o G1020) 0.904 | REFUGE1 0.927 | Auto YOLOv8s vCDR",
                "is_default": True,
            },
            {
                "id": "efficientnet_b0",
                "name": "EfficientNet-B0 + YOLOv8s ROI Multi-Scale (LIME/SHAP)",
                "description": "Full-Fundus AUC 0.889 (REFUGE1) + ROI Ensemble | Superpixel attribution",
                "is_default": False,
            },
        ]
    }


@app.post("/api/predict")
async def predict_fundus(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    model_name: str = Form("resnet50"),
    methods: str = Form("gradcampp,gradcam,lime,shap"),
):
    try:
        # 1. Resolve image bytes
        if file is not None and file.filename:
            img_bytes = await file.read()
            origin_name = file.filename
        elif sample_name:
            sample_path = STATIC_DIR / "samples" / sample_name
            if not sample_path.exists():
                raise HTTPException(status_code=404, detail="Sample image not found")
            img_bytes = sample_path.read_bytes()
            origin_name = sample_name
        else:
            raise HTTPException(status_code=400, detail="Сурет файлы немесе үлгі таңдалмады")

        # 2. Preprocess
        img_384 = service.preprocess_image(img_bytes, size=384)

        # 3. Model inference
        diag = service.predict(img_384, model_name=model_name)

        # 4. Generate XAI heatmaps
        method_list = [m.strip() for m in methods.split(",") if m.strip()]
        xai_maps = service.generate_xai_maps(img_384, model_name=model_name, methods=method_list)

        # 5. Base64 original preprocessed fundus
        original_b64 = service.image_to_base64(img_384)

        return {
            "success": True,
            "filename": origin_name,
            "prediction": diag,
            "image_base64": original_b64,
            "xai_explanations": xai_maps,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Қате: {str(e)}")


@app.post("/api/survey/submit")
async def submit_survey(submission: SurveySubmission):
    responses = []
    if SURVEY_FILE.exists():
        try:
            responses = json.loads(SURVEY_FILE.read_text())
        except Exception:
            responses = []
    responses.append(submission.model_dump() if hasattr(submission, "model_dump") else submission.dict())
    SURVEY_FILE.write_text(json.dumps(responses, indent=2, ensure_ascii=False))
    return {"success": True, "total_evaluations": len(responses)}


@app.get("/api/survey/stats")
async def get_survey_stats():
    if not SURVEY_FILE.exists():
        return {"total_submissions": 0, "averages": {}}
    data = json.loads(SURVEY_FILE.read_text())
    if not data:
        return {"total_submissions": 0, "averages": {}}

    avg_gradcam = sum(d["gradcam_score"] for d in data) / len(data)
    avg_gradcampp = sum(d["gradcampp_score"] for d in data) / len(data)
    avg_lime = sum(d["lime_score"] for d in data) / len(data)
    avg_shap = sum(d["shap_score"] for d in data) / len(data)

    from collections import Counter
    prefs = Counter(d["preferred_method"] for d in data)

    return {
        "total_submissions": len(data),
        "averages": {
            "Grad-CAM": round(avg_gradcam, 2),
            "Grad-CAM++": round(avg_gradcampp, 2),
            "LIME": round(avg_lime, 2),
            "SHAP": round(avg_shap, 2),
        },
        "preferences": dict(prefs),
    }
