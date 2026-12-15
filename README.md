# gloukama-yolo-roi — YOLOv8s Optic Disc & Cup Localization, Two-Stage ROI Screening, and OcuExplain AI CDSS

Reproducible public codebase for the study:
**"YOLOv8s-Based Optic Disc and Cup Localization for Two-Stage Multi-Center Glaucoma Screening"** (Aleuetdinov A. G., Sapakova S. Z., IITU, 2026).

## Repository Structure
- `detection/`: Patient-disjoint PAPILA detection pipeline (`prepare_dataset.py`, `train_yolo.py`, `train_faster_rcnn.py`, `eval_utils.py`, `compare_and_visualize.py`, `dataset/splits.csv`, `results/`).
- `segmentation/`: U-Net (ResNet-34, 512x512) optic disc & cup segmentation (`prepare_seg_data.py`, `train_unet.py`, `eval_seg_utils.py`).
- `src/`: Data splitting & preprocessing (`src/data/`), multi-scale classifiers (`src/models/`), XAI localisation & faithfulness verification (`src/xai/`), and metrics (`src/utils/`).
- `scripts/`: End-to-end experiment scripts (`run_detector_benchmark_3seeds.py`, `build_roi_cache.py`, `extract_unet_biomarkers.py`, `evaluate_ensemble.py`, `evaluate_grand_ensemble.py`, `recompute_mdpi_classification.py`, `generate_mdpi_figures.py`, `run_phase3.sh`, `run_xai.sh`).
- `webapp/`: Real-time FastAPI + Apple Silicon MPS clinical decision support system (`OcuExplain AI`).
- `tests/`: Automated unit and integration tests (`tests/test_glaucoma_project.py`).
- `outputs/`: Sanitized splits (`splits*.csv`), classifier predictions (`runs/*/preds*.csv`), morphometric biomarkers (`yolo_vcdr_val_ext.csv`, `unet_biomarkers_val_ext.csv`), and MDPI revision tables/figures.
- `weights/`: `yolov8s_640_pretrained_best.pt` (21.5 MB) and `SHA256SUMS.txt` for the full checkpoint bundle.

## Datasets
- **SMDG-19** (PAPILA, REFUGE1, ORIGA, DRISHTI-GS, G1020 + masks): https://www.kaggle.com/datasets/deathtrooper/multichannel-glaucoma-benchmark-dataset
- **EyePACS-AIROGS-light-V2**: https://www.kaggle.com/datasets/deathtrooper/glaucoma-dataset-eyepacs-airogs-light-v2
- **ACRIMA**: https://www.kaggle.com/datasets/orvile/acrima-glaucoma-assessment-using-fundus-images

## Environment Setup (Pinned Versions)
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pretrained Checkpoints & Full Weight Bundle
`weights/yolov8s_640_pretrained_best.pt` is included directly in the repository. Because individual classifier checkpoints (`convnext_tiny`, `swin_tiny`) exceed GitHub's 100 MB file limit, the complete checkpoint archive (`gloukama_yolo_roi_weights_v1.0.0.zip`, including U-Net, ResNet-50, ConvNeXt-Tiny, Swin-Tiny, EfficientNet-B0, and `shap_background_12.npy`) is hosted in GitHub Releases / Zenodo and verified via:
```bash
shasum -a 256 -c weights/SHA256SUMS.txt
unzip -o gloukama_yolo_roi_weights_v1.0.0.zip -d .
```

## Full Reproduction Commands
```bash
# 1. Download SMDG-19 + EyePACS-AIROGS + ACRIMA & build zero-leakage splits
python download_dataset.py
python -m src.data.prepare_splits
python scripts/download_eyepacs_airogs.py
python scripts/prepare_splits_with_eyepacs.py
python scripts/download_and_merge_roi_datasets.py

# 2. Equalized 3-seed (30-epoch) YOLOv8s vs Faster R-CNN benchmark & ablations (PAPILA)
python detection/prepare_dataset.py
python scripts/run_detector_benchmark_3seeds.py

# 3. Multi-center YOLOv8s ROI cache (16,941 images) & U-Net 5-biomarker extraction
python -m src.data.cache --size 384
python scripts/build_roi_cache.py --splits outputs/splits_with_eyepacs.csv --size 224 --tag roi_eyepacs --scale 2.0
python segmentation/prepare_seg_data.py
python segmentation/train_unet.py
python scripts/extract_unet_biomarkers.py

# 4. Train multi-scale classifiers & recompute OOF ensembles + paired cluster-bootstrap
bash scripts/run_phase3.sh
python scripts/evaluate_ensemble.py
python scripts/evaluate_grand_ensemble.py
python scripts/recompute_mdpi_classification.py
python scripts/generate_mdpi_figures.py

# 5. XAI verification, unit tests, and OcuExplain AI web server
bash scripts/run_xai.sh
python -m unittest discover -s tests -v
uvicorn webapp.main:app --host 0.0.0.0 --port 8000
```
