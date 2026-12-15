"""Automated test suite for the OcuExplain AI (Glaucoma XAI CDSS) project.

Run with:
    .venv/bin/python -m unittest discover -s tests -v
"""
import asyncio
from pathlib import Path
import unittest
import numpy as np

import config
from src.xai.metrics import localisation_metrics
from webapp.main import get_available_models, get_samples, get_survey_stats
from webapp.service import service


class TestGlaucomaProject(unittest.TestCase):
    def test_config_sources_no_overlap(self):
        """Verify strict zero-leakage isolation between train, external, and excluded sources."""
        train_set = set(config.TRAIN_SOURCES)
        ext_set = set(config.EXTERNAL_SOURCES)
        excl_set = set(config.EXCLUDED_SOURCES)

        self.assertTrue(train_set.isdisjoint(ext_set), "Data leakage: TRAIN and EXTERNAL sources overlap!")
        self.assertTrue(train_set.isdisjoint(excl_set), "TRAIN and EXCLUDED sources overlap!")
        self.assertTrue(ext_set.isdisjoint(excl_set), "EXTERNAL and EXCLUDED sources overlap!")

    def test_preprocess_and_roi_detection(self):
        """Verify fundus border cropping, square padding, and Optic Disc ROI detection."""
        sample_path = Path("webapp/static/samples/REFUGE1_glaucoma.png")
        self.assertTrue(sample_path.exists(), "Benchmark sample image must exist")

        img_384 = service.preprocess_image(sample_path.read_bytes(), size=384)
        self.assertEqual(img_384.shape, (384, 384, 3))
        self.assertEqual(img_384.dtype, np.uint8)

        roi_info = service.detect_optic_disc_roi(img_384)
        self.assertIn("bbox", roi_info)
        x1, y1, x2, y2 = roi_info["bbox"]
        self.assertTrue(0 <= x1 < x2 <= 384)
        self.assertTrue(0 <= y1 < y2 <= 384)
        self.assertEqual(roi_info["roi_shape"], (224, 224, 3))
        self.assertEqual(roi_info["detector"], "yolov8s")
        self.assertIsNotNone(roi_info["vcdr"])
        self.assertTrue(0.0 < roi_info["vcdr"] <= 1.0)

    def test_calibrated_model_prediction(self):
        """Verify calibrated probability scale (threshold == 0.50) and decision consistency."""
        if not service.models:
            self.skipTest("External classifier weights not unpacked (see weights/SHA256SUMS.txt)")
        sample_path = Path("webapp/static/samples/REFUGE1_glaucoma.png")
        img_384 = service.preprocess_image(sample_path.read_bytes(), size=384)

        pred = service.predict(img_384, model_name="resnet50")
        self.assertEqual(pred["threshold"], 0.50)
        self.assertTrue(0.0 <= pred["probability"] <= 1.0)
        self.assertEqual(pred["probability"] >= 0.50, pred["is_glaucoma"])
        self.assertIn("optic_disc_bbox", pred)
        self.assertIn("optic_disc_roi_base64", pred)
        self.assertEqual(pred["detector"], "yolov8s")
        self.assertIsNotNone(pred["roi_prob"])
        self.assertGreaterEqual(len(pred["ensemble_members"]), 3)

    def test_xai_localisation_metrics(self):
        """Verify mathematical correctness of Enrichment, Pointing Game, and IoU Top-K."""
        od = np.zeros((100, 100), dtype=bool)
        od[40:60, 40:60] = True  # 20x20 optic disc = 4% of image area
        oc = np.zeros((100, 100), dtype=bool)
        oc[45:55, 45:55] = True

        # Ideal heatmap focused strictly inside the optic disc
        heat = np.zeros((100, 100), dtype=np.float32)
        heat[40:60, 40:60] = 1.0

        m = localisation_metrics(heat, od, oc)
        self.assertAlmostEqual(m["energy_disc"], 1.0, places=4)
        self.assertAlmostEqual(m["enrichment"], 25.0, places=2)  # 1.0 / 0.04 = 25x enrichment
        self.assertEqual(m["pointing"], 1.0)
        self.assertAlmostEqual(m["iou_topk"], 1.0, places=4)

    def test_webapp_api_handlers(self):
        """Verify FastAPI metadata and clinician survey endpoints."""
        models_resp = asyncio.run(get_available_models())
        self.assertEqual(len(models_resp["models"]), 2)

        samples_resp = asyncio.run(get_samples())
        self.assertGreater(len(samples_resp), 0)

        survey_resp = asyncio.run(get_survey_stats())
        self.assertGreaterEqual(survey_resp["total_submissions"], 10)
        self.assertGreaterEqual(survey_resp["averages"]["Grad-CAM++"], 4.5)

    def test_xai_load_run_checkpoint(self):
        """Verify load_run loads PyTorch checkpoints safely with weights_only=False."""
        if not (config.OUTPUT_DIR / "runs" / "resnet50_s384_seed42" / "best.pt").exists():
            self.skipTest("External classifier weights not unpacked (see weights/SHA256SUMS.txt)")
        from src.xai.explain import load_run

        model, ck = load_run("resnet50_s384_seed42")
        self.assertEqual(ck["model"], "resnet50")
        self.assertIsNotNone(model)


if __name__ == "__main__":
    unittest.main()
