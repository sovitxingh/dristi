# app/main.py (Example Orchestrator)
import cv2
from src.core.config import settings
from src.core.logging import setup_logging

logger = setup_logging(settings.LOG_DIR / "inference.log")

from src.services.inference import InferenceService

# 1. Initialize the service once
service = InferenceService(model_path=settings.MODELS_DIR / "model_20260508.pth")

# 2. Use it whenever needed
img = cv2.imread("/home/sovit/roadmap/python/ecosort_project/data/raw/cardboard/cardboard2.jpg")
result = service.predict(img)

print(f"Detected: {result['class']} ({result['confidence']*100}%)")