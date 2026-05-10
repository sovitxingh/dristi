import time
import logging
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
from functools import wraps


from src.core.config import settings
from src.models.classifier import create_model
from src.models.utils import load_model
from src.data.transform import val_transform
from src.data.utils import read_label_map

def inference_log(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        start_time = time.perf_counter()
        
        result = func(self, *args, **kwargs)
        
        end_time = time.perf_counter()
        self.logger.info(
            f"INFERENCE | "
            f"Class: {result['class']} | "
            f"Conf: {result['confidence']} | "
            f"Time: {end_time - start_time:.4f}s"
        )
        return result
    return wrapper

class InferenceService:
    def __init__(self, model_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.logger = logging.getLogger(__name__)
        
        # 1. Load label map and create inversion
        self.label_map = read_label_map(settings.MODELS_DIR / "label_map.json")
        self.inv_label_map = {v: k for k, v in self.label_map.items()}
        
        # 2. Initialize and Load Model weights
        self.model = create_model(num_classes=len(self.label_map), device=self.device)
        self.model = load_model(self.model, self.model_path, self.device)
        self.model.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Converts raw BGR numpy array to processed torch Tensor."""
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if val_transform:
            transformed = val_transform(image=image)
            image = transformed['image']

        # Ensure we return a 4D batch tensor (1, C, H, W)
        if isinstance(image, torch.Tensor):
            return image.unsqueeze(0).to(self.device)
        else:
            # Fallback if transform doesn't handle tensor conversion
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
            return image_tensor.unsqueeze(0).to(self.device)
    
    @inference_log
    def predict(self, image: np.ndarray):
        """Runs inference and returns class name and confidence."""
        input_tensor = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = F.softmax(outputs, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)
            
        return {
            "class": self.inv_label_map[pred_idx.item()],
            "confidence": round(conf.item(), 4)
        }