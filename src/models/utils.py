import torch
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def save_model(model: torch.nn.Module, f1_score: float, filepath: Path):
    """Saves the model weights to a specific path."""
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(model.state_dict(), filepath)
        logger.info(f"Model saved to {filepath} | F1: {f1_score:.4f}")
    except Exception as e:
        logger.error(f"Failed to save model: {e}")
        raise

def load_model(model: torch.nn.Module, filepath: Path, device: torch.device):
    """Loads weights from a file into an existing model instance."""
    if not filepath.exists():
        logger.error(f"Model file not found at: {filepath}")
        raise FileNotFoundError(f"No model found at {filepath}")
    
    try:
        state_dict = torch.load(filepath, map_location=device, weights_only=True)
        
        model.load_state_dict(state_dict)
        
        model.to(device)
        model.eval() 
        
        logger.info(f"Successfully loaded model weights from {filepath.name}")
        return model
    except Exception as e:
        logger.error(f"Error loading the model: {e}")
        raise