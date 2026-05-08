import json
import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def create_label_map(dataframe: pd.DataFrame, filepath: Path) -> dict:
    """Creates and saves a label map from a dataframe."""
    unique_labels = sorted(dataframe['label'].unique())
    label_map = {label : i for i, label in enumerate(unique_labels)}
    
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(label_map, f, indent=4)
        logger.info(f"Successfully saved label_map to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save label_map: {e}")
        raise

    return label_map

def read_label_map(filepath: Path) -> dict:
    """Reads the label map from a JSON file."""
    if not filepath.exists():
        logger.error(f"Label map file not found at: {filepath}")
        raise FileNotFoundError(f"{filepath} does not exist.")
    
    with open(filepath, "r") as f:
        label_map = json.load(f)
    
    logger.info(f"Loaded label map with {len(label_map)} classes.")
    return label_map