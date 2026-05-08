from pathlib import Path
from typing import Tuple, List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore"
    )

    # --- Project Paths ---
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    # These will validate that the folders exist
    DATA_RAW_DIR: Path = Field(default=Path("./data/raw"))
    DATA_INTERIM_DIR: Path = Field(default=Path("./data/interim"))
    MODELS_DIR: Path = Field(default=Path("./models"))
    LOG_DIR: Path = Field(default=Path("./logs"))

    # --- Hyperparameters ---
    RANDOM_STATE: int = 42
    BATCH_SIZE: int = 16
    EPOCHS: int = 5
    NUM_WORKERS: int = 4
    PIN_MEMORY: bool = False
    
    # Differential Learning Rates
    LR_BASE: float = 1e-5  # For the pre-trained body
    LR_HEAD: float = 1e-3  # For the new classifier head
    WEIGHT_DECAY: float = 1e-4

    # --- Image Processing ---
    IMG_SIZE: int = 224
    NUM_CLASSES: int = 6
    VALID_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    MIXUP_ALPHA: float = 0.4
    
    # ImageNet Statistics
    NORM_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    NORM_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    @property
    def label_map_path(self) -> Path:
        return self.MODELS_DIR / "label_map.json"

    def create_directories(self):
        """Helper to ensure project folders exist."""
        self.DATA_INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)

settings = Settings()