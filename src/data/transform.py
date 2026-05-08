#### Define transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.core.config import settings

IMG_SIZE = int(settings.IMG_SIZE)

# 1. Simple Training (Baseline)
basline_train_transform = A.Compose([
    A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.8, 1.0), p=1.0),
    A.HorizontalFlip(p=0.5),
    A.Normalize(mean=settings.NORM_MEAN, std=settings.NORM_STD),
    ToTensorV2(),
])

# 2. Heavy Augmentation
train_transform = A.Compose([
    A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.6, 1.0), p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5), 
    A.Affine(
        translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
        scale=(0.9, 1.1),
        rotate=(-45, 45),
        p=0.5
    ),
    
    A.OneOf([
        A.RandomBrightnessContrast(p=1.0),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=1.0),
        A.HueSaturationValue(p=1.0),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.2),  # Simulates sensor noise
    ], p=0.3),
    
    
    A.Normalize(mean=settings.NORM_MEAN, std=settings.NORM_STD),
    ToTensorV2(),
])

# 3. Validation (Deterministic)
val_transform = A.Compose([
    # Resize short side to 224 (TrashNet original is 512x384, so 384 -> 224)
    A.SmallestMaxSize(max_size=IMG_SIZE),
    A.CenterCrop(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=settings.NORM_MEAN, std=settings.NORM_STD),
    ToTensorV2(),
])