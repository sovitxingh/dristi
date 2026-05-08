import json
import torch
import numpy as np
import pandas as pd
import sys
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from sklearn.metrics import f1_score
from src.models.classifier import create_model, get_criterion, get_optimizer
from src.core.config import settings
from src.data.dataset import loader
from src.data.transform import train_transform, val_transform

# Setup Logger
def setup_logging(log_dir):
    logger = logging.getLogger(__name__)
    if logger.hasHandlers():
        return logger
    logger.setLevel(logging.DEBUG)

    # Console handler
    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(logging.INFO)

    # File handler
    f_handler = RotatingFileHandler(log_dir, maxBytes=5*1024*1024, backupCount=3)
    f_handler.setLevel(logging.DEBUG)

    c_format = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
    f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)

    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

    return logger

# Util to create label_map and store it as 'models/label_map.json' 
def create_label_map(dataframe):
    unique_labels = sorted(dataframe['label'].unique())
    label_map = {label : i for i, label in enumerate(unique_labels)}
    logger.debug(f"Final Mapping: {label_map}")
    with open(MODEL_DIR / "label_map.json", "w") as f:
        json.dump(label_map, f)
    return label_map

if __name__ == "__main__":
    # Reading from .env file
    epochs = settings.EPOCHS
    MODEL_DIR = settings.MODELS_DIR
    DATA_DIR = settings.DATA_INTERIM_DIR
    LOG_DIR = settings.LOG_DIR

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Logger
    logger = setup_logging(LOG_DIR / "app.log")

    # Loading training and validation dataset
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    # Select GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Encoding Labels
    label_map = create_label_map(train_df)
    train_df['label_idx'] = train_df['label'].map(label_map)
    val_df['label_idx'] = val_df['label'].map(label_map)

    # Creating DataLoaders
    train_loader = loader(dataframe=train_df,
                        transform=train_transform,
                        shuffle=True,
                        batch_size=settings.BATCH_SIZE,
                        num_workers=settings.NUM_WORKERS,
                        pin_memory=torch.cuda.is_available(),
                        drop_last=True)
    val_loader = loader(dataframe=val_df,
                        transform=val_transform,
                        shuffle=False,
                        batch_size=settings.BATCH_SIZE,
                        num_workers=settings.NUM_WORKERS,
                        pin_memory=torch.cuda.is_available(),
                        drop_last=False)

    # Model, Optimizer, and Criterion
    model = create_model(num_classes=settings.NUM_CLASSES,
                        device=device)
    optimizer = get_optimizer(model=model,
                            lr_base=settings.LR_BASE,
                            lr_head=settings.LR_HEAD,
                            weight_decay=settings.WEIGHT_DECAY)
    criterion = get_criterion()


    # Training Loop
    history = {'train_loss': [], 'val_f1': []}
    alpha = settings.MIXUP_ALPHA
    best_f1 = 0.0

    for epoch in range(epochs):
        # Training Phase
        model.train()
        train_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            # Applying Mix-up
            if alpha > 0:
                lam = np.random.beta(alpha, alpha)
                batch_size = imgs.size(0)
                index = torch.randperm(batch_size).to(device)

                mixed_imgs = lam * imgs + (1 - lam) * imgs[index, :]
                labels_a, labels_b = labels, labels[index]
                    
                optimizer.zero_grad()
                outputs = model(mixed_imgs)
                    
                # 2. Calculate Mixup Loss: weighted sum of both label sets
                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
            else:
                # Fallback for standard training
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation Phase
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.detach().cpu().numpy())
            
        f1 = f1_score(all_labels, all_preds, average='macro')

        if f1 > best_f1:
            best_f1 = f1
            timestamp = datetime.now().strftime("%Y%m%d")
            torch.save(model.state_dict(), MODEL_DIR / f"model_{timestamp}.pth")
            logger.info(f"  >>> New Best Model Saved! (F1: {best_f1:.4f})")

        history['train_loss'].append(train_loss/len(train_loader))
        history['val_f1'].append(f1)
            
        logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | Val F1: {f1:.4f}")