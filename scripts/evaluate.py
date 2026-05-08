import torch
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json

from src.core.config import settings
from src.core.logging import setup_logging
from src.models.classifier import create_model
from src.models.utils import load_model
from src.data.dataset import loader
from src.data.transform import val_transform
from src.data.utils import read_label_map

def evaluate():
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logging(settings.LOG_DIR / "evaluation.log")
    logger.info(f"Starting evaluation on device: {device}")

    # Create directories for results
    REPORT_DIR = Path("reports")
    REPORT_DIR.mkdir(exist_ok=True)

    # 2. Load Assets
    label_map_path = settings.MODELS_DIR / "label_map.json"
    label_map = read_label_map(label_map_path)
    inv_label_map = {v: k for k, v in label_map.items()}
    class_names = [inv_label_map[i] for i in range(len(label_map))]

    # 3. Prepare Data
    test_df = pd.read_csv(settings.DATA_INTERIM_DIR / "test.csv")
    test_df['label_idx'] = test_df['label'].map(label_map)
    
    test_loader = loader(
        dataframe=test_df,
        transform=val_transform,
        shuffle=False,
        batch_size=settings.BATCH_SIZE,
        num_workers=settings.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    # 4. Initialize and Load Model
    model = create_model(num_classes=len(label_map), device=device)
    model_path = settings.MODELS_DIR / "model_20260508.pth" 
    model = load_model(model, model_path, device)

    # 5. Inference Loop
    all_preds = []
    all_labels = []
    
    logger.info("Running inference...")
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 6. Metrics & Reporting
    logger.info("Generating reports...")
    
    # Text Report
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=4)
    
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # Confusion Matrix Visualization
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(REPORT_DIR / "confusion_matrix.png")
    
    logger.info(f"Evaluation complete. Artifacts saved to {REPORT_DIR}/")

if __name__ == "__main__":
    evaluate()