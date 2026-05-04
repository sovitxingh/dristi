### Directory Strucutre 
ecosort_ai/
├── data/                  # Local data (gitignored)
├── models/                # Saved .pth weights
├── logs/                  # Training and API logs
├── notebooks/             # ONLY for EDA and experimentation
├── src/                   # The core "Package"
│   ├── __init__.py
│   ├── core/              # Config (YAML/Pydantic Settings), Logger
│   ├── data/              # PyTorch Datasets & Transforms
│   ├── models/            # Model architectures (ResNet, MobileNet)
│   ├── api/               # FastAPI routes & Pydantic schemas
│   └── services/          # Inference logic & preprocessing
├── scripts/               # Entry points for execution
│   ├── train.py           # Orchestrates training
│   └── evaluate.py        # Runs metrics on test set
|   └── download_data.py   # Downloads the dataset
├── .env                   # Environment variables (Paths, API Keys)
├── .gitignore
├── requirements.txt
└── main.py                # FastAPI entry point