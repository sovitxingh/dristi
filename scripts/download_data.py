import kagglehub
import shutil
import os
from pathlib import Path

def setup_data():
    # 1. Define local destination
    local_data_path = Path("data/raw")
    local_data_path.mkdir(parents=True, exist_ok=True)

    print("Downloading TrashNet dataset...")
    # 2. Download (this goes to the global cache first)
    cache_path = kagglehub.dataset_download("feyzazkefe/trashnet")
    
    # 3. Move it into your project folder
    # This ensures your 'src/data' code can find it easily
    if not any(local_data_path.iterdir()):
        print(f"Moving data from {cache_path} to {local_data_path}...")
        for item in os.listdir(cache_path):
            s = os.path.join(cache_path, item)
            d = os.path.join(local_data_path, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
        print("Data ready in data/raw/")
    else:
        print("Data already exists in data/raw/. Skipping move.")

if __name__ == "__main__":
    setup_data()