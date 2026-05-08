import cv2
import torch
from torch.utils.data import Dataset, DataLoader

class TrashDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True) # Ensures idx 0 to len(df)-1 matches the dataframe rows
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.at[idx, 'path']
        label = self.df.at[idx, 'label_idx']

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)['image']
        # Label must be a long tensor for CrossEntropyLoss
        return image, torch.tensor(label, dtype=torch.long)

# Build DataLoader
def loader(dataframe, transform, shuffle: bool, batch_size: int, num_workers: int, pin_memory: bool, drop_last: bool):
    dataset = TrashDataset(dataframe=dataframe, transform=transform)
    return DataLoader(
        dataset=dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers, 
        pin_memory=pin_memory,
        drop_last=drop_last
        )