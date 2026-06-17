# dataset.py
# PyTorch Custom Dataset Class for TIFFs
import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class WetlandDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        # List all .tif image filenames
        self.images = [f for f in os.listdir(image_dir) if f.endswith('.tif')]
        self.images.sort()  # Ensure consistent ordering

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # Grayscale for binary
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        # Normalize mask to binary [0, 1]
        mask = (mask > 0).float()
        return image, mask
