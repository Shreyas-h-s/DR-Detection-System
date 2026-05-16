import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class DRDataset(Dataset):
    """
    Dataset for IDRiD / DR grading.

    Assumes CSV format:
        Image name,Retinopathy grade,Risk of macular edema,...
    and uses ONLY the retinopathy grade (0–4) as the label.
    """

    def __init__(self, img_dir, label_csv, transform=None):
        self.img_dir = img_dir
        # Let pandas use the header row; subsequent rows are samples
        self.labels = pd.read_csv(label_csv)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]
        img_name = str(row[0]).strip()
        dr_grade = int(row[1])  # 0–4 retinopathy stage

        # Append file extension if missing
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_name += '.jpg'  # IDRiD images are .jpg in this project

        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image, dr_grade


# ---------- Transforms ----------
# Train-time augmentations to improve generalization.
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Validation / test-time transforms (no augmentation).
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# Backwards-compatibility: simple transform (same as eval_transform)
transform = eval_transform
