import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class FishDataset(Dataset):

    def __init__(self, csv_file, root_dir, transform=None):

        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

        self.classes = sorted(self.df["fish_type"].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # possible extensions
        self.possible_ext = [".jpg", ".jpeg", ".png", ".webp"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        # base path (WITHOUT extension)
        base_path = os.path.join(
            self.root_dir,
            row["fish_type"],
            row["background"],
            row["lighting"],
            row["filename"],
        )

        img_path = None

        # search correct file extension
        for ext in self.possible_ext:
            if os.path.exists(base_path + ext):
                img_path = base_path + ext
                break

        # if not found → error
        if img_path is None:
            raise FileNotFoundError(f"Image not found: {base_path}")

        # load image
        image = Image.open(img_path).convert("RGB")

        # label
        label = self.class_to_idx[row["fish_type"]]

        # transform
        if self.transform:
            image = self.transform(image)

        return image, label
