import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import os

from dataset import FishDataset
from model import get_model


def train(config):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )

    train_dataset = FishDataset(config["train_csv"], config["data_dir"], transform)
    val_dataset = FishDataset(config["val_csv"], config["data_dir"], transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = get_model(config["model"], config["num_classes"]).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    best_loss = float("inf")

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        val_loss = 0
        model.eval()

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"Epoch {epoch+1}, Val Loss: {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            os.makedirs("../models", exist_ok=True)
            torch.save(model.state_dict(), f"../models/{config['model']}_best.pth")

    print("✅ Training Done!")
