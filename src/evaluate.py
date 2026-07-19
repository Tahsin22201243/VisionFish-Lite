import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import FishDataset
from model import get_model


def evaluate(config):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )

    dataset = FishDataset(config["test_csv"], config["data_dir"], transform)
    loader = DataLoader(dataset, batch_size=32)

    model = get_model(config["model"], config["num_classes"])
    model.load_state_dict(torch.load(config["model_path"]))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    report = classification_report(all_labels, all_preds)
    print(report)
