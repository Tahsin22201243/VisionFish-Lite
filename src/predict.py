import torch
from torchvision import transforms
from PIL import Image
import json

from model import get_model


def predict(image_path, config):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    model = get_model(config["model"], config["num_classes"])
    model.load_state_dict(torch.load(config["model_path"]))
    model.to(device)
    model.eval()

    with torch.no_grad():
        output = model(image)
        pred = torch.argmax(output, dim=1).item()

    classes = ["chikka", "fara", "guraila", "jati"]

    fish = classes[pred]

    with open("../dataset/fish_info.json") as f:
        info = json.load(f)

    print(f"\nPrediction: {fish}")
    print("Info:", info[fish])
