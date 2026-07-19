# pip install tkinterdnd2
# run (python gui.py) after (python mail.py) if mail.py run one time then you can run the gui.py without running mail.py again because mail.py is for training and evaluating the model and gui.py is for prediction using the trained model.

import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD

import yaml
import json
import torch
from torchvision import transforms
from src.model import get_model

# =========================
# Load config
# =========================
with open("config.yaml") as f:
    config = yaml.safe_load(f)


# =========================
# Device setup
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Load model ONCE (IMPORTANT FIX)
# =========================
model = get_model(config["model"], config["num_classes"])
model.load_state_dict(torch.load(config["model_path"], map_location=device))
model.to(device)
model.eval()


# =========================
# Transform
# =========================
transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])


# =========================
# Load class info
# =========================
with open("dataset/fish_info.json") as f:
    fish_info = json.load(f)


classes = ["churi", "kachki", "loitta", "rupchanda"]


# =========================
# Prediction function
# =========================
def predict_image(path):

    image = Image.open(path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        pred = torch.argmax(output, dim=1).item()

    fish = classes[pred]

    return fish


# =========================
# GUI drop function
# =========================
def drop(event):
    file_path = event.data.strip("{}")

    # show image
    img = Image.open(file_path)
    img = img.resize((250, 250))
    img_tk = ImageTk.PhotoImage(img)

    image_label.config(image=img_tk)
    image_label.image = img_tk

    # prediction
    fish = predict_image(file_path)

    info = fish_info.get(fish, "No info available")

    result_label.config(text=f"🐟 Prediction: {fish}\n\n📌 Info:\n{info}")


# =========================
# GUI Setup
# =========================
root = TkinterDnD.Tk()
root.title("🐟 Dry Fish Classifier")
root.geometry("450x600")
root.configure(bg="white")


Label(
    root, text="Drag & Drop Fish Image Here", font=("Arial", 14, "bold"), bg="white"
).pack(pady=10)


drop_area = Label(root, text="DROP IMAGE HERE", bg="lightgray", width=40, height=10)
drop_area.pack(pady=10)


drop_area.drop_target_register(DND_FILES)
drop_area.dnd_bind("<<Drop>>", drop)


image_label = Label(root, bg="white")
image_label.pack(pady=10)


result_label = Label(
    root, text="", wraplength=400, justify="left", bg="white", font=("Arial", 12)
)
result_label.pack(pady=10)


root.mainloop()
