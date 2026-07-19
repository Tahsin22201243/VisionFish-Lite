import torch.nn as nn
from torchvision import models


def get_model(model_name, num_classes):

    if model_name == "resnet50":
        model = models.resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "mobilenet":
        model = models.mobilenet_v2(pretrained=True)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)

    else:
        raise ValueError("Invalid model name")

    return model
