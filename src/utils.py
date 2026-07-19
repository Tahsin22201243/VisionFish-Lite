import os


def create_dirs():
    os.makedirs("../models", exist_ok=True)
    os.makedirs("../outputs/plots", exist_ok=True)
    os.makedirs("../outputs/results", exist_ok=True)
