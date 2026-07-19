# pip install -r requirements.txt

import argparse
import yaml

from src.train import train
from src.evaluate import evaluate
from src.predict import predict
from src.utils import create_dirs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode", type=str, required=True, choices=["train", "evaluate", "predict"]
    )

    parser.add_argument("--image", type=str, help="Path to image (for prediction)")

    args = parser.parse_args()

    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    create_dirs()

    if args.mode == "train":
        train(config)

    elif args.mode == "evaluate":
        evaluate(config)

    elif args.mode == "predict":
        if args.image is None:
            print("❌ Please provide --image path")
        else:
            predict(args.image, config)


if __name__ == "__main__":
    main()
