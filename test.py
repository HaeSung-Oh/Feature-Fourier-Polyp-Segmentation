"""Evaluate one explicitly selected checkpoint on one held-out dataset."""
import argparse
from pathlib import Path

import torch
from monai.losses import TverskyLoss
from torch.utils.data import DataLoader

from dataset import ImagesDataset, _match_image_mask_pairs
from model import Model
from utils import validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    images, masks = _match_image_mask_pairs(str(args.images), str(args.masks))
    loader = DataLoader(ImagesDataset(images, masks, base_size=args.image_size), batch_size=1)
    device = torch.device(args.device)
    model = Model().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state = state.get("model", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    metrics = validate(loader, model, TverskyLoss(sigmoid=False), device)
    print(f"samples={len(images)} " + " ".join(f"{k}={v:.6f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
