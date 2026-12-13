"""Train with a separate validation split; test data is never read here."""
import argparse
import os
from pathlib import Path
import uuid

import torch
from monai.losses import TverskyLoss
from torch.utils.data import DataLoader

from dataset import ImagesDataset, MedicalAugmentation, _match_image_mask_pairs
from model import Model
from utils import control_random_seed, train, validate


def save_best(state, output_dir):
    """Atomically replace this active run's best validation checkpoint."""
    output_dir = Path(output_dir)
    temp_path = output_dir / (".best_val_" + uuid.uuid4().hex + ".tmp")
    with open(temp_path, "xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, output_dir / "best_val.pth")
    dir_fd = os.open(output_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New run directory; must not already exist")
    parser.add_argument("--rgb-weights", type=Path)
    parser.add_argument("--gray-weights", type=Path)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for p in (args.rgb_weights, args.gray_weights):
        if p is not None and not p.is_file():
            parser.error(f"encoder weights not found: {p}")
    if args.rgb_weights is None or args.gray_weights is None:
        print("Warning: one or both encoders use random initialization.")
    control_random_seed(args.seed)
    paths = []
    for split in ("TrainDataset", "ValidDataset"):
        root = args.data_root / split
        paths.append(_match_image_mask_pairs(str(root / "images"), str(root / "masks")))
    train_data = ImagesDataset(*paths[0], base_size=args.image_size,
                               is_train=True, augmentation=MedicalAugmentation())
    val_data = ImagesDataset(*paths[1], base_size=args.image_size)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, drop_last=True)
    if len(train_loader) == 0:
        parser.error("training set has fewer samples than batch size")
    val_loader = DataLoader(val_data, batch_size=1)
    device = torch.device(args.device)
    model = Model(rgb_ckpt=str(args.rgb_weights) if args.rgb_weights else None,
                  gray_ckpt=str(args.gray_weights) if args.gray_weights else None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = TverskyLoss(sigmoid=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    best_dice, best_loss, stale = -1.0, float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        loss = train(train_loader, model, criterion, optimizer, device, base_size=args.image_size)
        scheduler.step()
        metrics = validate(val_loader, model, criterion, device)
        if metrics["dice"] > best_dice:
            best_dice = metrics["dice"]
            save_best(model.state_dict(), args.output_dir)
        if metrics["loss"] < best_loss:
            best_loss, stale = metrics["loss"], 0
        else:
            stale += 1
        print(f"epoch={epoch} train_loss={loss:.6f} val_loss={metrics['loss']:.6f} val_dice={metrics['dice']:.6f}", flush=True)
        if stale >= args.patience:
            break


if __name__ == "__main__":
    main()
