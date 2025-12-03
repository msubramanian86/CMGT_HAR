import argparse
import os
import torch
from torch.utils.data import DataLoader

from cmgt.config import CMGTConfig
from cmgt.models.cmgt import CMGTModel
from cmgt.data.datasets import HARWindowDataset, har_collate_fn
from cmgt.utils.train_utils import build_optimizer_and_scheduler, train_one_epoch, evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train CMGT for HAR")
    parser.add_argument('--train_csv', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--val_csv', type=str, required=True, help='Path to validation CSV')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--num_classes', type=int, required=True)
    parser.add_argument('--modalities', type=str, nargs='+', required=True,
                        help='List of modalities; must match CSV column prefixes, e.g., imu,skel,physio,audio')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    return parser.parse_args()


def build_modality_columns(mods):
    mapping = {}
    for m in mods:
        mapping[m] = f"{m}_path"
    return mapping


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = args.device if torch.cuda.is_available() else 'cpu'

    modality_columns = build_modality_columns(args.modalities)

    train_ds = HARWindowDataset(args.train_csv, modality_columns=modality_columns)
    val_ds = HARWindowDataset(args.val_csv, modality_columns=modality_columns)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=har_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=har_collate_fn,
    )

    # Infer channels per modality from first sample
    x0, _ = train_ds[0]
    mod_channels = {}
    for m, arr in x0.items():
        if arr.dim() == 2:
            T, C = arr.shape
            mod_channels[m] = C
        elif arr.dim() == 3:
            F, T_f, = arr.shape[0], arr.shape[1]
            mod_channels[m] = F  # audio encoder expects (B, F, T_f)
        else:
            raise ValueError(f"Unexpected shape {arr.shape} for modality {m}")

    cfg = CMGTConfig(
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )

    model = CMGTModel(cfg, mod_channels)
    model.to(device)

    total_steps = len(train_loader) * args.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=min(1000, total_steps // 10),
        total_steps=total_steps,
    )

    best_val_f1 = 0.0
    best_path = os.path.join(args.save_dir, 'cmgt_best.pt')

    for epoch in range(args.epochs):
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device=device,
            epoch=epoch,
            num_epochs=args.epochs,
        )
        metrics = evaluate_model(model, val_loader, device=device)
        print(f"[Val] Epoch {epoch+1}: " +
              ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()]))

        if metrics['f1_macro'] > best_val_f1:
            best_val_f1 = metrics['f1_macro']
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'config': cfg.__dict__,
                    'mod_channels': mod_channels,
                },
                best_path,
            )
            print(f"Saved new best model to {best_path} (F1_macro={best_val_f1:.4f})")


if __name__ == '__main__':
    main()
