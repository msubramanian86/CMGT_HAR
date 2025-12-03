import argparse
import torch
from torch.utils.data import DataLoader

from cmgt.models.cmgt import CMGTModel
from cmgt.config import CMGTConfig
from cmgt.data.datasets import HARWindowDataset, har_collate_fn
from cmgt.utils.train_utils import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CMGT for HAR")
    parser.add_argument('--test_csv', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--modalities', type=str, nargs='+', required=True)
    parser.add_argument('--batch_size', type=int, default=64)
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
    device = args.device if torch.cuda.is_available() else 'cpu'

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg_dict = ckpt.get('config')
    if isinstance(cfg_dict, dict):
        cfg = CMGTConfig(**cfg_dict)
    else:
        cfg = cfg_dict

    mod_channels = ckpt['mod_channels']

    model = CMGTModel(cfg, mod_channels)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)

    modality_columns = build_modality_columns(args.modalities)
    test_ds = HARWindowDataset(args.test_csv, modality_columns=modality_columns)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=har_collate_fn,
    )

    metrics = evaluate_model(model, test_loader, device=device)
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == '__main__':
    main()
