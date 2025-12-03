from typing import Dict, List
import os
import pandas as pd
import torch
from torch.utils.data import Dataset


class HARWindowDataset(Dataset):
    """Generic window-level dataset loader for HAR.

    Expects a CSV with columns:
      - 'id' (optional)
      - 'label' (int)
      - one or more columns pointing to .pt or .npz tensor files per modality
        e.g., 'imu_path', 'skel_path', 'physio_path', 'audio_path'

    Each file should store a numpy array or torch tensor with shape:
      - IMU/Physio/Skel: (T, C)
      - Audio: (F, T_f)

    This is intentionally generic; adapt paths and columns for your setup.
    """
    def __init__(
        self,
        csv_path: str,
        modality_columns: Dict[str, str],
        label_column: str = "label",
    ):
        super().__init__()
        self.df = pd.read_csv(csv_path)
        self.modality_columns = modality_columns
        self.label_column = label_column

    def __len__(self):
        return len(self.df)

    def _load_array(self, path: str):
        if path.endswith('.pt'):
            return torch.load(path)
        elif path.endswith('.npz'):
            import numpy as np
            arr = np.load(path)['arr_0']
            return torch.from_numpy(arr)
        else:
            raise ValueError(f"Unsupported file type for {path}")

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        x: Dict[str, torch.Tensor] = {}
        for mod, col in self.modality_columns.items():
            path = row[col]
            arr = self._load_array(path)
            if arr.ndim == 2:
                # (T, C) -> (1, T, C) will be handled by collate
                x[mod] = arr.float()
            elif arr.ndim == 3:
                # e.g., audio (F, T_f) or similar
                x[mod] = arr.float()
            else:
                raise ValueError(f"Unexpected shape {arr.shape} for modality {mod}")
        y = int(row[self.label_column])
        return x, y


def har_collate_fn(batch):
    """Collate list of (dict, label) into batched dict.

    Assumes all samples in batch share same shapes per modality.
    """
    x_batch: Dict[str, List[torch.Tensor]] = {}
    y_list = []
    for x, y in batch:
        for mod, arr in x.items():
            x_batch.setdefault(mod, []).append(arr)
        y_list.append(y)

    x_out = {}
    for mod, xs in x_batch.items():
        # For (T, C) we stack to (B, T, C)
        # For audio (F, T_f) we stack to (B, F, T_f)
        x_out[mod] = torch.stack(xs, dim=0)
    y_out = torch.tensor(y_list, dtype=torch.long)
    return x_out, y_out
