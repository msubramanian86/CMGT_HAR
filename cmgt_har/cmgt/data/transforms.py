from typing import Dict
import torch


class ZScoreTransform:
    """Simple per-channel z-scoring for each modality.

    Expect input x[mod]: (T, C) or (F, T_f) for audio (no-op there).

    In practice, compute stats on training split and pass as params.
    """
    def __init__(self, mean: Dict[str, torch.Tensor], std: Dict[str, torch.Tensor]):
        self.mean = mean
        self.std = {k: torch.clamp(v, min=1e-6) for k, v in std.items()}

    def __call__(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {}
        for mod, arr in x.items():
            m = self.mean.get(mod)
            s = self.std.get(mod)
            if m is None or s is None or arr.dim() != 2:
                out[mod] = arr
            else:
                out[mod] = (arr - m) / s
        return out
