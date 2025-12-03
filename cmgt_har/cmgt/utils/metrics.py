from typing import Dict
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
)

def compute_classification_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    y_proba: torch.Tensor = None,
) -> Dict[str, float]:
    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()

    out = {
        'acc': float(accuracy_score(y_true_np, y_pred_np)),
        'f1_macro': float(f1_score(y_true_np, y_pred_np, average='macro')),
        'f1_micro': float(f1_score(y_true_np, y_pred_np, average='micro')),
        'ba': float(balanced_accuracy_score(y_true_np, y_pred_np)),
    }

    if y_proba is not None:
        proba_np = y_proba.cpu().numpy()
        try:
            out['auroc_macro'] = float(
                roc_auc_score(y_true_np, proba_np, multi_class='ovr', average='macro')
            )
        except Exception:
            out['auroc_macro'] = float('nan')
    return out


def expected_calibration_error(y_true: torch.Tensor, y_proba: torch.Tensor, n_bins: int = 15) -> float:
    """Compute ECE with equal-frequency bins."""
    y_true_np = y_true.cpu().numpy()
    proba_np = y_proba.cpu().numpy()
    confidences = proba_np.max(axis=1)
    preds = proba_np.argmax(axis=1)
    correct = (preds == y_true_np).astype(float)

    bins = torch.linspace(0.0, 1.0, steps=n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences >= bins[i].item()) & (confidences < bins[i+1].item())
        if mask.sum() == 0:
            continue
        acc_bin = correct[mask].mean()
        conf_bin = confidences[mask].mean()
        ece += (mask.mean() * abs(acc_bin - conf_bin))
    return float(ece)
