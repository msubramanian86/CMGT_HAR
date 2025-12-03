from typing import Dict
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .metrics import compute_classification_metrics, expected_calibration_error


def build_optimizer_and_scheduler(model, lr: float, weight_decay: float, warmup_steps: int, total_steps: int):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    device: str,
    epoch: int,
    num_epochs: int,
    log_interval: int = 50,
):
    model.train()
    ce_loss = nn.CrossEntropyLoss()
    running_loss = 0.0

    for step, (x_batch, y_batch) in enumerate(dataloader):
        for k in x_batch.keys():
            x_batch[k] = x_batch[k].to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = ce_loss(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        if (step + 1) % log_interval == 0:
            avg_loss = running_loss / log_interval
            print(f"[Epoch {epoch+1}/{num_epochs}] Step {step+1}/{len(dataloader)} - Loss: {avg_loss:.4f}")
            running_loss = 0.0


@torch.no_grad()
def evaluate_model(model, dataloader, device: str) -> Dict[str, float]:
    model.eval()
    all_y = []
    all_pred = []
    all_proba = []

    for x_batch, y_batch in dataloader:
        for k in x_batch.keys():
            x_batch[k] = x_batch[k].to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        proba = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        all_y.append(y_batch)
        all_pred.append(preds)
        all_proba.append(proba)

    y = torch.cat(all_y, dim=0)
    y_hat = torch.cat(all_pred, dim=0)
    p = torch.cat(all_proba, dim=0)

    metrics = compute_classification_metrics(y, y_hat, p)
    metrics['ece'] = expected_calibration_error(y, p, n_bins=15)
    return metrics
