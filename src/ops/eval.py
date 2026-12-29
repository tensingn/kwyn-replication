import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.config.config import KWS
from src.data.data import KWS_BACKGROUND_LABEL, KWS_NEGATIVE_LABEL, KWS_POSITIVE_LABEL
from src.models.model import KWYNModel
from src.ops.device import device

def eval(model: KWYNModel, val_loader: DataLoader, epoch: int) -> dict:
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc=f"Validation epoch: {epoch}"):
            x = batch["x"].to(device, non_blocking=True)
            outputs = model(x).detach().cpu()
            all_preds.append(outputs.argmax(dim=1))
            all_labels.append(batch["label"].cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    accuracy = (all_preds == all_labels).float().mean().item()

    num_classes = max(int(all_labels.max().item()), int(all_preds.max().item())) + 1
    class_totals = torch.bincount(all_labels, minlength=num_classes)
    class_correct = torch.bincount(all_labels[all_preds == all_labels], minlength=num_classes)
    present = class_totals > 0
    balanced_accuracy = (class_correct[present].float() / class_totals[present].float()).mean().item()

    base_ds = val_loader.dataset.dataset if isinstance(val_loader.dataset, Subset) else val_loader.dataset
    label_names = getattr(base_ds, "label_names", None)
    per_class_accuracy = {
        (label_names.get(class_id, str(class_id)) if label_names is not None else str(class_id)): (
            class_correct[class_id].float() / class_totals[class_id].float()
        ).item()
        for class_id in torch.nonzero(present, as_tuple=False).squeeze(1).tolist()
    }

    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "per_class_accuracy": per_class_accuracy,
    }

    if getattr(base_ds, "task", None) == KWS:
        pred_pos = all_preds == KWS_POSITIVE_LABEL
        true_pos = all_labels == KWS_POSITIVE_LABEL
        tp = (pred_pos & true_pos).sum().item()
        fp = (pred_pos & ~true_pos).sum().item()
        fn = (~pred_pos & true_pos).sum().item()
        tn = (~pred_pos & ~true_pos).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        neg_mask = all_labels == KWS_NEGATIVE_LABEL
        bg_mask = all_labels == KWS_BACKGROUND_LABEL
        neg_total = neg_mask.sum().item()
        bg_total = bg_mask.sum().item()
        far_negative = (pred_pos & neg_mask).sum().item() / neg_total if neg_total > 0 else 0.0
        far_background = (pred_pos & bg_mask).sum().item() / bg_total if bg_total > 0 else 0.0

        metrics["kws"] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "far": far,
            "frr": frr,
            "far_negative": far_negative,
            "far_background": far_background,
        }

    return metrics