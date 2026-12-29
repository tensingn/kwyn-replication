import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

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

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "per_class_accuracy": per_class_accuracy,
    }