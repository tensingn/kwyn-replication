import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.models.model import KWYNModel
from src.ops.device import device

def eval(model: KWYNModel, val_loader: DataLoader, epoch: int) -> float:
    model.eval()

    total = len(val_loader.dataset)
    correct = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for batch in tqdm(val_loader, desc=f"Validation epoch: {epoch}"):
            x = batch["x"].to(device, non_blocking=True)
            outputs = model(x).detach().cpu()
            correct += (outputs.argmax(dim=1) == batch["label"]).sum().item()

    return correct / total