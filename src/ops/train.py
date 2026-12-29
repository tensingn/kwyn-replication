import torch
import wandb
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm.auto import tqdm

from src.models.loss import SparsityLoss
from src.models.model import KWYNModel
from src.ops.device import device
from src.ops.eval import eval
from src.models.masked import compute_effective_sparsity, trim_model
from src.config.config import Config

class Trainer():
    def __init__(self, config: Config):
        self.config = config

    def fit(
            self, 
            train_loader: DataLoader, 
            val_loader: DataLoader,
            model: KWYNModel,
            epochs: int,
            learning_rate: float,
            sparsity_loss_weight: int,
            target_sparsity: float):

        model.to(device)

        for name, param in model.foundation_model.named_parameters():
            if "mask_module" not in name:
                param.requires_grad = False

        total_params = sum(p.numel() for p in model.parameters())
        # trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # frozen_params = total_params - trainable_params

        # print(f"Total parameters:     {total_params:,}")
        # print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        # print(f"Frozen parameters:    {frozen_params:,}")

        optimizer = make_optimizer(
                        model=model, 
                        learning_rate=learning_rate, )

        loss_function = nn.CrossEntropyLoss()
        sparsity_loss = SparsityLoss(target=target_sparsity)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        for e in range(epochs):
            model.train()
            model.foundation_model.eval()
            total_loss_this_epoch = torch.zeros((), device=device)
            regular_loss_this_epoch = torch.zeros((), device=device)
            sparsity_loss_this_epoch = torch.zeros((), device=device)
            for batch in tqdm(train_loader, desc=f"Training epoch: {e}"):
                x = batch["x"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                    regular_loss_value = loss_function(logits, labels)
                sparsity_loss_value = (sparsity_loss_weight * sparsity_loss(model)).to(device)
                total_loss = regular_loss_value.float() + sparsity_loss_value

                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss_this_epoch += total_loss.detach()
                regular_loss_this_epoch += regular_loss_value.detach()
                sparsity_loss_this_epoch += sparsity_loss_value.detach()

            val_metrics = eval(model, val_loader, e)
            log_dict = {
                "epoch": e,
                "train/total_loss": total_loss_this_epoch.item(),
                "train/regular_loss": regular_loss_this_epoch.item(),
                "train/sparsity_loss": sparsity_loss_this_epoch.item(),
                "val/accuracy": val_metrics["accuracy"],
                "val/balanced_accuracy": val_metrics["balanced_accuracy"],
            }
            if len(val_metrics["per_class_accuracy"]) <= 10:
                for class_name, class_acc in val_metrics["per_class_accuracy"].items():
                    log_dict[f"val/class_acc/{class_name}"] = class_acc
            if "kws" in val_metrics:
                for metric_name, metric_value in val_metrics["kws"].items():
                    log_dict[f"val/{metric_name}"] = metric_value
            try:
                sparsity_stats = compute_effective_sparsity(model)
            except NotImplementedError:
                pass
            else:
                log_dict["train/effective_sparsity_pct"] = sparsity_stats["sparsity_pct"]
                log_dict["train/projected_trimmed_params"] = sparsity_stats["trimmed_params"]
            wandb.log(log_dict, step=e)
            # trim_model(model=model, trimmable_layers=next((m.layers_to_mask for m in self.config.models if m.name == model.foundation_model_name)))
            # trimmed_param_count = sum([p.numel() for p in model.parameters()])
            # print(f"Trimmed model parameters: {trimmed_param_count}; Sparsity: {(1 - (trimmed_param_count/total_params))*100}")


def make_optimizer(
    model: nn.Module, 
    learning_rate: float
    ) -> Adam:
    params = []
    mask_params = {"name": "masks", "params":[]}
    for n, m in model.named_modules():
        if hasattr(m, "mask_module"):
            mask_params["params"]+=list(m.mask_module.parameters())
    if len(mask_params["params"]):
        params.append(mask_params)
    params.append({"params":list(model.head.parameters()), 
             "name": "head"})
    return Adam(params, lr=learning_rate, betas=[.9, .999])