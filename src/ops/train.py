import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm.auto import tqdm

from src.models.loss import SparsityLoss
from src.models.model import KWYNModel
from src.ops.device import device
from src.ops.eval import eval
from src.models.masked import trim_model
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
            target_sparsity: float,
            freeze_fm: bool):

        model.to(device)

        if freeze_fm:
            for param in model.foundation_model.parameters():
                param.requires_grad = False

        total_params = sum(p.numel() for p in model.parameters())
        # trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # frozen_params = total_params - trainable_params

        # print(f"Total parameters:     {total_params:,}")
        # print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        # print(f"Frozen parameters:    {frozen_params:,}")

        optimizer = Adam(
                        params=model.parameters(),
                        lr=learning_rate)
        loss_function = nn.CrossEntropyLoss()
        sparsity_loss = SparsityLoss(target=target_sparsity)

        for e in range(epochs):
            model.train()
            total_loss_this_epoch = 0
            regular_loss_this_epoch = 0
            sparsity_loss_this_epoch = 0
            for batch in tqdm(train_loader, desc=f"Training epoch: {e}"):
                x = batch["x"].to(device)
                labels = batch["label"].to(device)

                logits = model(x)

                model.zero_grad()
                total_loss = loss_function(logits, labels) + (sparsity_loss_weight * sparsity_loss(model))
                regular_loss_value = loss_function(logits, labels)
                sparsity_loss_value = (sparsity_loss_weight * sparsity_loss(model))
                total_loss.backward()
                optimizer.step()

                total_loss_this_epoch += total_loss.item()
                regular_loss_this_epoch += regular_loss_value.item()
                sparsity_loss_this_epoch += sparsity_loss_value.item()

            print(f"epoch: {e}; total loss: {total_loss_this_epoch}")
            print(f"epoch: {e}; regular loss: {regular_loss_this_epoch}")
            print(f"epoch: {e}; sparsity loss: {sparsity_loss_this_epoch}")
            eval(model, val_loader, e)
            trim_model(model=model, trimmable_layers=next((m.layers_to_mask for m in self.config.models if m.name == model.foundation_model_name)))
            trimmed_param_count = sum([p.numel() for p in model.parameters()])
            print(f"Trimmed model parameters: {trimmed_param_count}; Sparsity: {(1 - (trimmed_param_count/total_params))*100}")
