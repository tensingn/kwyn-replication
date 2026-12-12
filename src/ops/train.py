import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm.auto import tqdm

from src.models.loss import SparsityLoss
from src.models.model import KWYNModel

class Trainer():
    def __init__(self):
        pass

    def fit(
            self, 
            train_loader: DataLoader, 
            model: KWYNModel,
            epochs: int,
            learning_rate: float,
            sparsity_loss_weight: int,
            freeze_fm: bool):

        if freeze_fm:
            for param in model.foundation_model.parameters():
                param.requires_grad = False

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        print(f"Total parameters:     {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        print(f"Frozen parameters:    {frozen_params:,}")

        optimizer = Adam(
                        params=model.parameters(),
                        lr=learning_rate)
        loss_function = nn.CrossEntropyLoss()
        sparsity_loss = SparsityLoss()

        for e in range(epochs):
            loss_this_epoch = 0
            for batch in tqdm(train_loader):
                paths = batch["x"]
                labels = batch["y"]
                logits = model(paths)

                optimizer.zero_grad()
                loss = loss_function(logits, labels) + (sparsity_loss_weight * sparsity_loss)
                loss.backward()
                optimizer.step()

                loss_this_epoch += loss.item()

            print(f"epoch: {e}; loss: {loss_this_epoch}")
