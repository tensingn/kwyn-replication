import typing as tp
import torch
from torch import nn

from src.models.masked import MaskModule

def gather_masks(masked_model: nn.Module
                 ) -> tp.Dict[str, nn.Parameter]:
    masks = {}
    for n, m in masked_model.named_modules():
        if isinstance(m, MaskModule):
            masks[n] = m.mask
    return masks

class SparsityLoss(nn.Module):
    def __init__(self, 
                 target: float = 0.5, 
                 power: int = 2 
                 ) -> None:
        super().__init__()
        self.target = target 
        self.power = power
        
    def forward(self, masked_model: nn.Module)-> float:
        """
        Note that this loss is applied to the model itself, NOT its output
        """
        masks = gather_masks(masked_model)
        if not len(masks.keys()):
            return torch.tensor(0.)
        loss = 0
        for mask in masks.values():
            loss = loss+(torch.mean(torch.sigmoid(mask))/len(masks))
        loss = (loss-(1-self.target))**(self.power)
        return loss