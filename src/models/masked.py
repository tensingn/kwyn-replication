import torch
import typing as tp
from torch import nn

from src.models.model import KWYNModel
from src.config.config import LayerConfig

def _unsqueeze_as(x: torch.Tensor, target: torch.Tensor
                  ) -> torch.Tensor:
    """
    Add dimensions to x to match number of dimensions of target
    """
    for _ in range(target.dim()-x.dim()):
        x=x.unsqueeze(-1)
    return x

class MaskModule(nn.Module):
    def __init__(self, num_features: int, feature_dim: int=1)->None:
        """
        Learnable mask module. 
        
        args:
        num_features (int): Number of features (e.g. convolutional channels, attention heads, ...) of the input
        feature_dim (int): Feature dimension of the input
        """
        super().__init__()
        self.feature_dim=feature_dim
        self.num_features=num_features
        self.mask = nn.Parameter(torch.ones(1, num_features))
    
    @property
    def binary_mask(self):
        _bin_mask = torch.round(torch.sigmoid(self.mask)) # Quantize mask values
        bin_mask = self.mask + (_bin_mask-self.mask).detach() # Bypass rounding operator during backward
        return bin_mask
    
    @property
    def masked_indexes(self):
        return torch.where(self.binary_mask==0)[-1].tolist()

    @property
    def num_masked_features(self):
        return int(self.num_features-self.binary_mask.sum().item())
    
    def set_mask(self, indexes: tp.List[str], keep: bool=False
                 )-> None:
        if keep:
            self.mask.data = torch.zeros_like(self.mask.data)
            self.mask.data[:, indexes]=1.
        else:
            self.mask.data[:, indexes]=0.
    
    def reset_mask(self):
        self.mask.data = torch.ones_like(self.mask.data)
        
    def forward(self, x: torch.Tensor)->torch.Tensor:
        mask = _unsqueeze_as(self.binary_mask, x)
        mask = mask.transpose(1, self.feature_dim)
        return x*mask

def mask_hook(model, output):
    """
    Hook to mask output of a layer
    """
    return model.mask_module(output)

def make_masked_model(model: KWYNModel, 
                    layers_to_mask: list[LayerConfig],
                    ) -> nn.Module:

    for l in layers_to_mask:
        num_features = l.num_features
        layer = model.get_submodule(l.name)
        layer.mask_module = MaskModule(num_features=num_features, feature_dim=1)
        layer.register_forward_hook(mask_hook)

    return model