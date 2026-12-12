import torch
import torch.fx as fx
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

def mask_hook(model, input, output):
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

def trim_model(model: KWYNModel, trimmable_layers: list[LayerConfig]):
    current_layers, previous_layers, next_layers = [], [], []
    for l in trimmable_layers:
        layer = model.get_submodule(l.name)
        _, previous_layer = get_prev_executed_layer(model, l.name)
        _, next_layer = get_next_executed_layer(model, l.name)

        if hasattr(layer, "mask_module"):
            trimmed_out_features = layer.mask_module.masked_indexes
            num_features = layer.mask_module.num_features
            kept_out_features = [feat for feat in range(num_features) if feat not in trimmed_out_features] # feature that will not be trimmed
            layer.kept_out_features = kept_out_features

            delattr(layer, "mask_module") # Delete mask
            layer._forward_hooks = tp.OrderedDict() # remove hook

            current_layers.append(layer)
            previous_layers.append(previous_layer)
            next_layers.append(next_layer)
        
    for current_layer, previous_layer, next_layer in zip(current_layers, previous_layers, next_layers):
        if hasattr(current_layer, "mask_module"):
            if previous_layer is not None:
                previous_layer.kept_out_features = current_layer.kept_out_features
            if next_layer is not None:
                next_layer.kept_in_features = current_layer.kept_out_features

    for n, m in model.named_modules():
        if hasattr(m, "kept_in_features"):
            m.weight.data = m.weight.data[:, m.kept_in_features]
        if hasattr(m, "kept_out_features"):
            m.weight.data = m.weight.data[m.kept_out_features]
            if hasattr(m, "bias") and m.bias is not None:
                m.bias.data = m.bias.data[m.kept_out_features]
            if hasattr(m, "running_mean") and m.running_mean is not None:
                m.running_mean = m.running_mean[m.kept_out_features]
            if hasattr(m, "running_var") and m.running_var is not None:
                m.running_var = m.running_var[m.kept_out_features]

def get_prev_executed_layer(model: nn.Module, target_name: str):
    traced = fx.symbolic_trace(model)
    prev_module = None
    prev_name = None

    for node in traced.graph.nodes:
        if node.op == "call_module":
            if node.target == target_name:
                return prev_name, prev_module
            prev_name = node.target
            prev_module = model.get_submodule(node.target)
            
    return None, None

def get_next_executed_layer(model: nn.Module, target_name: str):
    traced = fx.symbolic_trace(model)
    found_target = False

    for node in traced.graph.nodes:
        if node.op == "call_module":
            if found_target:
                return node.target, model.get_submodule(node.target)
            if node.target == target_name:
                found_target = True
                
    return None, None