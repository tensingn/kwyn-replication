from types import MethodType

import torch
import torch.fx as fx
import typing as tp
from torch import nn

from src.models.model import KWYNModel, CLAP2022, WAV2VEC
from src.models.trim_wav2vec import compute_wav2vec_effective_sparsity, trim_wav2vec
from src.config.config import LayerConfig, ModelConfig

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
        mask = mask.transpose(1, self.feature_dim).to(x.dtype)
        return x*mask

def mask_hook(model, input, output):
    """
    Hook to mask output of a layer
    """
    return model.mask_module(output)

def make_clap_masks(model: nn.Module, 
                    layers_to_mask: list[LayerConfig],
                    mask_module: nn.Module = MaskModule
                    ) -> nn.Module:
    """
    Model : model to apply masks on
    Layers : Layers to mask outputs. For each layer, the number of features, 
    as well as the index of the feature (in the output) must be specified
    """
    for n, m in model.named_modules():
        if n in [l.name for l in layers_to_mask]:
            layer = next((la for la in layers_to_mask if la.name == n), None)
            num_features = layer.num_features
            feature_dim = layer.feature_dim
            m.mask_module = mask_module(num_features, feature_dim)
            def hook(model, input, output):
                return model.mask_module(output)
            m.register_forward_hook(hook)
    return model

def make_masked_model(model: KWYNModel,
                      model_config: ModelConfig) -> nn.Module:
    if model_config.name == CLAP2022:
        return make_clap_masks(model=model, model_config=model_config)
    elif model_config.name == WAV2VEC:
        return make_wav2vec_masks(model=model, layer_stop_idx=model_config.layer_stop_idx)

def make_clap_masks(model: KWYNModel, 
                    model_config: ModelConfig,
                    ) -> nn.Module:
    for l in model_config.layers_to_mask:
        num_features = l.num_features
        layer = model.get_submodule(l.name)
        layer.mask_module = MaskModule(num_features=num_features, feature_dim=l.feature_dim)
        layer.register_forward_hook(mask_hook)

    return model

def _get_executed_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    traced = fx.symbolic_trace(model)
    return [
        (node.target, model.get_submodule(node.target))
        for node in traced.graph.nodes
        if node.op == "call_module"
    ]

def _wav2vec_masked_conv_forward(self, x, length,):
    """
    Args:
        x (Tensor): Shape: ``[batch, in_channels, in_frame]``.
        length (Tensor or None, optional): Shape ``[batch, ]``.
    Returns:
        Tensor: Shape ``[batch, out_channels, out_frames]``.
        Optional[Tensor]: Shape ``[batch, ]``.
    """
    x = self.conv(x)
    if self.layer_norm is not None:
        x = self.layer_norm(x)
    x = nn.functional.gelu(x)

    if hasattr(self, 'mask_module'):
        x = self.mask_module(x)
    if length is not None:
        length = torch.div(length - self.kernel_size, self.stride, rounding_mode="floor") + 1
        # When input length is 0, the resulting length can be negative. So fix it here.
        length = torch.max(torch.zeros_like(length), length)
    return x, length

def _wav2vec_masked_mha_forward(self,
                                x,
                                attention_mask = None,
                                position_bias = None,key_padding_mask = None,
                                ):
        """
        Args:
            x (Tensor): shape: ``[batch_size, sequence_length, embed_dim]``.
            attention_mask (Tensor or ``None``, optional):
                shape: ``[batch_size, 1, sequence_length, sequence_length]``
            position_bias: Not used. Only for the compatibility with :py:class:`WavLMSelfAttention`.
            key_padding_mask (Tensor or ``None``): Not used. Only for the compatibility with
                :py:class:`WavLMSelfAttention`.
        Returns:
            (Tensor, ``None``): The resulting attention output and ``None`` (necessary for compatibility
                with :py:class:`WavLMSelAttention`).
                Attention output shape: ``[batch, sequence_length, embed_dim]``.
        """
        if x.ndim != 3 or x.shape[2] != self.embed_dim:
            raise ValueError(
                f"The expected input shape is (batch, sequence, embed_dim=={self.embed_dim}). " f"Found {x.shape}."
            )
        batch_size, length, embed_dim = x.size()
        if attention_mask is not None:
            shape_ = (batch_size, 1, length, length)
            if attention_mask.size() != shape_:
                raise ValueError(f"The expected attention mask shape is {shape_}. " f"Found {attention_mask.size()}.")

        shape = (batch_size, length, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(*shape).transpose(2, 1)  # B, nH, L, Hd
        k = self.k_proj(x).view(*shape).transpose(2, 1)  # B, nH, L, Hd
        v = self.v_proj(x).view(*shape).transpose(2, 1)  # B, nH, L, Hd
        dropout = self.dropout if self.training else 0.0
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=dropout, is_causal=False
        )
        if hasattr(self, 'mask_module'):
            attn_output = self.mask_module(attn_output)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, -1, self.num_heads * self.head_dim)
        output = self.out_proj(attn_output)
        return output, None  # Necessary for compatibility with WavLMSelAttention

def _wav2vec_masked_ffn_forward(self, x):
    """
    Args:
        x (Tensor): shape: `(batch, sequence_length, io_features)`
    Returns:
        x (Tensor): shape: `(batch, sequence_length, io_features)`
    """
    x = self.intermediate_dense(x)
    x = torch.nn.functional.gelu(x)
    x = self.intermediate_dropout(x)
    if hasattr(self, 'mask_module'):
        x=self.mask_module(x)
    
    x = self.output_dense(x)
    x = self.output_dropout(x)
    return x

def make_wav2vec_masks(model: nn.Module, 
                       mask_module: nn.Module = MaskModule,  
                       exclude_layers: tp.List[str]=[], 
                       layer_stop_idx: int=-1,
                       allowlist: tp.Optional[tp.List[str]]=None, 
                       )->nn.Module:
    layer_idx=0
    for n, m in model.named_modules():
        if n in exclude_layers:
            continue
        if allowlist is not None and (n not in allowlist):
            continue
        if 'conv_layers' in n:
            if n.split('.')[-2]=='conv_layers':
                m.mask_module = mask_module(m.conv.weight.shape[0])
                m.forward = MethodType(_wav2vec_masked_conv_forward, m)
        if n.endswith('feed_forward'):
            m.mask_module = mask_module(m.intermediate_dense.weight.shape[0], feature_dim=-1)
            m.forward = MethodType(_wav2vec_masked_ffn_forward, m)
        if n.endswith('attention'):
            m.mask_module = mask_module(m.num_heads)
            m.forward = MethodType(_wav2vec_masked_mha_forward, m)  
            layer_idx+=1
            if (layer_stop_idx!=-1) and (layer_idx>=layer_stop_idx):
                break
    return model


def compute_effective_sparsity(model: KWYNModel) -> dict:
    """Compute exact post-trim parameter count and sparsity without mutating the model."""
    if model.foundation_model_name == WAV2VEC:
        return compute_wav2vec_effective_sparsity(model)
    raise NotImplementedError(
        f"Effective sparsity estimation is not implemented for {model.foundation_model_name!r}"
    )


def trim_model(model: KWYNModel, trimmable_layers: tp.Optional[list[LayerConfig]] = None):
    if model.foundation_model_name == WAV2VEC:
        return trim_wav2vec(model)
    if trimmable_layers is None:
        raise ValueError("trimmable_layers is required for non-wav2vec models")
    executed = _get_executed_modules(model)
    executed_names = [name for name, _ in executed]

    for l in trimmable_layers:
        layer = model.get_submodule(l.name)
        if not hasattr(layer, "mask_module"):
            continue

        idx = executed_names.index(l.name) if l.name in executed_names else -1
        previous_layer = executed[idx - 1][1] if idx > 0 else None
        next_layer = executed[idx + 1][1] if 0 <= idx < len(executed) - 1 else None

        trimmed_out_features = layer.mask_module.masked_indexes
        num_features = layer.mask_module.num_features
        kept_out_features = [feat for feat in range(num_features) if feat not in trimmed_out_features]
        if not kept_out_features:
            kept_out_features = [int(layer.mask_module.mask.argmax().item())]

        layer.kept_out_features = kept_out_features
        if previous_layer is not None:
            previous_layer.kept_out_features = kept_out_features
        if next_layer is not None:
            next_layer.kept_in_features = kept_out_features

        delattr(layer, "mask_module")
        layer._forward_hooks = tp.OrderedDict()

    for _, m in model.named_modules():
        if hasattr(m, "kept_in_features"):
            kept_in = m.kept_in_features
            m.weight = nn.Parameter(m.weight.detach()[:, kept_in], requires_grad=m.weight.requires_grad)
            if hasattr(m, "in_channels"):
                m.in_channels = len(kept_in)
            if hasattr(m, "in_features"):
                m.in_features = len(kept_in)
            delattr(m, "kept_in_features")
        if hasattr(m, "kept_out_features"):
            kept_out = m.kept_out_features
            m.weight = nn.Parameter(m.weight.detach()[kept_out], requires_grad=m.weight.requires_grad)
            if hasattr(m, "bias") and m.bias is not None:
                m.bias = nn.Parameter(m.bias.detach()[kept_out], requires_grad=m.bias.requires_grad)
            if hasattr(m, "running_mean") and m.running_mean is not None:
                m.running_mean = m.running_mean[kept_out]
            if hasattr(m, "running_var") and m.running_var is not None:
                m.running_var = m.running_var[kept_out]
            if hasattr(m, "out_channels"):
                m.out_channels = len(kept_out)
            if hasattr(m, "out_features"):
                m.out_features = len(kept_out)
            if hasattr(m, "num_features"):
                m.num_features = len(kept_out)
            delattr(m, "kept_out_features")
    return model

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