import typing as tp
from types import MethodType

import torch
import torch.nn as nn

from .utils import *
    
def _wav2vec_mha_layertrim_forward(self,
                            x,
                            attention_mask = None,
                            position_bias = None,key_padding_mask = None):
        if x.ndim != 3 or x.shape[2] != self.embed_dim:
            raise ValueError(
                f"The expected input shape is (batch, sequence, embed_dim=={self.embed_dim}). " f"Found {x.shape}."
            )
        batch_size, length, embed_dim = x.size()
        bias = self.out_bias
        if bias is None:
            return torch.zeros_like(x), None
        bias: torch.Tensor = bias.data.unsqueeze(0).unsqueeze(0)
        output = bias.repeat(batch_size, length, 1) # B, L, E
        return output, None
    
def _wav2vec_ffn_layertrim_forward(self, x):
    x = torch.zeros_like(x)
    if self.out_bias is not None:
        bias = self.out_bias.unsqueeze(0).unsqueeze(0)
        x += bias
    x = self.output_dropout(x)
    return x

def _handle_attn_layer_trimming(attention_module: nn.Module)-> nn.Module:
    attention_module.out_bias = attention_module.out_proj.bias
    delattr(attention_module, 'q_proj')
    delattr(attention_module, 'k_proj')
    delattr(attention_module, 'v_proj')
    delattr(attention_module, 'out_proj')
    attention_module.forward = MethodType(_wav2vec_mha_layertrim_forward, attention_module)
    return attention_module

def _handle_ffn_layer_trimming(ffn_module: nn.Module)->nn.Module:
    ffn_module.out_bias = ffn_module.output_dense.bias
    delattr(ffn_module, 'intermediate_dense')
    delattr(ffn_module, 'intermediate_dropout')
    delattr(ffn_module, 'output_dense')
    ffn_module.forward = MethodType(_wav2vec_ffn_layertrim_forward, ffn_module)
    return ffn_module

def _trim_attention(attention_module: nn.Module
                   )->nn.Module:
    if not hasattr(attention_module, 'mask_module'):
        return attention_module
    mask = attention_module.mask_module.binary_mask.squeeze()
    if torch.sum(mask).item()==0:
        print('Attn layer Trimming')
        return _handle_attn_layer_trimming(attention_module)
    kept_heads = [x[0] for x in torch.argwhere(mask==1).tolist()]
    num_heads = len(mask)
    remaining_heads = torch.count_nonzero(mask)
    embed_dim = attention_module.q_proj.weight.shape[0]
    head_size = embed_dim//num_heads
    
    def compute_head_indexes(head: int):
        return [(head*head_size)+idx for idx in range(head_size)]
    kept_indexes = []
    
    for m in kept_heads:
        kept_indexes+=compute_head_indexes(m)
        
    attention_module.q_proj.kept_out_nodes=kept_indexes
    trim_weight_bias(attention_module.q_proj)
    attention_module.k_proj.kept_out_nodes=kept_indexes
    trim_weight_bias(attention_module.k_proj)
    attention_module.v_proj.kept_out_nodes=kept_indexes
    trim_weight_bias(attention_module.v_proj)
    attention_module.out_proj.kept_in_nodes=kept_indexes
    trim_weight_bias(attention_module.out_proj)
    attention_module.num_heads = int(remaining_heads.item())
    
    return attention_module

def _trim_feedforward(feedforward_module: nn.Module)->nn.Module:
    if not hasattr(feedforward_module, 'mask_module'):
        return feedforward_module
    mask = feedforward_module.mask_module.binary_mask.squeeze()
    if torch.sum(mask).item()==0:
        print('FFN Layer Trimming')
        return _handle_ffn_layer_trimming(feedforward_module)
    kept_indexes = [x[0] for x in torch.argwhere(mask==1).tolist()]
    feedforward_module.intermediate_dense.kept_out_nodes = kept_indexes
    feedforward_module.output_dense.kept_in_nodes = kept_indexes
    trim_weight_bias(feedforward_module.intermediate_dense)
    trim_weight_bias(feedforward_module.output_dense)
    return feedforward_module

def _trim_conv(conv_module: nn.Module)->nn.Module:
    trim_weight_bias(conv_module.conv)
    return conv_module

def _get_wav2vec_prefix(wav2vec: nn.Module) -> str:
    if hasattr(wav2vec, "foundation_model") and hasattr(wav2vec.foundation_model, "wav2vec"):
        _name = "foundation_model.wav2vec"
    elif hasattr(wav2vec, "foundation_model"):
        _name = "foundation_model"
    elif hasattr(wav2vec, "wav2vec"):
        _name = "wav2vec"
    else:
        _name = ""
    return f"{_name}." if _name else ""


@torch.no_grad()
def compute_wav2vec_effective_sparsity(wav2vec: nn.Module) -> dict:
    """Compute exact post-trim parameter count and sparsity without mutating the model.

    Mirrors ``trim_wav2vec`` layer by layer (attention heads, FFN hidden units,
    coupled conv layers 1..5 -> 2..6, and deleted ``mask_module`` parameters).
    """
    prefix = _get_wav2vec_prefix(wav2vec)
    total_params = sum(p.numel() for p in wav2vec.parameters())
    removed = 0

    conv_kept_out: dict[int, int] = {}
    conv_blocks = set()
    for conv_block in range(1, 6):
        cur_block_name = f"{prefix}feature_extractor.conv_layers.{conv_block}"
        cur_block = sequential_getattr(wav2vec, cur_block_name)
        if not hasattr(cur_block, "mask_module"):
            continue
        mask = cur_block.mask_module.binary_mask.squeeze()
        kept_out = max(1, int(torch.count_nonzero(mask).item()))
        conv_kept_out[conv_block] = kept_out
        conv_blocks.add(cur_block_name)

    # Mirror coupled conv channel trimming across conv_layers 1..6.
    for conv_idx in range(1, 7):
        conv_layer = sequential_getattr(wav2vec, f"{prefix}feature_extractor.conv_layers.{conv_idx}.conv")
        orig_out, orig_in_per_group = conv_layer.weight.shape[0], conv_layer.weight.shape[1]
        kernel_numel = conv_layer.weight[0, 0].numel()
        new_out = conv_kept_out.get(conv_idx, orig_out)
        new_in_per_group = conv_kept_out.get(conv_idx - 1, orig_in_per_group)
        orig_params = conv_layer.weight.numel() + (conv_layer.bias.numel() if conv_layer.bias is not None else 0)
        new_params = new_out * new_in_per_group * kernel_numel + (new_out if conv_layer.bias is not None else 0)
        removed += orig_params - new_params

    skip_mask_delete = {
        f"{prefix}feature_extractor.conv_layers.0",
        f"{prefix}feature_extractor.conv_layers.6",
    }
    for n, m in wav2vec.named_modules():
        if not hasattr(m, "mask_module"):
            continue
        if n in skip_mask_delete:
            continue

        if n in conv_blocks:
            removed += sum(p.numel() for p in m.mask_module.parameters())
        elif "attention" in n:
            mask = m.mask_module.binary_mask.squeeze()
            kept_heads = int(torch.count_nonzero(mask).item())
            orig_attn = sum(
                p.numel()
                for proj in (m.q_proj, m.k_proj, m.v_proj, m.out_proj)
                for p in proj.parameters()
            )
            if kept_heads == 0:
                new_attn = m.out_proj.bias.numel() if m.out_proj.bias is not None else 0
            else:
                embed_dim = m.q_proj.weight.shape[0]
                head_size = embed_dim // len(mask)
                kept_dim = kept_heads * head_size
                new_attn = 0
                for proj in (m.q_proj, m.k_proj, m.v_proj):
                    new_attn += kept_dim * proj.weight.shape[1]
                    if proj.bias is not None:
                        new_attn += kept_dim
                new_attn += m.out_proj.weight.shape[0] * kept_dim
                if m.out_proj.bias is not None:
                    new_attn += m.out_proj.bias.numel()
            removed += orig_attn - new_attn
            removed += sum(p.numel() for p in m.mask_module.parameters())
        elif "feed_forward" in n:
            mask = m.mask_module.binary_mask.squeeze()
            kept_dim = int(torch.count_nonzero(mask).item())
            orig_ffn = sum(
                p.numel()
                for proj in (m.intermediate_dense, m.output_dense)
                for p in proj.parameters()
            )
            if kept_dim == 0:
                new_ffn = m.output_dense.bias.numel() if m.output_dense.bias is not None else 0
            else:
                new_ffn = kept_dim * m.intermediate_dense.weight.shape[1]
                if m.intermediate_dense.bias is not None:
                    new_ffn += kept_dim
                new_ffn += m.output_dense.weight.shape[0] * kept_dim
                if m.output_dense.bias is not None:
                    new_ffn += m.output_dense.bias.numel()
            removed += orig_ffn - new_ffn
            removed += sum(p.numel() for p in m.mask_module.parameters())
        else:
            raise ValueError(n)

    trimmed_params = total_params - removed
    sparsity = 1.0 - (trimmed_params / total_params) if total_params > 0 else 0.0
    return {
        "untrimmed_params": total_params,
        "trimmed_params": trimmed_params,
        "sparsity": sparsity,
        "sparsity_pct": 100.0 * sparsity,
    }


def trim_wav2vec(wav2vec: nn.Module)->nn.Module:
    prefix = _get_wav2vec_prefix(wav2vec)

    conv_layers = []
    for conv_block in range(1, 6):
        cur_block = f"{prefix}feature_extractor.conv_layers.{conv_block}"
        cur_layer = f"{prefix}feature_extractor.conv_layers.{conv_block}.conv"
        next_layer = f"{prefix}feature_extractor.conv_layers.{conv_block+1}.conv"
        mask = sequential_getattr(wav2vec, cur_block+'.mask_module.binary_mask').squeeze()
        kept_indexes = [x[0] for x in torch.argwhere(mask==1).tolist()]
        if not kept_indexes:
            raw_mask = sequential_getattr(wav2vec, cur_block+'.mask_module.mask')
            kept_indexes = [int(raw_mask.argmax().item())]
        sequential_setattr(wav2vec, cur_layer+'.kept_out_nodes', kept_indexes)
        sequential_setattr(wav2vec, next_layer+'.kept_in_nodes', kept_indexes)
        conv_layers.append(cur_layer)
    for n, m in wav2vec.named_modules():
        if hasattr(m, 'mask_module'):
            if n==f"{prefix}feature_extractor.conv_layers.0":
                continue
            if n==f"{prefix}feature_extractor.conv_layers.6":
                trimmed_m = _trim_conv(m)
                sequential_setattr(wav2vec, n, trimmed_m)
                continue
            if n+'.conv' in conv_layers:
                trimmed_m = _trim_conv(m)
            elif 'attention' in n:
                trimmed_m = _trim_attention(m)
            elif 'feed_forward' in n:
                trimmed_m = _trim_feedforward(m)
            else:
                raise ValueError(n)
            sequential_setattr(wav2vec, n, trimmed_m)
            sequential_delattr(wav2vec, n+'.mask_module')
    remove_all_hooks(wav2vec, 
                      denylist=[f"{prefix}feature_extractor.conv_layers.0", 
                                f"{prefix}feature_extractor.conv_layers.6"])
    return wav2vec

def update_wav2vec_forward(wav2vec: nn.Module)->nn.Module:
    for n, m in wav2vec.named_modules():
        if n.endswith('attention'):
            old_w_shape = m.q_proj.out_features
            new_w_shape = m.q_proj.weight.shape[0]
            if new_w_shape==0:
                m = _handle_attn_layer_trimming(m)
                sequential_setattr(wav2vec, n, m)            
            else:
                old_n_heads = m.num_heads
                head_dim = old_w_shape//old_n_heads
                new_num_heads = new_w_shape//head_dim
                m.num_heads = new_num_heads
                sequential_setattr(wav2vec, n, m)  
        elif n.endswith('feed_forward'):
            if m.intermediate_dense.weight.shape[0]==0:
                _ = _handle_ffn_layer_trimming(m)
                sequential_setattr(wav2vec, n, m) 
    return wav2vec 
