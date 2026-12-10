import torch
from torch import nn
from transformers.models.phi3.modeling_phi3 import Phi3Attention


class PhiQKVSplitAttention(Phi3Attention):
    def __quant_convert__(self, config, **kwargs):
        qkv = self._modules.pop("qkv_proj")
        self.config = config
        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        q_dim = config.num_attention_heads * self.head_dim
        kv_dim = config.num_key_value_heads * self.head_dim
        has_bias = qkv.bias is not None

        self.q_proj = nn.Linear(config.hidden_size, q_dim, bias=has_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=has_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=has_bias)

        self.q_proj.weight.data = qkv.weight.data[:q_dim].clone()
        self.k_proj.weight.data = qkv.weight.data[q_dim:q_dim + kv_dim].clone()
        self.v_proj.weight.data = qkv.weight.data[q_dim + kv_dim:].clone()

        if has_bias:
            self.q_proj.bias.data = qkv.bias.data[:q_dim].clone()
            self.k_proj.bias.data = qkv.bias.data[q_dim:q_dim + kv_dim].clone()
            self.v_proj.bias.data = qkv.bias.data[q_dim + kv_dim:].clone()

    def qkv_proj(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)),
            dim=-1,
        )
