# -----------------------------------------------------------------------------
# The following code is derived from a repository licensed under the Apache-2.0 License.
#
# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -----------------------------------------------------------------------------

import torch
from torch import nn
from typing import Callable, Optional, Tuple
from transformers.cache_utils import Cache
from transformers.processing_utils import Unpack
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.phi3.modeling_phi3 import Phi3Attention, eager_attention_forward, apply_rotary_pos_emb


class PhiQKVSplitAttention(Phi3Attention):
    def __quant_convert__(
        self,
        config,
        **kwargs,
    ):
        self.config = config
        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        self._has_bias = self.qkv_proj.bias is not None

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=self._has_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=self._has_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=self._has_bias,
        )

        self._initialize_parameters()

    def _initialize_parameters(self):
        q_dim = self.config.num_attention_heads * self.head_dim
        kv_dim = self.config.num_key_value_heads * self.head_dim

        self.q_proj.weight.data = self.qkv_proj.weight.data[:q_dim, ...]
        self.k_proj.weight.data = self.qkv_proj.weight.data[q_dim:q_dim + kv_dim, ...]
        self.v_proj.weight.data = self.qkv_proj.weight.data[q_dim + kv_dim:, ...]

        if self._has_bias:
            self.q_proj.bias.data = self.qkv_proj.bias.data[:q_dim]
            self.k_proj.bias.data = self.qkv_proj.bias.data[q_dim:q_dim + kv_dim]
            self.v_proj.bias.data = self.qkv_proj.bias.data[q_dim + kv_dim:]

        del self.qkv_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        *,
        past_key_values: Optional[Cache] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        cache = past_key_values if past_key_values is not None else past_key_value
        if cache is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, cache_kwargs)

        if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
            attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
        else:
            attention_interface: Callable = eager_attention_forward
            if self.config._attn_implementation != "eager":
                if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
                    print(
                        "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                        'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                    )
                else:
                    attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        sliding_window = getattr(self.config, "sliding_window", None)
        if sliding_window is not None and "sliding_window" not in kwargs:
            kwargs["sliding_window"] = sliding_window

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights
