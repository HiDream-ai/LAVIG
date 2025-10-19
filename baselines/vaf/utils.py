import math
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional, Unpack
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, repeat_kv, apply_rotary_pos_emb
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention


# Adaptation for InternVL3.5
class AttnAdapter4InternVL35(Qwen3Attention):

    def __init__(self, config: Qwen3Config, layer_idx: int, alpha: float, beta: float):
        super().__init__(config, layer_idx)
        self.enh_para = 1 + alpha
        self.sup_para = 1 - beta

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_len = hidden_states.size(1)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        sys_lens = kwargs.get("system_prompt_length").tolist()
        img_lens = kwargs.get("image_prompt_length").tolist()

        if q_len != 1:
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len] = self.enh_para * attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len]
                attn_weights[id, :, sys_len+img_len:, :sys_len] = self.sup_para * attn_weights[id, :, sys_len+img_len:, :sys_len]
        else:
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, :, sys_len:sys_len+img_len] = self.enh_para * attn_weights[id, :, :, sys_len:sys_len+img_len]
                attn_weights[id, :, :, :sys_len] = self.sup_para * attn_weights[id, :, :, :sys_len]
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


def vaf_renew_internvl(model, **kwargs):
    alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 0.15
    beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
    layer_lower_bound = kwargs.get("layer_lower_bound") if kwargs.get("layer_lower_bound") is not None else 10
    layer_upper_bound = kwargs.get("layer_upper_bound") if kwargs.get("layer_upper_bound") is not None else 16

    for i, layer in enumerate(model.model.language_model.layers):
        if i >= layer_lower_bound and i < layer_upper_bound:
            attn_adap = AttnAdapter4InternVL35(layer.self_attn.config, i, alpha, beta).to(torch.bfloat16).to(model.device)
            attn_adap.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attn_adap
            print(f"Successfully Update Qwen3Attention {i} for VAF!")
            
    return model


# Adaptation for Qwen3-VL
class AttnAdapter4Qwen3VL(Qwen3VLTextAttention):

    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int, alpha: float, beta: float):
        super().__init__(config, layer_idx)
        self.enh_para = 1 + alpha
        self.sup_para = 1 - beta

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_len = hidden_states.size(1)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        sys_lens = kwargs.get("system_prompt_length").tolist()
        img_lens = kwargs.get("image_prompt_length").tolist()

        if q_len != 1:
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len] = self.enh_para * attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len]
                attn_weights[id, :, sys_len+img_len:, :sys_len] = self.sup_para * attn_weights[id, :, sys_len+img_len:, :sys_len]
        else:
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, :, sys_len:sys_len+img_len] = self.enh_para * attn_weights[id, :, :, sys_len:sys_len+img_len]
                attn_weights[id, :, :, :sys_len] = self.sup_para * attn_weights[id, :, :, :sys_len]
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights
    

def vaf_renew_qwenvl(model, **kwargs):
    alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 0.15
    beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
    layer_lower_bound = kwargs.get("layer_lower_bound") if kwargs.get("layer_lower_bound") is not None else 10
    layer_upper_bound = kwargs.get("layer_upper_bound") if kwargs.get("layer_upper_bound") is not None else 16

    for i, layer in enumerate(model.model.language_model.layers):
        if i >= layer_lower_bound and i < layer_upper_bound:
            attn_adap = AttnAdapter4Qwen3VL(layer.self_attn.config, i, alpha, beta).to(torch.bfloat16).to(model.device)
            attn_adap.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attn_adap
            print(f"Successfully Update Qwen3VLTextAttention {i} for VAF!")
            
    return model