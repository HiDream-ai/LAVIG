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

    def __init__(self, config: Qwen3Config, layer_idx: int, global_enh: float, local_enh: float, local_drop_lambda: float, local_moving_window: int, local_moving_step: int):
        super().__init__(config, layer_idx)
        self.global_scale = 1 + global_enh
        self.local_scale = 1 + local_enh
        self.local_drop_lambda = local_drop_lambda
        self.local_moving_window = local_moving_window
        self.local_moving_step = local_moving_step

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
        curr_attn_vis_scores = kwargs.get("curr_attn_vis_scores")

        ma_window, ma_step = self.local_moving_window, self.local_moving_step
        local_enh_cst_step = 10     

        if q_len != 1:
            self.batch_local_enh_cnt = torch.zeros((attn_weights.size(0), local_enh_cst_step+1), dtype=torch.int, device=attn_weights.device)
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len] = self.global_scale * attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len]
        else:
            curr_attn_vis_scores = curr_attn_vis_scores[self.layer_idx, :, :]  # B * Q
            self.batch_local_enh_cnt[:, :-1] = self.batch_local_enh_cnt[:, 1:]
            if curr_attn_vis_scores.size(-1) >= ma_window + ma_step:
                alpha = curr_attn_vis_scores[:, -ma_window:].sum(dim=-1) / curr_attn_vis_scores[:, -(ma_window+ma_step):-ma_window].sum(dim=-1)
                drop_lambda_mask = (alpha < self.local_drop_lambda)
                upper_cnt_mask = (self.batch_local_enh_cnt[:, -1] < 3)
                continue_enh_mask = (self.batch_local_enh_cnt[:, 0] == self.batch_local_enh_cnt[:, -1])
                overall_mask = drop_lambda_mask & upper_cnt_mask & continue_enh_mask
                self.batch_local_enh_cnt[overall_mask, -1] += 1
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, :, sys_len:sys_len+img_len] = self.global_scale * attn_weights[id, :, :, sys_len:sys_len+img_len]
                attn_weights[id, :, :, sys_len:sys_len+img_len] = (self.local_scale ** self.batch_local_enh_cnt[id, -1]) * attn_weights[id, :, :, sys_len:sys_len+img_len]
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


def vluh_renew_internvl(model, **kwargs):
    global_enh = kwargs.get("global_enh") if kwargs.get("global_enh") is not None else 0.1
    local_enh = kwargs.get("local_enh") if kwargs.get("local_enh") is not None else 0.05
    local_drop_lambda = kwargs.get("local_drop_lambda") if kwargs.get("local_drop_lambda") is not None else 0.6
    local_moving_window = kwargs.get("local_moving_window") if kwargs.get("local_moving_window") is not None else 6
    local_moving_step = kwargs.get("local_moving_step") if kwargs.get("local_moving_step") is not None else 6

    for i, layer in enumerate(model.model.language_model.layers):
        attn_adap = AttnAdapter4InternVL35(
            layer.self_attn.config, i, global_enh, local_enh, local_drop_lambda, local_moving_window, local_moving_step
        ).to(torch.bfloat16).to(model.device)
        attn_adap.load_state_dict(layer.self_attn.state_dict())
        layer.self_attn = attn_adap
        print(f"Successfully Update Qwen3Attention {i} for VLUH!")
            
    return model


# Adaptation for Qwen3-VL
class AttnAdapter4Qwen3VL(Qwen3VLTextAttention):

    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int, global_enh: float, local_enh: float, local_drop_lambda: float, local_moving_window: int, local_moving_step: int):
        super().__init__(config, layer_idx)
        self.global_scale = 1 + global_enh
        self.local_scale = 1 + local_enh
        self.local_drop_lambda = local_drop_lambda
        self.local_moving_window = local_moving_window
        self.local_moving_step = local_moving_step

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
        curr_attn_vis_scores = kwargs.get("curr_attn_vis_scores") 

        ma_window, ma_step = self.local_moving_window, self.local_moving_step
        local_enh_cst_step = 10   

        if q_len != 1:
            self.batch_local_enh_cnt = torch.zeros((attn_weights.size(0), local_enh_cst_step+1), dtype=torch.int, device=attn_weights.device)
            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len] = self.global_scale * attn_weights[id, :, sys_len+img_len:, sys_len:sys_len+img_len]
        else:
            curr_attn_vis_scores = curr_attn_vis_scores[self.layer_idx, :, :]  # B * Q
            self.batch_local_enh_cnt[:, :-1] = self.batch_local_enh_cnt[:, 1:]
            if curr_attn_vis_scores.size(-1) >= ma_window + ma_step:
                alpha = curr_attn_vis_scores[:, -ma_window:].sum(dim=-1) / curr_attn_vis_scores[:, -(ma_window+ma_step):-ma_window].sum(dim=-1)
                drop_lambda_mask = (alpha < self.local_drop_lambda)
                upper_cnt_mask = (self.batch_local_enh_cnt[:, -1] < 3)
                continue_enh_mask = (self.batch_local_enh_cnt[:, 0] == self.batch_local_enh_cnt[:, -1])
                overall_mask = drop_lambda_mask & upper_cnt_mask & continue_enh_mask
                self.batch_local_enh_cnt[overall_mask, -1] += 1

            for id, (sys_len, img_len) in enumerate(zip(sys_lens, img_lens)):
                attn_weights[id, :, :, sys_len:sys_len+img_len] = self.global_scale * attn_weights[id, :, :, sys_len:sys_len+img_len]
                attn_weights[id, :, :, sys_len:sys_len+img_len] = (self.local_scale ** self.batch_local_enh_cnt[id, -1]) * attn_weights[id, :, :, sys_len:sys_len+img_len]
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights
    

def vluh_renew_qwenvl(model, **kwargs):
    global_enh = kwargs.get("global_enh") if kwargs.get("global_enh") is not None else 0.1
    local_enh = kwargs.get("local_enh") if kwargs.get("local_enh") is not None else 0.05
    local_drop_lambda = kwargs.get("local_drop_lambda") if kwargs.get("local_drop_lambda") is not None else 0.6
    local_moving_window = kwargs.get("local_moving_window") if kwargs.get("local_moving_window") is not None else 6
    local_moving_step = kwargs.get("local_moving_step") if kwargs.get("local_moving_step") is not None else 6

    for i, layer in enumerate(model.model.language_model.layers):
        attn_adap = AttnAdapter4Qwen3VL(
            layer.self_attn.config, i, global_enh, local_enh, local_drop_lambda, local_moving_window, local_moving_step
        ).to(torch.bfloat16).to(model.device)
        attn_adap.load_state_dict(layer.self_attn.state_dict())
        layer.self_attn = attn_adap
        print(f"Successfully Update Qwen3VLTextAttention {i} for VLUH!")
            
    return model